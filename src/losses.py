# src/losses.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict
from .schema import StructSpec
from utils.schema_utils import make_eos_family_mask

IGNORE_INDEX = -100  # for LM labels

# ---------------- helpers ----------------
@torch.no_grad()
def estimate_pos_weight_by_slot_from_batch(labels_struct: torch.Tensor, spec: StructSpec, slots=("actions","lesion_type"), clamp=(1.0, 20.0)):
    """
    Estimate pos_weight per class for specified multilabel slots from a batch:
      pos_weight[c] = (1 - p) / (p + eps)
    This is a quick start; better is estimating over the full train set once.
    """
    out = {}
    y = labels_struct.float()
    eps = 1e-6
    for s in spec.slots:
        if s.name not in slots:
            continue
        if s.kind != "multilabel":
            continue
        st, ed = int(s.start_idx), int(s.end_idx)
        p = y[:, st:ed].mean(dim=0)  # [C]
        w = (1.0 - p) / (p + eps)
        w = w.clamp(min=clamp[0], max=clamp[1])
        out[s.name] = w
    return out

@torch.no_grad()
def compute_pos_weight_by_slot_from_loader(
    dl_train,
    spec: StructSpec,
    slots=("actions", "lesion_type"),
    clamp=(1.0, 20.0),
    device="cpu",
    max_batches: int | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Scan the train loader once and compute stable pos_weight per class for multilabel slots:
      pos_weight[c] = (1 - p) / (p + eps), p = positives / total
    Returns CPU tensors by default.
    """
    # init counters per slot
    pos = {}
    tot = {}
    for s in spec.slots:
        if s.name in slots and s.kind == "multilabel":
            C = int(s.end_idx - s.start_idx)
            pos[s.name] = torch.zeros(C, dtype=torch.float64, device=device)
            tot[s.name] = 0.0

    if not pos:
        return {}

    for b, batch in enumerate(dl_train):
        if max_batches is not None and b >= max_batches:
            break
        labels_struct = batch["labels_struct"]  # [B, D]
        y = labels_struct.float().to(device)

        B = y.size(0)
        for s in spec.slots:
            if s.name not in pos:
                continue
            st, ed = int(s.start_idx), int(s.end_idx)
            pos[s.name] += y[:, st:ed].sum(dim=0).double()
            tot[s.name] += float(B)

    out = {}
    eps = 1e-6
    for name in pos:
        p = (pos[name] / (tot[name] + eps)).clamp_(0.0, 1.0)  # [C]
        w = (1.0 - p) / (p + eps)
        w = w.clamp(min=clamp[0], max=clamp[1]).float().cpu()
        out[name] = w

    return out
# --------------------------------------------------------

def lm_loss(
    lm_logits: torch.Tensor,   # [B, T_log, V]
    labels_text: torch.Tensor, # [B, T_lab]
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    B, T_log, V = lm_logits.shape
    T_lab = labels_text.shape[1]

    # 1) Align time dims (defensive) using the MIN length
    T = min(T_log, T_lab)
    lm_logits = lm_logits[:, -T:, :]      # keep last T
    labels_text = labels_text[:, -T:]     # keep last T

    # 2) CORRECT CAUSAL SHIFT: logits at t predict labels at t+1
    if T <= 1:
        return lm_logits.new_zeros(())  # nothing to supervise

    shift_logits = lm_logits[:, :-1, :].contiguous()  # [B, T-1, V]
    shift_labels = labels_text[:, 1:].contiguous()    # [B, T-1]

    # 3) Flatten
    logits_flat = shift_logits.view(-1, V)
    labels_flat = shift_labels.view(-1)

    valid_mask = labels_flat.ne(ignore_index)
    if valid_mask.sum() == 0:
        return logits_flat.new_zeros(())

    loss_per_token = F.cross_entropy(
        logits_flat, labels_flat, ignore_index=ignore_index, reduction="none"
    )
    return loss_per_token[valid_mask].mean()

# ----------------------------
# Head-B: structured loss
# ----------------------------
def _span(x: torch.Tensor, start: int, end: int) -> torch.Tensor:
    return x[..., start:end]

def struct_loss(
    struct_logits: torch.Tensor,
    labels_struct: torch.Tensor,
    labels_eos: torch.Tensor,
    spec: StructSpec,
    keep_families: set[str] | None = None,
    pos_weight_by_slot: Dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """
    Slot-aware composite:
      - categorical: CrossEntropy
      - multilabel: BCEWithLogits
      - float_min0: SmoothL1
    Each slot is masked by its EOS target (labels_eos).
    If keep_families is set, only compute loss on slots whose s.name is in keep_families.
    """
    assert labels_struct.shape == struct_logits.shape, "labels_struct and struct_logits must align"
    assert labels_eos.shape[1] == len(spec.slots), "labels_eos length must equal number of slots"

    # --- one-time sanity log for StructLoss dim restriction ---
    if keep_families is not None and not hasattr(struct_loss, "_logged"):
        kept_slots = []
        kept_dims = 0
        for s in spec.slots:
            if s.name in keep_families:
                kept_slots.append(s.name)
                kept_dims += (s.end_idx - s.start_idx)

        total_dims = spec.total_dim
        total_slots = len(spec.slots)

        print(
            f"[train/struct_loss] dims_kept={kept_dims} / {total_dims}  "
            f"slots_kept={len(kept_slots)} / {total_slots}  "
            f"keep_families={sorted(keep_families)}"
        )
        struct_loss._logged = True
    # ------------------------------------------------------------------

    losses = []

    for slot_idx, s in enumerate(spec.slots):
        if keep_families is not None and s.name not in keep_families:
            continue

        log_span = _span(struct_logits, s.start_idx, s.end_idx)  # [B, C]
        lbl_span = _span(labels_struct, s.start_idx, s.end_idx)  # [B, C]
        mask = labels_eos[:, slot_idx].float()                   # [B]

        if s.kind == "categorical":
            with torch.no_grad():
                tgt_idx = lbl_span.argmax(dim=-1)  # [B]
            valid = mask > 0.5
            if valid.any():
                losses.append(F.cross_entropy(log_span[valid], tgt_idx[valid]))

        elif s.kind == "multilabel":
            log_span = log_span.float()
            lbl_span = lbl_span.float()

            # --- pos_weight ---
            pos_w = None
            if pos_weight_by_slot is not None and s.name in pos_weight_by_slot:
                pos_w = pos_weight_by_slot[s.name].to(log_span.device).float()

            # --- BCE per class (no reduction) ---
            bce_pc = F.binary_cross_entropy_with_logits(
                log_span,
                lbl_span,
                pos_weight=pos_w,
                reduction="none",
            )  # [B, C]

            # default: full BCE
            bce = bce_pc.mean(dim=-1)  # [B]

            # Slot-local HNM + FP pressure (ACTIONS only)
            if s.name == "actions":
                hard_k = getattr(struct_loss, "_hnm_actions_k", 0)
                warmup_steps = getattr(struct_loss, "_hnm_warmup_steps", 0)
                hnm_lambda = getattr(struct_loss, "_hnm_lambda", 2.0)
                step = getattr(struct_loss, "_global_step", 10**9)

                if hard_k and step >= warmup_steps:
                    with torch.no_grad():
                        pos_mask = (lbl_span >= 0.5)
                        neg_mask = ~pos_mask

                        p = torch.sigmoid(log_span)
                        neg_scores = p.masked_fill(~neg_mask, float("-inf"))

                        num_neg = neg_mask.sum(dim=1)
                        max_k = int(min(int(hard_k), int(num_neg.max().item()))) if num_neg.numel() else 0

                        keep = pos_mask.clone()
                        if max_k > 0:
                            _, idx = torch.topk(neg_scores, k=max_k, dim=1)
                            ar = torch.arange(max_k, device=log_span.device).unsqueeze(0)
                            valid_k = ar < num_neg.unsqueeze(1)

                            keep_neg_valid = torch.zeros_like(keep)
                            keep_neg_valid.scatter_(1, idx, valid_k)
                            keep = keep | keep_neg_valid

                        if not hasattr(struct_loss, "_hnm_logged"):
                            kept = keep.float().sum(dim=1).mean().item()
                            posn = pos_mask.float().sum(dim=1).mean().item()
                            print(f"[train/hnm] actions k={hard_k} max_k={max_k} kept/eg={kept:.2f} pos/eg={posn:.2f} step={step} lambda={hnm_lambda}")
                            struct_loss._hnm_logged = True

                    pos_mask_f = pos_mask.float()
                    neg_keep_f = (keep & (~pos_mask)).float()

                    pos_denom = pos_mask_f.sum(dim=1).clamp_min(1.0)
                    L_pos = (bce_pc * pos_mask_f).sum(dim=1) / pos_denom

                    neg_denom = neg_keep_f.sum(dim=1).clamp_min(1.0)
                    L_neg = (bce_pc * neg_keep_f).sum(dim=1) / neg_denom

                    bce = L_pos + (hnm_lambda * L_neg)

                # --- actions-only FP pressure (negative-only sparsity) ---
                lam_sparse_actions = getattr(struct_loss, "_lam_sparse_actions", 0.0)
                if lam_sparse_actions and lam_sparse_actions > 0:
                    p = torch.sigmoid(log_span)                  # [B, C]
                    neg = (lbl_span < 0.5).float()               # [B, C]
                    # per-example mean prob on negative dims
                    neg_denom = neg.sum(dim=1).clamp_min(1.0)    # [B]
                    sparse_actions = (p * neg).sum(dim=1) / neg_denom   # [B]
                    bce = bce + lam_sparse_actions * sparse_actions      # [B]

                    # ---- debug print (once) ----
                    if not hasattr(struct_loss, "_actions_sparse_printed"):
                        add = (lam_sparse_actions * sparse_actions).mean().detach().item()
                        print(
                            f"[train/actions_sparse] "
                            f"lam={lam_sparse_actions} "
                            f"sparse_mean={float(sparse_actions.detach().mean()):.6f} "
                            f"add_mean={add:.6f}"
                        )
                        struct_loss._actions_sparse_printed = True

            # --- global sparsity prior (skip actions to avoid double-regularizing) ---
            if s.name != "actions":
                lam_sparse = 1e-3
                sparse = torch.sigmoid(log_span).mean(dim=-1)  # [B]
                bce = bce + lam_sparse * sparse

            if s.name == "actions" and not hasattr(struct_loss, "_actions_mask_rows_printed"):
                print(f"[train/actions_mask_rows] mask={mask.detach().cpu().tolist()}")
                struct_loss._actions_mask_rows_printed = True

            if mask.sum() > 0:
                losses.append((bce * mask).sum() / (mask.sum() + 1e-8))

        elif s.kind == "float_min0":
            pred = log_span[..., 0]
            tgt  = lbl_span[..., 0]
            l1 = F.smooth_l1_loss(pred, tgt, reduction="none")  # [B]
            if mask.sum() > 0:
                losses.append((l1 * mask).sum() / (mask.sum() + 1e-8))

        else:
            continue

    if not losses:
        return struct_logits.new_tensor(0.0)

    return torch.stack(losses, dim=0).mean()

# ----------------------------
# EOS-cls loss (slot presence)
# ----------------------------
def eos_loss(
    eos_logits: torch.Tensor,   # [B, num_slots]
    labels_eos: torch.Tensor,   # [B, num_slots] 0/1
) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(eos_logits, labels_eos.float())

# ----------------------------
# Composite loss wrapper
# ----------------------------
@dataclass
class LossWeights:
    w_text: float = 1.0
    w_struct: float = 1.0
    w_eos: float = 0.5

def _bce_logits_safe(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # targets may contain tiny numeric noise; clamp to [0,1], replace NaNs/Infs
    tgt = torch.nan_to_num(targets, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
    # BCEWithLogits is numerically-stable; mean reduction avoids /0
    return F.binary_cross_entropy_with_logits(logits, tgt, reduction="mean")

def total_loss(
    lm_logits, labels_text,
    struct_logits, labels_struct,
    eos_logits, labels_eos,
    spec, W,
    eos_keep_families: set[str] | None = None,
    frozen_pos_weight_by_slot: Dict[str, torch.Tensor] | None = None,
    
):
    L_text   = lm_loss(lm_logits.float(), labels_text)
    if frozen_pos_weight_by_slot is None:
        pos_weight_by_slot = estimate_pos_weight_by_slot_from_batch(
            labels_struct, spec, slots=("actions","lesion_type")
        )
    else:
        pos_weight_by_slot = frozen_pos_weight_by_slot

    # ---- DEBUG: log pos_weight stats once ----
    if not hasattr(total_loss, "_logged_pos_weight"):
        for k, w in pos_weight_by_slot.items():
            w_cpu = w.detach().cpu()
            print(
                f"[train/pos_weight_used] slot={k} "
                f"min={float(w_cpu.min()):.3f} "
                f"max={float(w_cpu.max()):.3f} "
                f"mean={float(w_cpu.mean()):.3f} "
                f"C={w_cpu.numel()}"
            )
        total_loss._logged_pos_weight = True

    L_struct = struct_loss(
        struct_logits.float(), labels_struct, labels_eos, spec,
        keep_families={"segment", "lesion_type", "actions"},  # slot names in spec
        pos_weight_by_slot=pos_weight_by_slot,
    )

    if eos_keep_families is not None:
        m = make_eos_family_mask(spec, eos_keep_families).to(eos_logits.device)         # [num_slots]
        eos_logits = eos_logits[:, m]                                                   # [B, K]
        labels_eos = labels_eos[:, m]                                                   # [B, K]

    L_eos = _bce_logits_safe(eos_logits.float(), labels_eos)

    loss = W.w_text * L_text + W.w_struct * L_struct + W.w_eos * L_eos
    parts = {
        "L_total": float(loss.detach().cpu()),
        "L_text":  float(L_text.detach().cpu()),
        "L_struct":float(L_struct.detach().cpu()),
        "L_eos":   float(L_eos.detach().cpu()),
    }
    return loss, parts