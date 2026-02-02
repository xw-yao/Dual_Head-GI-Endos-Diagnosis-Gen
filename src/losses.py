# src/losses.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict
from .schema import StructSpec
from utils.schema_utils import make_eos_family_mask

IGNORE_INDEX = -100  # for LM labels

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
            bce = F.binary_cross_entropy_with_logits(log_span, lbl_span, reduction="none")  # [B, C]
            bce = bce.mean(dim=-1)  # [B]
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
):
    L_text   = lm_loss(lm_logits.float(), labels_text)
    L_struct = struct_loss(
        struct_logits.float(), labels_struct, labels_eos, spec,
        keep_families={"segment", "lesion_type", "actions"}  # slot names in spec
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