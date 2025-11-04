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

    # Align time dims (defensive)
    if T_log != T_lab:
        if T_log > T_lab:
            lm_logits = lm_logits[:, T_log - T_lab :, :]
        else:
            labels_text = labels_text[:, labels_text.shape[1] - T_log :]

    # Flatten
    logits_flat = lm_logits.contiguous().view(-1, V)
    labels_flat = labels_text.contiguous().view(-1)

    # If ALL labels are ignore_index, return 0 (not nan)
    valid_mask = labels_flat.ne(ignore_index)
    valid_count = valid_mask.sum()
    if valid_count == 0:
        return logits_flat.new_zeros(())  # scalar 0.0 on correct device/dtype

    # Compute loss only on valid positions
    loss_per_token = F.cross_entropy(
        logits_flat, labels_flat, ignore_index=ignore_index, reduction="none"
    )
    loss = loss_per_token[valid_mask].mean()
    return loss

# ----------------------------
# Head-B: structured loss
# ----------------------------
def _span(x: torch.Tensor, start: int, end: int) -> torch.Tensor:
    return x[..., start:end]

def struct_loss(
    struct_logits: torch.Tensor,   # [B, total_dim] raw logits (categorical/multilabel) or values (float slot)
    labels_struct: torch.Tensor,   # [B, total_dim] one-hot/multi-hot; float for regression slot
    labels_eos: torch.Tensor,      # [B, num_slots] 0/1 presence mask for each slot (our EOS-cls targets)
    spec: StructSpec,
) -> torch.Tensor:
    """
    Slot-aware composite:
      - categorical (incl. ordinal/range encoded as categorical): CrossEntropy
      - multilabel: BCEWithLogits (per class), then mean over classes
      - float_min0: SmoothL1 (Huber)
    Each slot is masked by its EOS target (labels_eos).
    """
    B = struct_logits.size(0)
    assert labels_struct.shape == struct_logits.shape, "labels_struct and struct_logits must align"
    assert labels_eos.shape[1] == len(spec.slots), "labels_eos length must equal number of slots"

    losses = []
    # We average over *active* slots to keep scale stable across examples
    active_weights = []

    for slot_idx, s in enumerate(spec.slots):
        log_span = _span(struct_logits, s.start_idx, s.end_idx)  # [B, C]
        lbl_span = _span(labels_struct, s.start_idx, s.end_idx)  # [B, C]
        mask = labels_eos[:, slot_idx].float()                   # [B]

        if s.kind == "categorical":
            # one-hot -> class indices
            with torch.no_grad():
                tgt_idx = lbl_span.argmax(dim=-1)  # [B]
            valid = mask > 0.5
            if valid.any():
                ce = F.cross_entropy(log_span[valid], tgt_idx[valid])
                losses.append(ce)
                active_weights.append(1.0)

        elif s.kind == "multilabel":
            # BCE over classes, mean over classes, then mask per-sample
            bce = F.binary_cross_entropy_with_logits(log_span, lbl_span, reduction="none")  # [B, C]
            bce = bce.mean(dim=-1)  # [B]
            if mask.sum() > 0:
                losses.append((bce * mask).sum() / (mask.sum() + 1e-8))
                active_weights.append(1.0)

        elif s.kind == "float_min0":
            # regression on single value
            pred = log_span[..., 0]
            tgt = lbl_span[..., 0]
            l1 = F.smooth_l1_loss(pred, tgt, reduction="none")  # [B]
            if mask.sum() > 0:
                losses.append((l1 * mask).sum() / (mask.sum() + 1e-8))
                active_weights.append(1.0)

        else:
            # should not happen: ordinals/ranges are modeled as categorical above
            continue

    if not losses:
        # No slots were marked present in this batch; return zero to avoid NaN
        return struct_logits.new_tensor(0.0)

    # Mean over active slot terms (keeps scale comparable across batches)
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
    L_struct = struct_loss(struct_logits.float(), labels_struct, labels_eos, spec)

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