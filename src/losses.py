# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict
from .schema import StructSpec

IGNORE_INDEX = -100  # for LM labels

# ----------------------------
# Head-A: text (LM) loss
# ----------------------------
# def lm_loss(
#     lm_logits: torch.Tensor,  # [B, T, V]
#     labels_text: torch.Tensor,  # [B, T], pad masked to -100
#     ignore_index: int = IGNORE_INDEX,
# ) -> torch.Tensor:
#     return F.cross_entropy(
#         lm_logits.reshape(-1, lm_logits.size(-1)),
#         labels_text.reshape(-1),
#         ignore_index=ignore_index,
#     )

def lm_loss(
    lm_logits: torch.Tensor,  # [B, T_log, V]
    labels_text: torch.Tensor,  # [B, T_lab]
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    B, T_log, V = lm_logits.shape
    T_lab = labels_text.shape[1]

    # Align lengths for now: take the last T_lab logits
    # (Assumes targets correspond to the continuation after the prompt)
    if T_log != T_lab:
        if T_log > T_lab:
            lm_logits = lm_logits[:, T_log - T_lab :, :]  # keep last T_lab steps
        else:
            # very unlikely for your setup, but handle anyway by trimming labels
            labels_text = labels_text[:, labels_text.shape[1] - T_log :]

    return F.cross_entropy(
        lm_logits.contiguous().view(-1, lm_logits.size(-1)),
        labels_text.contiguous().view(-1),
        ignore_index=ignore_index,
    )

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

def total_loss(
    lm_logits: torch.Tensor, labels_text: torch.Tensor,
    struct_logits: torch.Tensor, labels_struct: torch.Tensor,
    eos_logits: torch.Tensor, labels_eos: torch.Tensor,
    spec: StructSpec, w: LossWeights,
) -> tuple[torch.Tensor, Dict[str, float]]:
    L_text   = lm_loss(lm_logits, labels_text)
    L_struct = struct_loss(struct_logits, labels_struct, labels_eos, spec)
    L_eos    = eos_loss(eos_logits, labels_eos)
    total = (w.w_text * L_text) + (w.w_struct * L_struct) + (w.w_eos * L_eos)
    return total, {
        "L_total": float(total.item()),
        "L_text": float(L_text.item()),
        "L_struct": float(L_struct.item()),
        "L_eos": float(L_eos.item()),
    }
