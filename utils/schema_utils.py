# utils/schema_utils.py

from typing import Set, List
import torch

def make_eos_family_mask(spec, keep_families: Set[str]) -> torch.Tensor:
    """
    Returns a bool mask of shape [num_slots], True where slot family is in keep_families.
    Families are inferred from s.name prefixes exactly like your extractor:
      - 'segment', 'lesion_type', 'actions', 'orientation', ...
    """
    fam_mask: List[bool] = []
    for s in spec.slots:
        fam = s.name.split(":", 1)[0] if ":" in s.name else s.name  # spec slot names are plain (e.g., 'segment')
        fam_mask.append(fam in keep_families)
    return torch.tensor(fam_mask, dtype=torch.bool)

def labels_eos_from_struct(labels_struct: torch.Tensor, spec) -> torch.Tensor:
    """
    labels_struct: [B, total_dim] (one-hot for categorical, multi-hot for multilabel, float for regression)
    Returns: [B, num_slots] 0/1 indicating slot presence.
    For categorical/multilabel: presence = any class > 0
    For float_min0: presence = (value > 0) or keep 0 if always optional.
    """
    B = labels_struct.size(0)
    out = labels_struct.new_zeros((B, len(spec.slots)))
    for j, s in enumerate(spec.slots):
        span = labels_struct[:, s.start_idx:s.end_idx]
        if s.kind in ("categorical", "multilabel"):
            pres = (span > 0).any(dim=-1).float()
        elif s.kind == "float_min0":
            pres = (span[..., 0] > 0).float()
        else:
            pres = (span.abs().sum(dim=-1) > 0).float()
        out[:, j] = pres
    return out