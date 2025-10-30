# utils/alignment_utils.py

import re
import numpy as np

_CLASS_SCHEMES = {"NICE", "JNET", "Kudo", "Paris"}

def _canon(name: str) -> str:
    """Canonicalize names so extractor and Head-B match reliably."""
    if not isinstance(name, str):
        return ""
    s = name.strip()

    # Normalize classification names:
    # Accept either "class:<scheme>:<lab>" or "<scheme>:<lab>"
    if s.startswith("class:"):
        # e.g., "class:Kudo:III L" -> "class:Kudo:IIIL"
        try:
            _, rest = s.split(":", 1)
            scheme, lab = rest.split(":", 1)
            lab_norm = lab.replace(" ", "").replace("-", "")
            return f"class:{scheme}:{lab_norm}"
        except ValueError:
            return s
    else:
        # e.g., "NICE:2" or "Kudo:III L"
        parts = s.split(":", 1)
        if len(parts) == 2 and parts[0] in _CLASS_SCHEMES:
            scheme, lab = parts
            lab_norm = lab.replace(" ", "").replace("-", "")
            return f"class:{scheme}:{lab_norm}"

    # Chinese labels / other families pass through
    return s

def make_headB_name_to_idx(headb_names: list[str]) -> dict[str, int]:
    return {_canon(n): i for i, n in enumerate(headb_names)}

def make_alignment(include_families: set[str],
                   index_to_name_extractor: dict[int, str],
                   headb_names: list[str]):
    """
    Returns:
      E_idx: np.ndarray[int]   # columns in extractor space
      B_idx: np.ndarray[int]   # corresponding columns in Head-B space
      mask: np.ndarray[bool]   # length L_B; True for columns in the intersection
      headB_name_to_idx: dict  # for debugging/inspection
    """
    headB_name_to_idx = make_headB_name_to_idx(headb_names)
    kept_e, kept_b = [], []

    for e_i in range(len(index_to_name_extractor)):
        raw = index_to_name_extractor[e_i]
        if not isinstance(raw, str):
            continue

        # Family gate
        fam = raw.split(":", 1)[0]  # 'segments', 'lesion_type', 'actions'
        # normalize 'class'→'classifications' and 'segment'→'segments'
        fam_norm = {"class": "classifications", "segment": "segments"}.get(fam, fam)
        
        if fam_norm not in include_families and fam not in include_families:
            continue

        # Canonical name
        name_c = _canon(raw)
        b_idx = headB_name_to_idx.get(name_c)
        if b_idx is not None:
            kept_e.append(e_i)
            kept_b.append(b_idx)

    E_idx = np.asarray(kept_e, dtype=int)
    B_idx = np.asarray(kept_b, dtype=int)
    mask = np.zeros(len(headb_names), dtype=bool)
    mask[B_idx] = True
    return E_idx, B_idx, mask, headB_name_to_idx
