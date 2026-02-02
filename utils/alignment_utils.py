# utils/alignment_utils.py

import re
import numpy as np

_CLASS_SCHEMES = {"NICE", "JNET", "Kudo", "Paris"}

# ---- family alias normalization ----
_FAM_ALIASES = {
    # segments
    "segment": "segments",
    "segments": "segments",

    # actions
    "action": "actions",
    "actions": "actions",

    # lesion type
    "lesion": "lesion_type",
    "lesions": "lesion_type",
    "lesiontype": "lesion_type",
    "lesion_type": "lesion_type",
    "lesion_types": "lesion_type",

    # orientation
    "orientation": "orientation",

    # size buckets
    "size": "size_bucket",
    "sizebucket": "size_bucket",
    "size_bucket": "size_bucket",

    # count
    "count": "count",
    "counts": "count",

    # classifications
    "class": "classifications",
    "classification": "classifications",
    "classifications": "classifications",
}


def _norm_basic(s: str) -> str:
    """
    Light canonical normalization for name matching across codepaths:
      - strip
      - normalize full-width colon to ':'
      - collapse whitespace
      - lowercase ASCII letters
    NOTE: we do NOT remove all spaces globally because your class labels
    may want space removal handled specifically inside _canon().
    """
    if not isinstance(s, str):
        return ""
    s = s.strip()
    s = s.replace("：", ":")
    s = re.sub(r"\s+", " ", s)
    # lowercase ASCII only
    s = "".join(ch.lower() if ("A" <= ch <= "Z" or "a" <= ch <= "z") else ch for ch in s)
    return s


def _canon(name: str) -> str:
    """
    Canonicalize names so extractor and Head-B match reliably.
    Handles:
      - class scheme labels normalization (remove spaces / '-' in label)
      - generic normalization (full-width colon, trim, ASCII lowercase)
    """
    s = _norm_basic(name)

    # Normalize classification names:
    # Accept either "class:<scheme>:<lab>" or "<scheme>:<lab>"
    if s.startswith("class:"):
        # e.g., "class:Kudo:III L" -> "class:kudo:iiil"
        try:
            _, rest = s.split(":", 1)
            scheme, lab = rest.split(":", 1)
            scheme = scheme.strip()
            lab_norm = lab.replace(" ", "").replace("-", "")
            # keep scheme case-insensitive but stable
            scheme_norm = scheme
            return f"class:{scheme_norm}:{lab_norm}"
        except ValueError:
            return s

    # e.g., "NICE:2" or "Kudo:III L"
    parts = s.split(":", 1)
    if len(parts) == 2:
        maybe_scheme, lab = parts[0].strip(), parts[1]
        # compare with original scheme set case-insensitively
        scheme_key = next((x for x in _CLASS_SCHEMES if x.lower() == maybe_scheme.lower()), None)
        if scheme_key is not None:
            lab_norm = lab.replace(" ", "").replace("-", "")
            return f"class:{scheme_key}:{lab_norm}"

    # Chinese labels / other families pass through after basic normalization
    return s


def _family_of(raw: str) -> str:
    raw = _norm_basic(raw)
    fam = raw.split(":", 1)[0].strip()
    fam = fam.replace(" ", "")
    fam = _FAM_ALIASES.get(fam, fam)
    return fam


def make_headB_name_to_idx(headb_names: list[str]) -> dict[str, int]:
    """
    headb_names are expected to already be in "family:label" style.
    We canonicalize them so matching is robust.
    """
    out = {}
    for i, n in enumerate(headb_names):
        out[_canon(n)] = i
    return out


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
    # normalize include_families too (accept singular/plural etc.)
    inc = set(_FAM_ALIASES.get(_norm_basic(f).replace(" ", ""), _norm_basic(f).replace(" ", "")) for f in include_families)

    headB_name_to_idx = make_headB_name_to_idx(headb_names)
    kept_e, kept_b = [], []

    # iterate deterministically
    for e_i in range(len(index_to_name_extractor)):
        raw = index_to_name_extractor.get(e_i)
        if not isinstance(raw, str):
            continue

        fam_norm = _family_of(raw)
        if fam_norm not in inc:
            continue

        name_c = _canon(raw)
        b_idx = headB_name_to_idx.get(name_c)
        if b_idx is not None:
            kept_e.append(e_i)
            kept_b.append(b_idx)

    E_idx = np.asarray(kept_e, dtype=int)
    B_idx = np.asarray(kept_b, dtype=int)

    mask = np.zeros(len(headb_names), dtype=bool)
    if B_idx.size > 0:
        mask[B_idx] = True
    
    # ---- DEBUG: alignment sanity check ----
    if len(include_families) > 0:
        # all extractor canonical names (family-filtered)
        extractor_names = []
        for i in sorted(index_to_name_extractor.keys()):
            raw = index_to_name_extractor[i]
            if not isinstance(raw, str):
                continue
            fam = _family_of(raw)
            if fam in inc:
                extractor_names.append(_canon(raw))

        headb_canon_names = set(headB_name_to_idx.keys())
        extractor_canon_names = set(extractor_names)

        matched = set(headB_name_to_idx[n] for n in extractor_canon_names if n in headB_name_to_idx)

        # unmatched extractor names (A-only)
        miss_A = sorted(extractor_canon_names - headb_canon_names)

        # unmatched head-B names (B-only)
        miss_B = sorted(headb_canon_names - extractor_canon_names)

        print(
            f"[align/debug] families={sorted(inc)} | "
            f"extractor_dims={len(extractor_canon_names)} "
            f"headB_dims={len(headb_canon_names)} "
            f"matched_dims={len(matched)}"
        )

        if miss_A:
            print(f"[align/debug] extractor-only (A not in B) examples: {miss_A[:8]}")
        if miss_B:
            print(f"[align/debug] headB-only (B not in A) examples: {miss_B[:8]}")

    return E_idx, B_idx, mask, headB_name_to_idx
