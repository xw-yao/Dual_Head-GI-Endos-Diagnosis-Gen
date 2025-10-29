# src/slot_extractors.py

"""
Slot extraction from Head-A text using alias_map or compiled pattern_map.
"""

from __future__ import annotations
from typing import List, Dict
import numpy as np
import re

def extract_slots_with_alias_map(
    texts: List[str],
    slot_count: int,
    alias_map: Dict[int, List[str]]
) -> np.ndarray:
    """
    Simple substring search using alias_map (already normalized).
    """
    N = len(texts)
    out = np.zeros((N, slot_count), dtype=bool)

    # normalize input once (same normalization as in alias map builder)
    # keep inline version to avoid import cycle
    def _norm(s: str) -> str:
        import unicodedata, re as _re
        s = unicodedata.normalize("NFKC", s or "")
        s = s.strip()
        s = _re.sub(r"\s+", " ", s)
        s = "".join(ch.lower() if "A" <= ch <= "Z" or "a" <= ch <= "z" else ch for ch in s)
        return s

    norm_texts = [_norm(t) for t in texts]

    for i, t in enumerate(norm_texts):
        for idx, aliases in alias_map.items():
            if 0 <= idx < slot_count:
                for a in aliases:
                    if a and a in t:
                        out[i, idx] = True
                        break
    return out


def extract_slots_with_pattern_map(
    texts: List[str],
    slot_count: int,
    pattern_map: Dict[int, List[re.Pattern]]
) -> np.ndarray:
    """
    Regex-based matcher (more precise for Latin word boundaries; robust for CJK).
    """
    N = len(texts)
    out = np.zeros((N, slot_count), dtype=bool)

    # Light normalization to mirror alias normalization (mainly NFKC + collapse spaces + ascii lowercase)
    def _norm(s: str) -> str:
        import unicodedata, re as _re
        s = unicodedata.normalize("NFKC", s or "")
        s = s.strip()
        s = _re.sub(r"\s+", " ", s)
        s = "".join(ch.lower() if "A" <= ch <= "Z" or "a" <= ch <= "z" else ch for ch in s)
        return s

    norm_texts = [_norm(t) for t in texts]

    for i, t in enumerate(norm_texts):
        for idx, plist in pattern_map.items():
            if 0 <= idx < slot_count:
                for pat in plist:
                    if pat.search(t):
                        out[i, idx] = True
                        break
    return out
