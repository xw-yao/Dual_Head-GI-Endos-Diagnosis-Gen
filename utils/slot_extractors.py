# utils/slot_extractors.py

"""
Slot extraction from Head-A text using compiled regex pattern_map.
Focused on robustness for Chinese medical text.
"""

from __future__ import annotations
from typing import List, Dict
import numpy as np
import re
import unicodedata


# ----------------------------
# Normalization helpers
# ----------------------------
def _norm(s: str) -> str:
    """
    Normalize text for matching:
      - NFKC normalize
      - normalize common full-width punctuation
      - REMOVE all whitespace (better for CJK)
      - lowercase ASCII letters
    """
    s = unicodedata.normalize("NFKC", s or "")
    s = s.replace("：", ":").replace("；", ";").replace("，", ",")
    s = s.strip()
    s = re.sub(r"\s+", "", s)  # remove ALL whitespace
    s = "".join(ch.lower() if ("A" <= ch <= "Z" or "a" <= ch <= "z") else ch for ch in s)
    return s


# ----------------------------
# Section focusing (诊断 / 建议)
# ----------------------------
_DIAG_RE = re.compile(r"诊断[:：](.*?)(建议[:：]|$)")
_ADV_RE  = re.compile(r"建议[:：](.*)$")

def _focus_sections(t: str) -> str:
    """
    Prefer matching inside 诊断 / 建议 sections if present.
    Falls back to full text otherwise.
    """
    m1 = _DIAG_RE.search(t)
    diag = m1.group(1) if m1 else ""
    m2 = _ADV_RE.search(t)
    adv = m2.group(1) if m2 else ""
    core = diag + adv
    return core if core else t


# ----------------------------
# Negation handling
# ----------------------------
_NEG_RE = re.compile(r"(未见|未发现|無|无|否认|排除|未提示)(.{0,6})$")

def _is_negated(text: str, match_start: int) -> bool:
    """
    Check a short window before match for negation cues.
    """
    pre = text[max(0, match_start - 12):match_start]
    return _NEG_RE.search(pre) is not None


# ----------------------------
# Main extractor
# ----------------------------
def extract_slots_with_pattern_map(texts, slot_count, pattern_map):
    """
    Robust matcher:
      - if entry is a compiled regex: pat.search(t)
      - if entry is a string: substring match
    """
    import unicodedata, re as _re
    import numpy as np

    def _norm(s: str) -> str:
        s = unicodedata.normalize("NFKC", s or "")
        s = s.strip()
        s = _re.sub(r"\s+", "", s)
        s = "".join(ch.lower() if "A" <= ch <= "Z" or "a" <= ch <= "z" else ch for ch in s)
        return s

    N = len(texts)
    out = np.zeros((N, slot_count), dtype=bool)
    norm_texts = [_norm(t) for t in texts]

    for i, t in enumerate(norm_texts):
        for idx, plist in pattern_map.items():
            if not (0 <= idx < slot_count):
                continue
            for p in plist:
                if hasattr(p, "search"):         # regex
                    if p.search(t):
                        out[i, idx] = True
                        break
                else:                             # raw string alias
                    if p and (str(p) in t):
                        out[i, idx] = True
                        break
    return out

