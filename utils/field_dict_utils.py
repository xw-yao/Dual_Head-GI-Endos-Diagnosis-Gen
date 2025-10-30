# src/field_dict_utils.py

"""
FIELD_DICT → alias_map / pattern_map utilities.

- build_alias_map(FIELD_DICT): index -> list[str] (normalized aliases)
- build_pattern_map(FIELD_DICT): index -> list[compiled_regex]
- Helpers to normalize text and deduplicate.
"""

from __future__ import annotations
from typing import Dict, List, Iterable, Any, Tuple
import re
import unicodedata

# -------------------------
# Normalization helpers
# -------------------------

def _normalize_token(s: str) -> str:
    """
    NFKC normalize, trim, collapse spaces, lowercase ASCII,
    keep CJK unchanged (no word-boundaries in Chinese).
    """
    s = unicodedata.normalize("NFKC", s or "")
    s = s.strip()
    # Collapse internal whitespace to a single space
    s = re.sub(r"\s+", " ", s)
    # Lowercase only ASCII letters to avoid messing with CJK
    s = "".join(ch.lower() if "A" <= ch <= "Z" or "a" <= ch <= "z" else ch for ch in s)
    return s

def _unique_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if not x: 
            continue
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

# -------------------------
# Slot iteration
# -------------------------

def _iter_slots(field_dict: Dict[str, Any]) -> Iterable[Tuple[int, Dict[str, Any]]]:
    """
    Yield (index, slot_obj). Supports these layouts:
    1) {"slots": [{"index": 3, "aliases":[...]}, ...]}
    2) {"slots": {"polyp": {"index": 3, "aliases":[...]}, ...}}
    3) {"polyp": {"index": 3, "aliases":[...]}, ...}   # root-level mapping
    4) [{"index": 3, "aliases":[...]}, ...]            # root-level list
    5) Any slot dict where index is under "index" or "id"
    """
    root = field_dict
    # Case A: explicit "slots" container
    if isinstance(root, dict) and "slots" in root:
        slots = root["slots"]
    else:
        slots = root

    if isinstance(slots, list):
        for obj in slots:
            if not isinstance(obj, dict):
                continue
            idx = obj.get("index", obj.get("id"))
            if idx is None:
                continue
            yield int(idx), obj
    elif isinstance(slots, dict):
        for _k, obj in slots.items():
            if not isinstance(obj, dict):
                continue
            idx = obj.get("index", obj.get("id"))
            if idx is None:
                # fallback: key may be an int-like id
                try:
                    idx = int(_k)
                except Exception:
                    continue
            yield int(idx), obj

# -------------------------
# Alias aggregation
# -------------------------

_CANDIDATE_KEYS = [
    "aliases", "alias", "alias_cn", "alias_en", "keywords", "synonyms",
    "canonical", "name", "label", "display", "pattern", "text",
]

def _collect_aliases(slot_obj: Dict[str, Any]) -> List[str]:
    vals: List[str] = []
    for k in _CANDIDATE_KEYS:
        v = slot_obj.get(k, None)
        if not v:
            continue
        if isinstance(v, str):
            vals.append(v)
        elif isinstance(v, list):
            vals.extend([x for x in v if isinstance(x, str)])
        # ignore non-strings (e.g., dicts or numbers)
    return vals

def _collect_regexes(slot_obj: Dict[str, Any]) -> List[str]:
    # Accept single string or list of strings under common regex keys
    vals: List[str] = []
    for k in ("regex", "patterns", "regexes", "re"):
        v = slot_obj.get(k, None)
        if not v:
            continue
        if isinstance(v, str):
            vals.append(v)
        elif isinstance(v, list):
            vals.extend([x for x in v if isinstance(x, str)])
    return vals

# -------------------------
# Public builders
# -------------------------

def build_alias_map(
    field_dict: Dict[str, Any],
    *,
    min_alias_len: int = 1,
    include_regex_literals: bool = True
) -> Dict[int, List[str]]:
    """
    Produce: {slot_index: [alias1, alias2, ...]} with normalization+dedup.
    - include_regex_literals: also include raw regex strings as plain aliases (useful when they are simple terms).
    """
    alias_map: Dict[int, List[str]] = {}
    for idx, slot in _iter_slots(field_dict):
        aliases = _collect_aliases(slot)
        if include_regex_literals:
            aliases += _collect_regexes(slot)

        aliases = [_normalize_token(a) for a in aliases if isinstance(a, str)]
        aliases = [a for a in aliases if len(a) >= min_alias_len]
        aliases = _unique_keep_order(aliases)
        alias_map[idx] = aliases
    return alias_map

def build_pattern_map(
    field_dict: Dict[str, Any],
    *,
    alias_map: Dict[int, List[str]] | None = None,
    use_explicit_regex: bool = True,
    add_alias_as_regex: bool = True,
    whole_word_for_latin: bool = True
) -> Dict[int, List[re.Pattern]]:
    """
    Produce: {slot_index: [compiled_regex, ...]}
    - use_explicit_regex: honor explicit slot["regex"] patterns as-is.
    - add_alias_as_regex: convert aliases to safe regexes.
    - whole_word_for_latin: wrap ASCII-only aliases with word boundaries to reduce false matches in English.
      (No \\b for CJK terms; \\b doesn’t work properly with CJK.)
    """
    pat_map: Dict[int, List[re.Pattern]] = {}
    for idx, slot in _iter_slots(field_dict):
        pats: List[re.Pattern] = []

        # 1) explicit regexes
        if use_explicit_regex:
            for rx in _collect_regexes(slot):
                try:
                    pats.append(re.compile(rx))
                except re.error:
                    # skip bad user patterns
                    continue

        # 2) aliases -> regex
        if add_alias_as_regex:
            if alias_map is None:
                aliases = _collect_aliases(slot)
            else:
                aliases = alias_map.get(idx, [])
            # Normalize, then compile
            norm_aliases = _unique_keep_order([_normalize_token(a) for a in aliases])

            for a in norm_aliases:
                if not a:
                    continue
                # ASCII-only → add word boundaries; CJK → plain literal
                ascii_only = all(ord(ch) < 128 for ch in a)
                if ascii_only and whole_word_for_latin:
                    rx = r"\b" + re.escape(a) + r"\b"
                else:
                    # Avoid word boundaries for Chinese/Japanese/Korean
                    rx = re.escape(a)
                try:
                    pats.append(re.compile(rx))
                except re.error:
                    continue

        # Deduplicate patterns by pattern string + flags
        dedup = {}
        for p in pats:
            key = (p.pattern, p.flags)
            dedup[key] = p
        pat_map[idx] = list(dedup.values())
    return pat_map
