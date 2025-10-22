# src/schema.py

from dataclasses import dataclass
from typing import List, Dict, Optional
from .field_dict import FIELD_DICT, ALLOWED_EXAM_TYPES, classes_for_slot

@dataclass
class SlotSpec:
    name: str
    kind: str                 # "binary" | "categorical" | "multilabel" | "ordinal_0_3" | "range_0_9" | "float_min0"
    num_classes: int          # for cat/multilabel/ordinal/range; 1 for binary/float
    start_idx: int            # inclusive
    end_idx: int              # exclusive

@dataclass
class StructSpec:
    slots: List[SlotSpec]
    total_dim: int

    def span(self, slot_name: str) -> slice:
        s = [x for x in self.slots if x.name == slot_name][0]
        return slice(s.start_idx, s.end_idx)

# ---- helpers for unified vs scoped class lists ----
def _union_classes(slot: str) -> List[str]:
    u = set()
    for ex in ALLOWED_EXAM_TYPES:          # e.g., {"EGD", "Colonoscopy"}
        u.update(classes_for_slot(slot, ex))
    return sorted(u)

def _get_classes(slot: str, exam: Optional[str]) -> List[str]:
    # Unified spec → union across both exam types
    if exam is None or (isinstance(exam, str) and exam.upper() == "ALL"):
        return _union_classes(slot)
    # Scoped spec → per-exam classes
    return classes_for_slot(slot, exam)

def _spec_for_exam(exam: Optional[str]) -> StructSpec:
    """
    Build the packed structural spec for a single exam type.
    If exam is None or "ALL", build a unified spec with unioned class sets per slot.
    """
    slot_types: Dict[str, str] = FIELD_DICT["slot_types"]
    off = 0
    slots: List[SlotSpec] = []

    for name, kind in slot_types.items():
        # normalize kind naming
        kind_norm = kind.replace("-", "_").lower()

        if name == "segment":
            classes = _get_classes("segment", exam)
            k = "categorical"; C = len(classes)
        elif kind_norm in ("categorical",):
            classes = _get_classes(name, exam)
            k = "categorical"; C = len(classes)
        elif kind_norm in ("multi_label", "multilabel"):
            classes = _get_classes(name, exam)
            k = "multilabel"; C = len(classes)
        elif kind_norm == "ordinal_0_3":
            k = "categorical"; C = 4
        elif kind_norm == "range_0_9":
            k = "categorical"; C = 10
        elif kind_norm == "float_min0":
            # single regression logit; still allocate dim=1 in packed vector
            k = "float_min0"; C = 1
        else:
            raise ValueError(f"Unknown kind: {kind} for slot '{name}'")

        slots.append(SlotSpec(name=name, kind=k, num_classes=C, start_idx=off, end_idx=off + C))
        off += C

    return StructSpec(slots=slots, total_dim=off)

def build_struct_spec(exam_type_scoped: bool = True) -> Dict[str, StructSpec]:
    """
    Returns:
      - if exam_type_scoped=True: {"EGD": StructSpec, "Colonoscopy": StructSpec}
      - else: {"ALL": StructSpec} with per-slot class unions
    """
    if exam_type_scoped:
        return {exam: _spec_for_exam(exam) for exam in ALLOWED_EXAM_TYPES}
    return {"ALL": _spec_for_exam("ALL")}
