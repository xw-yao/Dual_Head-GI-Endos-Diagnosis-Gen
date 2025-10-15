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

def build_struct_spec(exam_type_scoped: bool = True) -> Dict[str, StructSpec]:
    """
    Returns a dict:
      - if exam_type_scoped=True: {"EGD": StructSpec, "Colonoscopy": StructSpec}
      - else a single merged StructSpec under {"ALL": StructSpec}
    """
    slot_types: Dict[str, str] = FIELD_DICT["slot_types"]

    def spec_for_exam(exam: Optional[str]) -> StructSpec:
        off = 0
        slots: List[SlotSpec] = []
        for name, kind in slot_types.items():
            if name == "segment":
                classes = classes_for_slot("segment", exam)
                k = "categorical"; C = len(classes)
            elif kind == "categorical":
                classes = classes_for_slot(name, exam)
                k = "categorical"; C = len(classes)
            elif kind == "multi_label":
                classes = classes_for_slot(name, exam)
                k = "multilabel"; C = len(classes)
            elif kind == "ordinal_0_3":
                k = "categorical"; C = 4
            elif kind == "range_0_9":
                k = "categorical"; C = 10
            elif kind == "float_min0":
                # we model this as a single regression logit (predict real number);
                # still allocate dim=1 so it fits packed vector
                k = "float_min0"; C = 1
            else:
                raise ValueError(f"Unknown kind: {kind}")

            slots.append(SlotSpec(name=name, kind=k, num_classes=C, start_idx=off, end_idx=off + C))
            off += C
        return StructSpec(slots=slots, total_dim=off)

    if exam_type_scoped:
        return {exam: spec_for_exam(exam) for exam in ALLOWED_EXAM_TYPES}
    return {"ALL": spec_for_exam(None)}
