# utils/headB_name2idx.py

from typing import List
from src.schema import build_struct_spec, _get_classes 

def headb_names_from_spec(spec: "StructSpec") -> List[str]:
    """
    Flatten the given StructSpec into a list of canonical column names in EXACT model order.
    Naming rules:
      - categorical/multilabel:  f"{slot}:{class_label}"
      - ordinal/range-like:      f"{slot}:{k}" for k in 0..C-1 (when classes are not explicitly provided)
      - float_min0:              f"{slot}:value"
    """
    names: List[str] = []
    for s in spec.slots:
        if s.kind in ("categorical", "multilabel"):
            classes = _get_classes(s.name, None)  # exam already resolved when spec was built
            # Fallback: some slots (e.g., bbps_*, withdrawal_time bucketed, etc.) may not return explicit classes
            if not classes or len(classes) != s.num_classes:
                classes = [str(k) for k in range(s.num_classes)]
            for lab in classes:
                names.append(f"{s.name}:{lab}")

        elif s.kind == "float_min0":
            names.append(f"{s.name}:value")

        else:
            # Generic fallback for any other kinds: enumerate 0..C-1
            for k in range(s.num_classes):
                names.append(f"{s.name}:{k}")
    return names

def headb_names_union(FD: dict) -> list[str]:
    spec_all = build_struct_spec(exam_type_scoped=False)["ALL"]
    return headb_names_from_spec(spec_all)

def headb_names_by_exam(FD: dict) -> dict[str, list[str]]:
    specs = build_struct_spec(exam_type_scoped=True)
    return {exam: headb_names_from_spec(spec) for exam, spec in specs.items()}
