# utils/headB_name2idx.py

from src.field_dict import classes_for_slot, ALLOWED_EXAM_TYPES

def spec_dim_names(spec, exam_type: str | None = None):
        """
        Returns a list of length spec.total_dim, in exact packed-dim order.
        For slots where we can't reliably recover class labels, we emit stable
        placeholders so length always matches spec.total_dim.
        """
        names = []

        def _classes_for(slot: str):
            # If spec is exam-scoped, use the scoped class list
            if exam_type in ("EGD", "Colonoscopy"):
                return list(classes_for_slot(slot, exam_type))
            # Otherwise (unified spec), use union across exams
            u = set()
            for ex in ALLOWED_EXAM_TYPES:
                u.update(classes_for_slot(slot, ex))
            return sorted(u)

        for s in spec.slots:
            slot_name = s.name
            C = int(s.num_classes)

            if C <= 1:
                # binary/float-like dim
                names.append(f"{slot_name}")
                continue

            # Try to recover class names (works for segment/lesion_type/actions/categorical/multilabel slots)
            class_list = None
            try:
                class_list = _classes_for(slot_name)
            except Exception:
                class_list = None

            # If recovered list doesn't match packed dim, fill placeholders
            if not class_list or len(class_list) != C:
                # stable placeholders; guarantees exact length C
                # (don't use recovered list partially — that can silently misalign)
                class_list = [f"__{slot_name}_{i}__" for i in range(C)]

            for c in class_list:
                names.append(f"{slot_name}:{c}")

        # Hard guarantee: always match packed dim
        if len(names) != spec.total_dim:
            raise RuntimeError(
                f"_spec_dim_names length mismatch: got {len(names)} but spec.total_dim={spec.total_dim}. "
                f"This indicates a bug in spec construction or naming logic."
            )

        return names