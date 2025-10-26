# src/datamod.py

import json, torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase
from typing import Dict, Any, Optional, List
from .schema import StructSpec
from .field_dict import ALLOWED_EXAM_TYPES, classes_for_slot

PAD_IGNORE = -100  # for LM loss only

# ---------------- helpers ----------------
def _ensure_dict(obj):
    if isinstance(obj, str):
        return json.loads(obj)
    return dict(obj)

def _norm_exam(exam_val) -> Optional[str]:
    """
    Normalize exam to 'EGD' or 'Colonoscopy' if possible; otherwise return None.
    Accepts 'EGD'/'Colonoscopy' (any case/spacing) or 0/1.
    """
    if exam_val is None:
        return None
    if isinstance(exam_val, (int, float)):
        try:
            return ("EGD", "Colonoscopy")[int(exam_val)]
        except Exception:
            return None
    s = str(exam_val).strip().lower()
    if s in {"egd", "0"}:
        return "EGD"
    if s in {"colonoscopy", "1"}:
        return "Colonoscopy"
    # If already one of the allowed keys (case-sensitive), return as-is
    if s == "egd":
        return "EGD"
    if s == "colonoscopy":
        return "Colonoscopy"
    return None

def _union_classes(slot: str) -> List[str]:
    u = set()
    for ex in ALLOWED_EXAM_TYPES:          # {"EGD", "Colonoscopy"}
        u.update(classes_for_slot(slot, ex))
    return sorted(u)

# ---------------- dataset ----------------
class EndoDataset(Dataset):
    """
    Expects rows with:
      - '镜下所见' (input text)
      - '诊断/建议' (target text)
      - 'exam_type_id' ('EGD'/'Colonoscopy' or 0/1)
      - 'headB_labels' (JSON string or dict of slot->value)
    """
    def __init__(self,
                 rows,
                 tokenizer: PreTrainedTokenizerBase,
                 struct_specs: Dict[str, StructSpec],   # {"EGD": spec, "Colonoscopy": spec} or {"ALL": spec}
                 max_input=512, max_target=256,
                 use_instruct: bool = False):
        self.rows = rows
        self.tok = tokenizer
        self.struct_specs = struct_specs
        self.max_input = max_input
        self.max_target = max_target
        self.use_instruct = use_instruct
        self._unified = ("ALL" in struct_specs) and (len(struct_specs) == 1)
        # print(f"[EndoDataset] unified={self._unified}  available_specs={list(self.struct_specs.keys())}")

    def __len__(self) -> int:
        return len(self.rows)

    def _norm_exam(self, ex) -> str:
        # converts exam_type_id to "EGD" / "Colonoscopy"
        if isinstance(ex, str):
            return ex.strip()
        from .field_dict import ALLOWED_EXAM_TYPES
        return ALLOWED_EXAM_TYPES[int(ex)]

    @staticmethod
    def _format_headA_prompt(obs: str, diag: str, adv: str) -> tuple[str, str]:
        """
        Build the instruction-style prompt/target for Head-A (text).
        - obs: 镜下所见
        - diag: 诊断文本
        - adv: 建议文本
        Returns: (prompt_input, target_output)
        """
        instr = "<INSTR>请根据以下“镜下所见”生成【诊断】和【建议】。</INSTR>"
        inp   = f"<INPUT>\n{obs}\n</INPUT>"
        tgt   = f"<DIAG>{diag}</DIAG> <ADV>{adv}</ADV>"
        return f"{instr}\n\n{inp}", tgt

    def _spec_for_exam(self, exam_type: Optional[str]) -> StructSpec:
        # Unified: always use the unioned spec
        if self._unified:
            return self.struct_specs["ALL"]
        # Scoped: normalize then select
        ex = self._norm_exam(exam_type)
        if ex in self.struct_specs:
            return self.struct_specs[ex]
        raise KeyError(f"Unknown exam_type: {exam_type!r} (normalized: {ex!r}); "
                       f"available specs: {list(self.struct_specs.keys())}")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        raw_obs = str(r["镜下所见"]).strip()

        # Target fields (prefer split columns; fallback to combined)
        diag_txt = str(r.get("诊断", r.get("诊断/建议", ""))).strip()
        adv_txt  = str(r.get("建议", "")).strip()
        if not diag_txt and "诊断/建议" in r:
            diag_txt = str(r["诊断/建议"]).strip()

        # Build Head-A text (plain vs instruction)
        if self.use_instruct:
            inp_text, tgt_text = self._format_headA_prompt(raw_obs, diag_txt, adv_txt)
        else:
            combined = r.get("诊断/建议", None)
            tgt_text = str(combined if combined is not None else f"{diag_txt} {adv_txt}".strip()).strip()
            inp_text = raw_obs

        # Tokenize
        enc = self.tok(inp_text, max_length=self.max_input, truncation=True, padding="max_length", return_tensors="pt")
        dec = self.tok(tgt_text, max_length=self.max_target, truncation=True, padding="max_length", return_tensors="pt")

        labels_text = dec["input_ids"].squeeze(0)
        labels_text[dec["attention_mask"].squeeze(0) == 0] = PAD_IGNORE

        input_ids      = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        # ----- exam & spec selection -----
        exam_raw  = r["exam_type_id"]
        exam_norm = self._norm_exam(exam_raw)               # "EGD"/"Colonoscopy"
        spec_key  = "ALL" if self._unified else exam_norm   # which spec dict to use
        spec      = self._spec_for_exam(spec_key)

        # For packing labels: pass "ALL" when unified so indices match unioned classes
        exam_for_pack = "ALL" if self._unified else exam_norm

        # Structured labels
        labels_struct = pack_struct_labels(r["headB_labels"], spec, exam_for_pack)
        labels_eos    = make_eos_targets(r["headB_labels"], spec)

        return {
            "exam_type": (exam_norm if not self._unified else "ALL"),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels_text": labels_text,
            "labels_struct": labels_struct,   # [spec.total_dim], float
            "labels_eos": labels_eos          # [len(spec.slots)], float {0,1}
        }

# ---------------- label packing ----------------
def _flatten_labels(headB_labels: dict) -> dict:
    """
    Flattens namespaces to a simple slot->value dict:
      - segment: first of 'segments'
      - lesion_type: union of all lesion['type'] (list)
      - size_bucket: largest bucket across lesions
      - actions: pass-through
      - colonoscopy_quality.* and egd_specific.* hoisted
    """
    d = _ensure_dict(headB_labels)
    out = {}

    # 1) segment (choose first if list provided)
    segs = d.get("segments")
    if isinstance(segs, list) and len(segs) > 0 and isinstance(segs[0], str):
        out["segment"] = segs[0].strip()

    # 2) actions (pass-through)
    if "actions" in d:
        out["actions"] = d["actions"]

    # 3) lesions aggregation
    lesions = d.get("lesions", [])
    lesion_types = []
    buckets_order = ["<5mm", "5-9mm", "1-2cm", ">2cm"]
    max_bucket_idx = -1
    for L in lesions if isinstance(lesions, list) else []:
        if isinstance(L, dict):
            # types
            t = L.get("type")
            if isinstance(t, list):
                for ti in t:
                    if isinstance(ti, str):
                        lesion_types.append(ti.strip())
            elif isinstance(t, str):
                lesion_types.append(t.strip())
            # size bucket
            sb = L.get("size_bucket")
            if isinstance(sb, str) and sb in buckets_order:
                max_bucket_idx = max(max_bucket_idx, buckets_order.index(sb))
    if lesion_types:
        out["lesion_type"] = sorted(list({x for x in lesion_types}))
    if max_bucket_idx >= 0:
        out["size_bucket"] = buckets_order[max_bucket_idx]

    # 4) colonoscopy quality (hoist)
    cq = d.get("colonoscopy_quality", {})
    if isinstance(cq, dict):
        for k in ("bbps_right", "bbps_transverse", "bbps_left", "bbps_total", "withdrawal_time_min"):
            if k in cq:
                out[k] = cq[k]

    # 5) egd_specific (if present, hoist)
    egd = d.get("egd_specific", {})
    if isinstance(egd, dict):
        for k, v in egd.items():
            out[k] = v

    # passthrough already-flat known keys (won’t override computed)
    for k in ("segment", "lesion_type", "size_bucket", "count"):
        if k in d and k not in out:
            out[k] = d[k]

    return out

def pack_struct_labels(headB_labels, spec: StructSpec, exam_type: str) -> torch.Tensor:
    """
    Map flat labels to a packed multi-slot vector per StructSpec.
    If exam_type == 'ALL', use unioned classes for indexing.
    """
    flat = _flatten_labels(_ensure_dict(headB_labels))
    vec = torch.zeros(spec.total_dim, dtype=torch.float32)

    def _class_names(slot_name: str) -> List[str]:
        if exam_type == "ALL":
            return _union_classes(slot_name)
        return classes_for_slot(slot_name, exam_type)

    def _to_index(value, slot_name: str):
        if value is None:
            return -1
        if isinstance(value, (int, float)) and float(value).is_integer():
            return int(value)
        if isinstance(value, str):
            names = _class_names(slot_name)
            try:
                return names.index(value)
            except ValueError:
                try:
                    return names.index(value.strip())
                except ValueError:
                    return -1
        return -1

    for s in spec.slots:
        v = flat.get(s.name, None)

        if s.kind == "categorical":
            idx = _to_index(v, s.name)
            if 0 <= idx < s.num_classes:
                vec[s.start_idx + idx] = 1.0

        elif s.kind == "multilabel":
            items = v
            if isinstance(items, str):
                items = [t.strip() for t in items.replace("、", ",").split(",") if t.strip()]
            if isinstance(items, (list, tuple)):
                for it in items:
                    vi = _to_index(it, s.name)
                    if 0 <= vi < s.num_classes:
                        vec[s.start_idx + vi] = 1.0

        elif s.kind == "float_min0":
            if v is not None:
                try:
                    vec[s.start_idx] = float(v)
                except Exception:
                    pass

        else:
            # ordinals/ranges represented as categorical (0..C-1)
            idx = _to_index(v, s.name)
            if 0 <= idx < s.num_classes:
                vec[s.start_idx + idx] = 1.0

    return vec

def make_eos_targets(headB_labels, spec: StructSpec) -> torch.Tensor:
    flat = _flatten_labels(_ensure_dict(headB_labels))
    tgt = torch.zeros(len(spec.slots), dtype=torch.float32)
    for i, s in enumerate(spec.slots):
        v = flat.get(s.name, None)
        present = 0
        if v is None:
            present = 0
        elif s.kind == "multilabel":
            if isinstance(v, str):
                present = 1 if v.strip() else 0
            elif isinstance(v, (list, tuple)):
                present = 1 if len(v) > 0 else 0
        elif s.kind in ("categorical",):
            present = 1
        elif s.kind in ("ordinal_0_3", "range_0_9"):
            present = 1
        elif s.kind == "float_min0":
            try:
                _ = float(v)
                present = 1
            except Exception:
                present = 0
        tgt[i] = float(present)
    return tgt
