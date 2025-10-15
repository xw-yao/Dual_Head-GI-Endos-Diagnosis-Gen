# -*- coding: utf-8 -*-
import json, torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase
from typing import Dict, Any
from .schema import StructSpec
from .field_dict import ALLOWED_EXAM_TYPES, classes_for_slot

PAD_IGNORE = -100  # for LM loss only

class EndoDataset(Dataset):
    """
    Expects a pandas.DataFrame-like 'rows' (list of dicts) with columns:
      - '镜下所见' (input text)
      - '诊断/建议' (target text)
      - 'exam_type_id' (str: 'EGD' or 'Colonoscopy' or int you mapped)
      - 'headB_labels' (JSON string or dict of slot->value)
    """
    def __init__(self,
                 rows,
                 tokenizer: PreTrainedTokenizerBase,
                 struct_specs: Dict[str, StructSpec],   # {"EGD": spec, "Colonoscopy": spec}
                 max_input=512, max_target=256):
        self.rows = rows
        self.tok = tokenizer
        self.struct_specs = struct_specs
        self.max_input = max_input
        self.max_target = max_target

    def __len__(self): return len(self.rows)

    def _spec_for_exam(self, exam_type: str) -> StructSpec:
        if exam_type not in self.struct_specs:
            raise KeyError(f"Unknown exam_type: {exam_type}")
        return self.struct_specs[exam_type]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        inp = str(r["镜下所见"]).strip()
        tgt = str(r["诊断/建议"]).strip()
        exam = r["exam_type_id"] if isinstance(r["exam_type_id"], str) else ALLOWED_EXAM_TYPES[int(r["exam_type_id"])]

        # tokenize
        enc = self.tok(inp, max_length=self.max_input, truncation=True, padding="max_length", return_tensors="pt")
        dec = self.tok(tgt, max_length=self.max_target, truncation=True, padding="max_length", return_tensors="pt")

        labels_text = dec["input_ids"].squeeze(0)
        labels_text[dec["attention_mask"].squeeze(0) == 0] = PAD_IGNORE  # mask pad

        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        # struct labels
        spec = self._spec_for_exam(exam)
        labels_struct = pack_struct_labels(r["headB_labels"], spec, exam)
        labels_eos = make_eos_targets(r["headB_labels"], spec)

        return {
            "exam_type": exam,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels_text": labels_text,
            "labels_struct": labels_struct,   # shape [spec.total_dim], float
            "labels_eos": labels_eos          # shape [len(spec.slots)], float {0,1}
        }

def _ensure_dict(obj):
    if isinstance(obj, str):
        return json.loads(obj)
    return dict(obj)

def _flatten_labels(headB_labels: dict) -> dict:
    """
    Flattens known namespaces and aggregates lesion info to a simple slot->value dict:
      - segment: first of 'segments' list (string)
      - lesion_type: union of all lesion['type'] (list of strings)
      - size_bucket: the largest bucket across lesions (string from FIELD_DICT['size']['buckets'])
      - actions: pass-through (list or string)
      - colonoscopy_quality.* and egd_specific.* hoisted to top level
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
    # union of lesion types
    lesion_types = []
    # pick largest size bucket across lesions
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
    # dedup types
    if lesion_types:
        out["lesion_type"] = sorted(list({x for x in lesion_types}))
    # largest size bucket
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

    # passthrough any already-flat known keys (won’t override computed)
    for k in ("segment", "lesion_type", "size_bucket", "count"):
        if k in d and k not in out:
            out[k] = d[k]

    return out

def pack_struct_labels(headB_labels, spec: StructSpec, exam_type: str) -> torch.Tensor:
    flat = _flatten_labels(_ensure_dict(headB_labels))
    vec = torch.zeros(spec.total_dim, dtype=torch.float32)

    def _to_index(value, slot_name: str):
        if value is None:
            return -1
        if isinstance(value, (int, float)) and float(value).is_integer():
            return int(value)
        if isinstance(value, str):
            names = classes_for_slot(slot_name, exam_type)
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
                except:
                    pass

        else:
            # ordinals/ranges are represented as categorical (0..C-1)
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
            except:
                present = 0
        tgt[i] = float(present)
    return tgt

