# src/datamod.py

import json, torch
import re, unicodedata
import inspect
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase
from typing import Dict, Any, Optional, List
from .schema import StructSpec, ALLOWED_BY_EXAM 
from .field_dict import ALLOWED_EXAM_TYPES, classes_for_slot
from utils.headB_name2idx import spec_dim_names
from utils.schema_utils import labels_eos_from_struct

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
    
    return None

def _union_classes(slot: str) -> List[str]:
    u = set()
    for ex in ALLOWED_EXAM_TYPES:          # {"EGD", "Colonoscopy"}
        u.update(classes_for_slot(slot, ex))
    return sorted(u)

_DIAG_PAT = re.compile(r"(?:【诊断】|诊断[:：])\s*(.*?)\s*(?:【建议】|建议[:：]|$)", re.S)
_ADV_PAT  = re.compile(r"(?:【建议】|建议[:：])\s*(.*)$", re.S)

def split_diag_adv(mixed: str) -> tuple[str, str]:
    s = (mixed or "").strip().replace("\r\n", "\n").replace("\r", "\n")
    d = (_DIAG_PAT.search(s).group(1).strip() if _DIAG_PAT.search(s) else "")
    a = (_ADV_PAT.search(s).group(1).strip()  if _ADV_PAT.search(s)  else "")
    if not d: d = "无"
    if not a: a = "无"
    return d, a

def _pick_eos_id_for_model(tok, *, chat_mode: bool) -> int | None:
    """
    EOS choice should follow *prompting style*, not just model family.

    - chat_mode=True  -> prefer <|im_end|> if tokenizer supports it
    - chat_mode=False -> use tok.eos_token_id (Qwen-Base usually <|endoftext|>)
    """
    if chat_mode:
        try:
            im_end = tok.convert_tokens_to_ids("<|im_end|>")
            unk = getattr(tok, "unk_token_id", None)
            if isinstance(im_end, int) and im_end >= 0 and (unk is None or im_end != int(unk)):
                return int(im_end)
        except Exception:
            pass  # fall through

    eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, (list, tuple)):
        eos = eos[0]
    return int(eos) if isinstance(eos, int) and eos >= 0 else None

def _needs_unified_names(spec: StructSpec, exam_type: str) -> bool:
    # if the spec includes slots that are not valid for this exam, it's a union spec
    if exam_type not in ("EGD", "Colonoscopy"):
        return True
    for s in spec.slots:
        allowed = ALLOWED_BY_EXAM.get(s.name, {"EGD", "Colonoscopy"})
        if exam_type not in allowed:
            return True
    return False

# --- robustly strip leaked DIAG/ADV from 镜下所见 ----------------
_LEAK_HEAD_PAT = re.compile(
    r"(?:<DIAG>|<ADV>|【诊断】|诊断[:：]|【建议】|建议[:：])",
    re.S,
)

def _strip_diag_adv_from_obs(obs: str) -> str:
    """
    Some datasets accidentally append诊断/建议 (or even <DIAG>/<ADV> tags)
    to the '镜下所见' column. This removes any such tail so Head-A only sees
    true '镜下所见' as input.
    """
    s = (obs or "").strip()
    m = _LEAK_HEAD_PAT.search(s)
    if m:
        # keep everything before the first diagnosis/advice marker
        return s[:m.start()].rstrip()
    return s

def _supports_apply_chat_template(tok) -> bool:
    return hasattr(tok, "apply_chat_template")

def _apply_chat(tok, messages, *, add_generation_prompt: bool, disable_thinking: bool, tokenize: bool):
    fn = tok.apply_chat_template
    try:
        sig = inspect.signature(fn)
    except Exception:
        sig = None

    kw = {}
    if sig is not None:
        if "tokenize" in sig.parameters:
            kw["tokenize"] = tokenize
        if "add_generation_prompt" in sig.parameters:
            kw["add_generation_prompt"] = add_generation_prompt
        if "return_tensors" in sig.parameters and tokenize:
            kw["return_tensors"] = "pt"
        if disable_thinking and ("enable_thinking" in sig.parameters):
            kw["enable_thinking"] = False

    try:
        return fn(messages, **kw)
    except TypeError:
        for k in ["enable_thinking", "add_generation_prompt", "return_tensors", "tokenize"]:
            if k in kw:
                kw.pop(k, None)
                try:
                    return fn(messages, **kw)
                except TypeError:
                    continue
        return fn(messages)

def _to_ids(x):
    # returns List[int]
    if isinstance(x, dict) and "input_ids" in x:
        x = x["input_ids"]
    # BatchEncoding acts dict-like; above covers it
    if torch.is_tensor(x):
        # [1, L] or [L]
        if x.dim() == 2:
            x = x[0]
        return x.tolist()
    if isinstance(x, list):
        # could be list[int] or list[list[int]]
        if len(x) > 0 and isinstance(x[0], list):
            return x[0]
        return x
    raise TypeError(f"Unexpected chat_template return type: {type(x)}")

# ---------------- dataset ----------------
class EndoDataset(Dataset):
    """
    Expects rows with:
      - '镜下所见' (input text; may be noisy, we strip any leaked诊断/建议)
      - '诊断/建议' (target text)
      - 'exam_type_id' ('EGD'/'Colonoscopy' or 0/1)
      - 'headB_labels' (JSON string or dict of slot->value)
    """
    def __init__(self,
                 rows,
                 tokenizer: PreTrainedTokenizerBase,
                 struct_specs: Dict[str, StructSpec],   # {"EGD": spec, "Colonoscopy": spec} or {"ALL": spec}
                 max_input=512, max_target=256,
                 use_instruct: bool = False,
                 chat_mode: bool = False,
                 disable_thinking: bool = False,
                 chat_system: str = "请根据镜下所见生成镜下诊断和建议，输出格式为：诊断：… 建议：…"):
        self.rows = rows
        self.tok = tokenizer
        self.struct_specs = struct_specs
        self.max_input = max_input
        self.max_target = max_target
        self.use_instruct = use_instruct
        self._unified = ("ALL" in struct_specs) and (len(struct_specs) == 1)
        self.chat_mode = chat_mode
        self.disable_thinking = disable_thinking
        self.chat_system = chat_system

        # print(f"[EndoDataset] unified={self._unified}  available_specs={list(self.struct_specs.keys())}")
    
        # Ensure tokenizer has pad token and left padding
        if self.tok.pad_token_id is None:
            self.tok.add_special_tokens({"pad_token": "<|pad|>"})
        self.tok.padding_side = "left"

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def _format_headA_prompt(obs: str, diag: str, adv: str) -> tuple[str, str]:
        """
        Build the instruction-style prompt/target for Head-A (text).
        - obs: 镜下所见 (diagnosis/advice already stripped)
        - diag: 诊断文本
        - adv: 建议文本
        Returns: (prompt_input, target_output)
        """
        def _clean(x: str) -> str:
            x = (x or "").strip()
            x = unicodedata.normalize("NFKC", x)
            # remove common wrappers / duplicates
            x = re.sub(r"^【?诊断】?[:：]\s*", "", x)
            x = re.sub(r"^Diagnosis[:：]?\s*", "", x, flags=re.I)
            x = re.sub(r"^【?建议】?[:：]\s*", "", x)
            x = re.sub(r"^Advice[:：]?\s*", "", x, flags=re.I)
            # collapse whitespace
            x = re.sub(r"\s+", " ", x).strip()
            return x or "无"  # fallback so tags are never empty

        diag = _clean(diag)
        adv  = _clean(adv)

        instr = "请根据“镜下所见”生成诊断和建议，并区分肠镜与胃镜；输出两行：诊断：… 建议：…"
        inp   = f"\n{obs}\n"
        tgt   = f"诊断：{diag}\n建议：{adv}"

        return f"{instr}\n{inp}", tgt

    def _spec_for_exam(self, exam_type: Optional[str]) -> StructSpec:
        # Unified: always use the unioned spec
        if self._unified:
            return self.struct_specs["ALL"]
        # Scoped: normalize then select
        ex = _norm_exam(exam_type)   # FIX: use global helper, not self._norm_exam
        if ex in self.struct_specs:
            return self.struct_specs[ex]
        raise KeyError(
            f"Unknown exam_type: {exam_type!r} (normalized: {ex!r}); "
            f"available specs: {list(self.struct_specs.keys())}"
        )

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]

        raw_obs = str(r["镜下所见"]).strip()
        obs = raw_obs
        obs = obs.replace("\r\n", "\n").replace("\r", "\n")
        # obs = _strip_diag_adv_from_obs(raw_obs)

        # Split combined field into DIAG/ADV
        mixed = r.get("诊断/建议", "")
        diag_txt, adv_txt = split_diag_adv(mixed)

        # Clean label to strict format
        def _clean_label(x: str) -> str:
            x = (x or "").strip()
            x = unicodedata.normalize("NFKC", x)
            x = re.sub(r"\s+", " ", x).strip()
            return x or "无"

        diag_txt = _clean_label(re.sub(r"^【?诊断】?[:：]\s*", "", diag_txt))
        adv_txt  = _clean_label(re.sub(r"^【?建议】?[:：]\s*", "", adv_txt))

        if self.chat_mode:
            tgt_text = f"诊断：{diag_txt}\n建议：{adv_txt}"
            assert tgt_text.startswith("诊断："), f"Bad chat target prefix: {tgt_text[:20]!r}"
        else:
            tgt_text = f"诊断：{diag_txt}\n建议：{adv_txt}"
        # normalize newlines for consistent tokenization    
        tgt_text = tgt_text.replace("\r\n", "\n").replace("\r", "\n")

        # ---------- build input text ----------
        if self.chat_mode and _supports_apply_chat_template(self.tok):
            # 1) Build messages WITHOUT assistant content
            messages = [
                {"role": "system", "content": self.chat_system},
                {"role": "user", "content": obs},
            ]

            # 2) Get an OPEN assistant turn: ... <|im_start|>assistant\n
            chat_out = _apply_chat(
                self.tok,
                messages,
                add_generation_prompt=True,   # IMPORTANT: open assistant
                disable_thinking=self.disable_thinking,
                tokenize=True,
            )
            prompt_ids = _to_ids(chat_out)
            prompt_ids = prompt_ids[-self.max_input:]

            target_ids = self.tok(
                tgt_text,  # tgt_text should be f"{diag_txt}\n建议：{adv_txt}"
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_target,
            )["input_ids"]

            # 5) Append EOS safely (handle list eos_token_id)
            # 5) Append EOS (model-aware)
            eos = _pick_eos_id_for_model(self.tok, chat_mode=True)
            if eos is not None:
                target_ids = target_ids[: self.max_target - 1] + [eos]

            inp_ids = prompt_ids
            tgt_ids = target_ids

        else:
            # Fallback (non-chat) — keep a stable format for ablations
            if self.use_instruct:
                instr = "请根据“镜下所见”生成诊断和建议，并区分肠镜与胃镜；输出两行：诊断：… 建议：…"
                inp_text = f"{instr}\n\n镜下所见：\n{obs}\n"
            else:
                inp_text = f"镜下所见：\n{obs}\n"

            enc_inp = self.tok(inp_text, add_special_tokens=False, truncation=True, max_length=self.max_input)
            enc_tgt = self.tok(tgt_text, add_special_tokens=False, truncation=True, max_length=self.max_target)
            tgt_ids = enc_tgt["input_ids"]
            eos = _pick_eos_id_for_model(self.tok, chat_mode=False)
            if eos is not None:
                tgt_ids = tgt_ids[: self.max_target - 1] + [eos]

            inp_ids = enc_inp["input_ids"]

        # Concatenate with cap: keep prompt intact; trim target
        max_len = self.max_input + self.max_target
        if len(inp_ids) >= max_len:
            kept_inp = inp_ids[-max_len:]
            kept_tgt = []
        else:
            room = max_len - len(inp_ids)
            kept_inp = inp_ids
            kept_tgt = tgt_ids[:room]

        full_ids = kept_inp + kept_tgt

        # Labels: ignore prompt, supervise target
        labels_text = [PAD_IGNORE] * len(full_ids)
        start_t = len(kept_inp)
        for i in range(start_t, len(full_ids)):
            labels_text[i] = full_ids[i]

        # LEFT pad to fixed length
        pad_id = self.tok.pad_token_id
        need = max_len - len(full_ids)
        if need > 0:
            full_ids     = [pad_id] * need + full_ids
            labels_text  = [PAD_IGNORE] * need + labels_text
        attention_mask = [0] * need + [1] * (max_len - need)

        input_ids      = torch.tensor(full_ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        labels_text    = torch.tensor(labels_text, dtype=torch.long)

        # Exam/spec selection
        exam_raw  = r["exam_type_id"]
        exam_norm = _norm_exam(exam_raw)

        if (not self._unified) and (exam_norm is None):
            raise ValueError(
                f"[EndoDataset] Bad exam_type_id at idx={idx}: {exam_raw!r}"
            )
        
        spec      = self._spec_for_exam(exam_norm)

        labels_struct = pack_struct_labels(r["headB_labels"], spec, exam_norm)
        # IMPORTANT: derive slot presence from what actually got packed.
        # This prevents "missing categorical slots" from being supervised as class-0.
        labels_eos = labels_eos_from_struct(labels_struct.unsqueeze(0), spec)[0]

        # ---- SANITY ASSERT: per-slot one-hot integrity (one-time / debug-safe)
        # Catches label leakage, stale buffers, or wrong span indexing.
        y = labels_struct
        for s in spec.slots:
            if s.kind in ("categorical", "ordinal_0_3", "range_0_9"):
                st, ed = int(s.start_idx), int(s.end_idx)
                v = y[st:ed]
                # allow either: absent (all zeros) OR exactly one active
                cnt = int((v > 0.5).sum().item())
                if cnt > 1:
                    raise AssertionError(
                        f"[STRUCT_SANITY] slot='{s.name}' "
                        f"kind={s.kind} active={cnt} "
                        f"exam={exam_norm} "
                        f"indices={list((v > 0.5).nonzero(as_tuple=False).view(-1).tolist())} "
                        f"values={v.tolist()}"
                    )

        # keep per-example exam type ALWAYS (for masking)
        exam_item = exam_norm if exam_norm is not None else "UNKNOWN"
        
        headB = _ensure_dict(r.get("headB_labels", {}))

        return {
            # per-example type (what eval needs)
            "exam_type": exam_item,          # keep existing key name
            "exam_types": [exam_item],         # optional: add explicit plural key if your collate expects it
            # (you can keep only one of these; see note below)

            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels_text": labels_text,
            "labels_struct": labels_struct,
            "labels_eos": labels_eos,
            "input_len": len(kept_inp),
            "target_len": len(kept_tgt),
            "headB_labels": headB,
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

    # 1) segment (multilabel)
    segs = d.get("segments")
    if isinstance(segs, list):
        out["segment"] = [s.strip() for s in segs if isinstance(s, str) and s.strip()]
    elif isinstance(segs, str) and segs.strip():
        out["segment"] = [segs.strip()]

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
    Pack Head-B labels into `spec`'s packed layout.
    IMPORTANT:
      - `spec` may be union ("ALL") layout
      - `exam_type` must be per-example ("EGD" or "Colonoscopy") so we can interpret integer ids safely
    """
    y = torch.zeros(spec.total_dim, dtype=torch.float32)

    # If exam_type is unknown, we cannot safely interpret integer-encoded labels
    if exam_type is None:
        return y

    d = _ensure_dict(headB_labels)

    # --- cache dim-names -> index map on the spec object (keyed by naming mode) ---
    exam_for_names = "ALL" if _needs_unified_names(spec, exam_type) else exam_type

    if not hasattr(spec, "_name_to_idx_by_exam"):
        spec._name_to_idx_by_exam = {}

    if exam_for_names not in spec._name_to_idx_by_exam:
        names = spec_dim_names(spec, exam_for_names)  # MUST match spec.total_dim ordering
        if len(names) != spec.total_dim:
            raise ValueError(
                f"spec_dim_names(len={len(names)}) != spec.total_dim({spec.total_dim}) "
                f"for exam_for_names={exam_for_names}"
            )
        spec._name_to_idx_by_exam[exam_for_names] = {n: i for i, n in enumerate(names)}

    name_to_idx = spec._name_to_idx_by_exam[exam_for_names]

    # Cache slot lookup for packing ordinal/range by index
    if not hasattr(spec, "_slot_by_name"):
        spec._slot_by_name = {s.name: s for s in spec.slots}
    slot_by_name = spec._slot_by_name

    def set_by_label(slot: str, lab: str):
        lab = str(lab).strip()
        if not lab:
            return
        key = f"{slot}:{lab}"
        j = name_to_idx.get(key)
        if j is not None:
            y[j] = 1.0
    
    def set_by_index(slot: str, idx: int):
        """For ordinal/range slots whose classes are implicit 0..K-1."""
        s = slot_by_name.get(slot, None)
        if s is None:
            return
        st, ed = int(s.start_idx), int(s.end_idx)
        K = ed - st
        try:
            ii = int(idx)
        except Exception:
            return
        if 0 <= ii < K:
            y[st + ii] = 1.0

    def ids_to_labels(slot: str, ids):
        """Map integer ids (scoped ordering) -> string labels using per-exam class list."""
        cls = classes_for_slot(slot, exam_type)  # scoped class list
        out = []
        for z in ids:
            try:
                zi = int(z)
            except Exception:
                continue
            if 0 <= zi < len(cls):
                out.append(cls[zi])
        return out

    # ---------------- segments ----------------
    segs = d.get("segments", None)
    if segs is None:
        segs = d.get("segment", [])  # tolerate legacy key

    if isinstance(segs, str):
        segs = [segs.strip()] if segs.strip() else []

    if isinstance(segs, (list, tuple)):
        if len(segs) and isinstance(segs[0], (int, float)):
            for lab in ids_to_labels("segment", segs):
                set_by_label("segment", lab)
        else:
            for s in segs:
                if s is None:
                    continue
                set_by_label("segment", s)

    # ---------------- actions ----------------
    acts = d.get("actions", []) or []
    if isinstance(acts, str):
        acts = [t.strip() for t in acts.replace("、", ",").split(",") if t.strip()]

    if isinstance(acts, (list, tuple)):
        if len(acts) and isinstance(acts[0], (int, float)):
            for lab in ids_to_labels("actions", acts):
                set_by_label("actions", lab)
        else:
            for a in acts:
                if a is None:
                    continue
                set_by_label("actions", a)

    # ---------------- lesions aggregation ----------------
    lesions = d.get("lesions", []) or []
    if isinstance(lesions, list):
        for L in lesions:
            if not isinstance(L, dict):
                continue

            # type -> lesion_type (multilabel)
            t = L.get("type", []) or []
            if isinstance(t, str):
                t = [t.strip()] if t.strip() else []
            if isinstance(t, (list, tuple)):
                if len(t) and isinstance(t[0], (int, float)):
                    for lab in ids_to_labels("lesion_type", t):
                        set_by_label("lesion_type", lab)
                else:
                    for ti in t:
                        if ti is None:
                            continue
                        set_by_label("lesion_type", ti)

            # size_bucket (categorical)
            sb = L.get("size_bucket", None)
            if sb is not None:
                if isinstance(sb, (int, float)):
                    for lab in ids_to_labels("size_bucket", [sb]):
                        set_by_label("size_bucket", lab)
                else:
                    set_by_label("size_bucket", sb)

            # count (if you model it as categorical classes)
            ct = L.get("count", None)
            if ct is not None:
                set_by_label("count", ct)

    # ---------------- colonoscopy_quality / egd_specific ----------------
    # If those fields exist as top-level categorical slots in spec, pack them by label too:
    cq = d.get("colonoscopy_quality", None)
    if isinstance(cq, dict):
        for k, v in cq.items():
            # only set if this slot exists in the union dim-name map
            # (prevents accidental packing of unknown keys)
            if v is None:
                continue
            # If slot exists, decide packing based on slot kind
            s = slot_by_name.get(k, None)
            if s is None:
                continue
            if s.kind in ("ordinal_0_3", "range_0_9"):
                # e.g. bbps_right=2 -> one-hot at offset 2 within its span
                set_by_index(k, v)
            elif isinstance(v, (int, float)):
                # categorical ids (if any) map through per-exam class list
                labs = ids_to_labels(k, [v])
                for lab in labs:
                    set_by_label(k, lab)
            else:
                set_by_label(k, v)

    egd = d.get("egd_specific", None)
    if isinstance(egd, dict):
        for k, v in egd.items():
            if v is None:
                continue
            s = slot_by_name.get(k, None)
            if s is None:
                continue
            if s.kind in ("ordinal_0_3", "range_0_9"):
                set_by_index(k, v)
            elif isinstance(v, (int, float)):
                labs = ids_to_labels(k, [v])
                for lab in labs:
                    set_by_label(k, lab)
            else:
                set_by_label(k, v)

    return y

