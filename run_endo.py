# run_endo.py

import os, math, json, argparse, random, time, wandb
import pandas as pd
import re, unicodedata
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import asdict

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_scheduler, StoppingCriteriaList, GenerationConfig
from peft import PeftModel, LoraConfig, get_peft_model, TaskType

# local imports (your package)
from src.schema import build_struct_spec
from src.datamod import EndoDataset, PAD_IGNORE
from src.dataloader import collate_fn
from src.model import DualHeadLM
from src.losses import total_loss, LossWeights
from src.field_dict import FIELD_DICT
from src.metrics import (
    rouge_l_char_corpus, chrf_corpus, bertscore_f1_corpus,
    text_score, struct_f1s, struct_score, consistency_macro_f1, endo_score
)
from utils.schema_utils import make_eos_family_mask
from utils.headB_name2idx import headb_names_union
from utils.alignment_utils import make_alignment
from utils.slot_extractors import extract_slots_with_pattern_map
#from utils.stoptag import StopOnTag

# -----------------------------
# Utils
# -----------------------------
def set_seed(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True  # faster kernels

def parse_args():
    ap = argparse.ArgumentParser()

    # data / model
    ap.add_argument("--csv_path", type=str, required=True)
    ap.add_argument("--base_model", type=str, required=True, help="e.g., Qwen/Qwen3-0.6B")
    ap.add_argument("--exam_type", type=str, default="Colonoscopy", choices=["Colonoscopy", "EGD", "both"])
    ap.add_argument("--unified_spec", action="store_true", help="Use exam_type_scoped=False to train both exam types together")
    ap.add_argument("--max_input", type=int, default=512)
    ap.add_argument("--max_target", type=int, default=256)
    ap.add_argument("--prompt", action="store_true",
                help="Wrap Head-A with instruction tags (<INSTR>/<INPUT>/<DIAG>/<ADV>)")
    
    # LoRA
    ap.add_argument("--lora", action="store_true", help="Enable LoRA PEFT on the backbone")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.05)

    # train
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--scheduler", type=str, default="cosine", choices=["linear", "cosine"])
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--accum_steps", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--bf16", action="store_true")

    # losses
    ap.add_argument("--w_text", type=float, default=1.0)
    ap.add_argument("--w_struct", type=float, default=1.0)
    ap.add_argument("--w_eos", type=float, default=0.5)

    # misc
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--save", action="store_true", help="Whether to save model checkpoints (default: False)")
    ap.add_argument("--save_dir", type=str, default="ckpts/run1")
    ap.add_argument("--save_best", action="store_true")
    ap.add_argument("--resume", type=str, default="", help="path to *.pt to resume model weights")
    ap.add_argument("--overfit_small", type=int, default=0, help="if >0, train on just N samples to sanity-check")

    # wandb
    ap.add_argument("--wandb_project", type=str, default="endo-report-gen")
    ap.add_argument("--wandb_entity", type=str, default=None)
    ap.add_argument("--wandb_group", type=str, default=None)
    ap.add_argument("--wandb_tags", type=str, default="", help="comma-separated tags")
    ap.add_argument("--wandb_mode", type=str, default=None, choices=[None, "online", "offline", "disabled"])
    ap.add_argument("--wandb_id", type=str, default=None, help="resume id (optional). Use with --wandb_mode=online.")
    ap.add_argument("--watch_model", action="store_true", help="wandb.watch(model) (can be heavy)")

    return ap.parse_args()

def load_rows(csv_path):
    df = pd.read_csv(csv_path)
    need = {"镜下所见","诊断/建议","exam_type_id","headB_labels"}
    missing = need - set(df.columns)
    assert not missing, f"CSV missing columns: {missing}"
    return df.to_dict("records")

def filter_rows(rows, exam_type):
    if exam_type == "both":
        return rows
    out = []
    for r in rows:
        ex = r["exam_type_id"]
        if isinstance(ex, str):
            keep = (ex == exam_type)
        else:
            # numeric fallback: 0->EGD, 1->Colonoscopy
            keep = (("EGD","Colonoscopy")[int(ex)] == exam_type)
        if keep:
            out.append(r)
    return out

def init_wandb(args, config_dict):
    """
    Safe W&B init with offline/disabled support.
    """

    mode = args.wandb_mode or os.environ.get("WANDB_MODE")
    if mode == "disabled":
        os.environ["WANDB_MODE"] = "disabled"

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=args.wandb_group,
        tags=[t.strip() for t in args.wandb_tags.split(",") if t.strip()],
        config=config_dict,
        mode=mode,
        id=args.wandb_id,
        resume="allow" if args.wandb_id else None,
        settings=wandb.Settings(start_method="thread")
    )
    return run

def main():
    args = parse_args()
    set_seed(args.seed)
    print(f"[config] Checkpoint saving: {args.save}")
    if args.save:
        os.makedirs(args.save_dir, exist_ok=True)

    # -------- Tokenizer --------
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=True)
    
    # IMPORTANT: decoder-only models prefer left padding for generation
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": "<|pad|>"})
   
    # Add instruction tags so they tokenize as single tokens
    INSTR_TOKS = ["<INSTR>", "</INSTR>", "<INPUT>", "</INPUT>", "<DIAG>", "</DIAG>", "<ADV>", "</ADV>"]
    tok.add_special_tokens({"additional_special_tokens": sorted(set(INSTR_TOKS + tok.additional_special_tokens))})
    #add a stopping criterion so decode exits as soon as it’s produced
    #stops = StoppingCriteriaList([StopOnTag(tok, "</DIAG>")])

    # Save tokenizer for later inference / consistency
    if args.save:
        os.makedirs(args.save_dir, exist_ok=True)
        tok.save_pretrained(os.path.join(args.save_dir, "tokenizer"))
        print(f"[save] tokenizer with vocab_size={len(tok)} saved to {args.save_dir}/tokenizer")

    # -------- Data --------
    rows = load_rows(args.csv_path)  
    rows = filter_rows(rows, args.exam_type)
    if args.overfit_small > 0:
        rows = rows[:args.overfit_small]

    # schema/spec
    if args.unified_spec:
        specs = build_struct_spec(exam_type_scoped=False)
        spec = specs["ALL"]
    else:
        specs = build_struct_spec(exam_type_scoped=True)
        if args.exam_type == "both":
            raise ValueError("Training both exam types requires --unified_spec (or implement exam-type bucketing).")
        spec = specs[args.exam_type]
    
     # ---- debug print for spec sanity ----
    print(f"[spec] kind={'ALL' if args.unified_spec else args.exam_type}  "
          f"total_dim={spec.total_dim}  segment_span={spec.span('segment').start}:{spec.span('segment').stop}")

    ds = EndoDataset(rows, tok, specs, max_input=args.max_input, max_target=args.max_target, use_instruct=args.prompt)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)

    # -------- Model --------
    model = DualHeadLM(model_name=args.base_model, struct_spec=spec)
    
    # 1) Make tokenizer/backbone shapes align BEFORE LoRA wrapping
    model.backbone.resize_token_embeddings(len(tok))
    model.backbone.config.pad_token_id = tok.pad_token_id
    model.backbone.config.eos_token_id = tok.eos_token_id
    
    # 2) Wrap ONLY the backbone with LoRA so your custom heads remain trainable
    if args.lora:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], 
        )
        model.backbone = get_peft_model(model.backbone, lora_config)
        try:
            model.backbone.print_trainable_parameters()
        except Exception:
            pass

    if args.resume:
        if args.lora:
            model.backbone = PeftModel.from_pretrained(model.backbone, args.resume)
            print(f"[resume] loaded LoRA adapter from {args.resume}")
        else:
            ckpt = torch.load(args.resume, map_location="cpu")
            model.load_state_dict(ckpt["model"], strict=False)
            print(f"[resume] loaded weights from {args.resume}")
    
    # 3) (Re)apply a clean generation config LAST so warnings go away
    gc = GenerationConfig.from_model_config(model.backbone.config)
    gc.do_sample = False
    gc.pad_token_id = int(tok.pad_token_id)
    gc.eos_token_id = int(model.backbone.config.eos_token_id or tok.eos_token_id)
    model.backbone.generation_config = gc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # -------- Optimizer / Scheduler --------
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, math.ceil(len(ds) / args.batch_size))
    total_steps = args.epochs * steps_per_epoch // max(1, args.accum_steps)

    sched = get_scheduler(
        name=args.scheduler,
        optimizer=optim,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps,
    )

    use_autocast = args.fp16 or args.bf16
    autocast_dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else None)
    scaler = torch.amp.GradScaler(enabled=args.fp16 and torch.cuda.is_available())

    W = LossWeights(args.w_text, args.w_struct, args.w_eos)

    eos_mask = make_eos_family_mask(spec, {"segment","lesion_type","actions"})
    print(f"EOS keep sum = {int(eos_mask.sum().item())} / {len(spec.slots)}")

    precision_mode = (
        "fp16" if args.fp16 else
        "bf16" if args.bf16 else
        "fp32"
    )
    print(f"[precision] mode={precision_mode}  autocast={use_autocast}  dtype={autocast_dtype}")

    # -------- Save Config & Init W&B --------
    # Build config in-memory ALWAYS, write to disk ONLY if --save
    cfg_to_save = {**vars(args), "loss_weights": asdict(W)}

    if args.save:
        train_cfg_path = os.path.join(args.save_dir, "train_config.json")
        with open(train_cfg_path, "w") as f:
            json.dump(cfg_to_save, f, ensure_ascii=False, indent=2)

    wandb_run = init_wandb(args, cfg_to_save)
    if wandb_run is not None:
        wandb.config.update({"vocab_size": len(tok), 
                             "num_samples": len(ds),
                             "spec/mode": "ALL" if args.unified_spec else args.exam_type,
                             "spec/total_dim": spec.total_dim,
                             "spec/segment_span": (
                                    spec.span("segment").start,
                                    spec.span("segment").stop
                                ),
                            }, allow_val_change=True)
        if args.watch_model:
            wandb.watch(model, log="gradients", log_freq=max(1, args.log_every), log_graph=False)

    print(f"[config] save_dir={args.save_dir}, total_steps={total_steps}, fp16={args.fp16}, bf16={args.bf16}")

    # ---- Evaluation  -----------------
    def _decode_labels_to_text(labels_ids, tokenizer):
        ids = labels_ids.detach().cpu().clone()
        ids[ids == PAD_IGNORE] = tokenizer.pad_token_id
        texts = []
        for row in ids.tolist():                          # row is List[int]
            toks = [t for t in row if t != tokenizer.pad_token_id]
            texts.append(tokenizer.decode(toks, skip_special_tokens=True))
        return texts

    def _safe_sigmoid_np(x):
        import numpy as np
        x = np.clip(x, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-x))

    def _norm(s: str) -> str:
        s = unicodedata.normalize("NFKC", s or "").strip()
        s = re.sub(r"\s+", " ", s)
        s = "".join(ch.lower() if "A" <= ch <= "Z" or "a" <= ch <= "z" else ch for ch in s)
        return s

    def _uniq(xs):
        out, seen = [], set()
        for x in xs:
            if x and x not in seen:
                seen.add(x); out.append(x)
        return out

    def _alias_bucket(canon_name: str, extra: List[str]) -> List[str]:
        items = [canon_name] + list(extra or [])
        return _uniq([_norm(x) for x in items if isinstance(x, str)])

    def _safe_list(x): return x if isinstance(x, list) else []
    def _safe_dict(x): return x if isinstance(x, dict) else {}

    def build_alias_map_endo(FD: Dict, include_families=None) -> Tuple[Dict[int, List[str]], Dict[int, str]]:
        """
        include_families: e.g., {"segments","lesion_type","actions"}.
        Produces:
        alias_map: {idx: [aliases...]}, index_to_name: {idx: "family:label"}
        """
        if include_families is None:
            include_families = {"segments","orientation","lesion_type","actions","count","size_bucket","classifications"}

        alias_map: Dict[int, List[str]] = {}
        index_to_name: Dict[int, str] = {}
        idx = 0

        # segments (EGD + Colonoscopy + segment_aliases)
        if "segments" in include_families:
            segs = _safe_dict(FD.get("segments"))
            seg_aliases = _safe_dict(FD.get("colonoscopy_polyp_specific", {})).get("segment_aliases", {})
            buckets: Dict[str, List[str]] = {}
            for exam_type in ["EGD", "Colonoscopy"]:
                for s in _safe_list(segs.get(exam_type, [])):
                    buckets.setdefault(s, [])
            for alias, can in seg_aliases.items():
                buckets.setdefault(can, []).append(alias)
            for can in sorted(buckets.keys()):
                alias_map[idx] = _alias_bucket(can, buckets[can])
                index_to_name[idx] = f"segment:{can}"
                idx += 1

        if "lesion_type" in include_families:
            lt = _safe_dict(FD.get("lesion_type"))
            lt_canon = _safe_list(lt.get("canon"))
            lt_alias_map = _safe_dict(lt.get("aliases"))
            for can in sorted(lt_canon):
                extras = [a for a, c in lt_alias_map.items() if c == can]
                alias_map[idx] = _alias_bucket(can, extras)
                index_to_name[idx] = f"lesion_type:{can}"
                idx += 1

        if "actions" in include_families:
            act = _safe_dict(FD.get("actions"))
            act_canon = _safe_list(act.get("canon"))
            act_alias_map = _safe_dict(act.get("aliases"))
            for can in sorted(act_canon):
                extras = [a for a, c in act_alias_map.items() if c == can]
                alias_map[idx] = _alias_bucket(can, extras)
                index_to_name[idx] = f"actions:{can}"
                idx += 1

        if "orientation" in include_families:
            ori = _safe_dict(FD.get("orientation"))
            ori_canon = _safe_list(ori.get("canon"))
            ori_ali = _safe_dict(ori.get("aliases"))
            for can in sorted(ori_canon):
                extras = [a for a, c in ori_ali.items() if c == can]
                alias_map[idx] = _alias_bucket(can, extras)
                index_to_name[idx] = f"orientation:{can}"
                idx += 1

        if "count" in include_families:
            cnt = _safe_dict(FD.get("count"))
            for can in sorted(_safe_list(cnt.get("canon"))):
                alias_map[idx] = _alias_bucket(can, [])
                index_to_name[idx] = f"count:{can}"
                idx += 1

        if "size_bucket" in include_families:
            size = _safe_dict(FD.get("size"))
            for can in sorted(_safe_list(size.get("buckets"))):
                alias_map[idx] = _alias_bucket(can, [])
                index_to_name[idx] = f"size_bucket:{can}"
                idx += 1

        return alias_map, index_to_name

    def build_pattern_map_from_alias_map(alias_map: Dict[int, List[str]], word_boundaries_for_latin=True):
        """Compile regexes from aliases; use \\b only for ASCII (never for CJK)."""
        pat_map: Dict[int, List[re.Pattern]] = {}
        for i, aliases in alias_map.items():
            pats, ded = [], {}
            for a in aliases:
                if not a: continue
                ascii_only = all(ord(ch) < 128 for ch in a)
                rx = (r"\b" + re.escape(a) + r"\b") if (ascii_only and word_boundaries_for_latin) else re.escape(a)
                try:
                    p = re.compile(rx)
                    ded[(p.pattern, p.flags)] = p
                except re.error:
                    pass
            pat_map[i] = list(ded.values())
        return pat_map

    @torch.no_grad()
    def evaluate(
        model,
        data_loader,
        tokenizer,
        FIELD_DICT,
        *,
        families = {"segments","lesion_type","actions"},
        device = "cuda",
        num_eval_batches = 2,
        max_new_tokens = 128,
        bert_lang = "zh",
        wandb_run = None
    ):
        """
        Light, in-process evaluation that computes:
        - Text metrics (ROUGE-L char, ChrF, BERTScore-F1) -> TextScore
        - Structural F1 (macro/micro) on Head-B -> StructScore
        - A↔B consistency via pattern-map extraction -> ConsistScore
        - EndoScore as a weighted blend
        Falls back gracefully if FIELD_DICT is missing (skips consistency).
        """
        model.eval()

        # 1) Build Head-B column names and alignment
        headb_names = headb_names_union(FIELD_DICT) if FIELD_DICT else []
        if FIELD_DICT:
            alias_map, index_to_name = build_alias_map_endo(FIELD_DICT, include_families=families)
            pattern_map = build_pattern_map_from_alias_map(alias_map)
            E_idx, B_idx, mask, headB_name_to_idx = make_alignment(families, index_to_name, headb_names)
        else:
            alias_map, index_to_name, pattern_map = {}, {}, {}
            E_idx, B_idx = [], []

        # 2) Accumulators
        preds_text, refs_text = [], []
        Y_true_struct, Y_pred_struct = [], []
        Y_from_text_inter, Y_from_headB_inter = [], []

        # 3) Iterate a few batches
        taken = 0
        start_loop = time.time()
        for batch in data_loader:
            if taken >= num_eval_batches:
                break
            taken += 1
            print(f"[eval] batch {taken}/{num_eval_batches} …", flush=True)
            
            try:
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels_text    = batch["labels_text"].to(device)
                labels_struct  = batch["labels_struct"].to(device)  # [B, total_dim]

                # Head-A generation
                g0 = time.time()
                gen_out = model.backbone.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask.long(),
                    max_new_tokens=max_new_tokens,
                    num_beams=1,
                    eos_token_id=model.backbone.generation_config.eos_token_id,
                    pad_token_id=model.backbone.generation_config.pad_token_id,
                    use_cache=True,
                    return_dict_in_generate=True,     # <-- add this
                    output_scores=False,
                )
                gen_ids = gen_out.sequences
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                print(f"[eval]   generate() took {time.time()-g0:.2f}s", flush=True)
                
                preds_text.extend(tokenizer.batch_decode(gen_ids.detach().cpu().tolist(), skip_special_tokens=True))
                refs_text.extend(_decode_labels_to_text(labels_text, tokenizer))

                # Head-B forward pass (logits)
                f0 = time.time()
                lm_logits, struct_logits, eos_logits = model(input_ids=input_ids, attention_mask=attention_mask)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                logits_np = struct_logits.detach().float().cpu().numpy()
                labels_np = labels_struct.detach().float().cpu().numpy()
                print(f"[eval]   forward() took {time.time()-f0:.2f}s", flush=True)

                # Restrict to families for structural F1
                if len(B_idx) > 0:
                    Y_true_struct.append(labels_np[:, B_idx])
                    Y_pred_struct.append(logits_np[:, B_idx])
                else:
                    # if no alignment info, evaluate on full vector
                    Y_true_struct.append(labels_np)
                    Y_pred_struct.append(logits_np)

                # Build A (from Head-A text) on extractor space and project to B space
                if FIELD_DICT and len(B_idx) > 0:
                    texts_batch = preds_text[-input_ids.size(0):]
                    E = extract_slots_with_pattern_map(texts_batch, len(index_to_name), pattern_map)  # [B, L_E] bool
                    probs = _safe_sigmoid_np(logits_np)
                    Bbin  = (probs >= 0.5)
                    A_inter = np.zeros((E.shape[0], len(headb_names)), dtype=bool)
                    B_inter = np.zeros((E.shape[0], len(headb_names)), dtype=bool)
                    A_inter[:, B_idx] = E[:, E_idx]
                    B_inter[:, B_idx] = Bbin[:, B_idx]
                    Y_from_text_inter.append(A_inter[:, B_idx])
                    Y_from_headB_inter.append(B_inter[:, B_idx])
            
            except Exception as e:
                # Skip only this batch; keep eval going
                print(f"[eval] batch {taken} skipped due to error: {e}", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            
        print(f"[eval] loop total {time.time()-start_loop:.2f}s", flush=True)

        # 4) Concatenate
        y_true = np.concatenate(Y_true_struct, axis=0) if Y_true_struct else np.zeros((0, 0), dtype=np.float32)
        y_pred = np.concatenate(Y_pred_struct, axis=0) if Y_pred_struct else np.zeros((0, 0), dtype=np.float32)
        if Y_from_text_inter and Y_from_headB_inter:
            yA = np.concatenate(Y_from_text_inter, axis=0)
            yB = np.concatenate(Y_from_headB_inter, axis=0)
        else:
            yA = np.zeros((0, 0), dtype=bool)
            yB = np.zeros((0, 0), dtype=bool)

        # 5) Compute metrics
        rougeL = rouge_l_char_corpus(preds_text, refs_text)
        chrf   = chrf_corpus(preds_text, refs_text)
        bertF = 0.0
        # bertF  = bertscore_f1_corpus(preds_text, refs_text, lang=bert_lang, device=device if "cuda" in str(device) else None)
        A_text = text_score(bertF, rougeL, chrf, w=(0.5, 0.3, 0.2))

        if y_true.size > 0:
            s = struct_f1s(y_true, y_pred, threshold=0.5, is_logits=True)
            B_struct = struct_score(s["f1_macro"], s["f1_micro"], alpha=0.7)
        else:
            s = {"f1_macro": 0.0, "f1_micro": 0.0}
            B_struct = 0.0

        if yA.size > 0 and yB.size > 0 and yA.shape == yB.shape:
            AB_consist = consistency_macro_f1(yA, yB)
        else:
            AB_consist = 0.0

        final_endo = endo_score(A_text, B_struct, AB_consist, weights={"A":0.4,"B":0.4,"AB":0.2})

        # 6) Print + wandb
        print("\n=== Eval (mini) ===")
        print(f"Samples: {len(preds_text)}")
        print(f"Text → ROUGE-L={rougeL:.4f}  ChrF={chrf:.4f}  BERT-F1={bertF:.4f}  TextScore={A_text:.4f}")
        print(f"Struct → macroF1={s['f1_macro']:.4f}  microF1={s['f1_micro']:.4f}  StructScore={B_struct:.4f}")
        print(f"A↔B   → ConsistScore={AB_consist:.4f}")
        print(f"EndoScore={final_endo:.4f}")

        if wandb_run is not None:
            wandb_run.log({
                "eval/samples": len(preds_text),
                "eval/rougeL": rougeL,
                "eval/chrf": chrf,
                "eval/bertF1": bertF,
                "eval/TextScore": A_text,
                "eval/struct_macroF1": s["f1_macro"],
                "eval/struct_microF1": s["f1_micro"],
                "eval/StructScore": B_struct,
                "eval/ConsistScore": AB_consist,
                "eval/EndoScore": final_endo,
            })

        return {
            "TextScore": A_text, "StructScore": B_struct, "ConsistScore": AB_consist, "EndoScore": final_endo,
            "rougeL": rougeL, "chrf": chrf, "bertF1": bertF,
            "struct_f1_macro": s["f1_macro"], "struct_f1_micro": s["f1_micro"],
            "E_idx": E_idx if FIELD_DICT else [], "B_idx": B_idx if FIELD_DICT else [],
            "headb_names": headb_names, "index_to_name": index_to_name
        }

    # -------- Train Loop --------
    print("\nTrain start......\n")
    best = float("inf")
    global_step = 0
    did_shape_assert = False
    for ep in range(1, args.epochs + 1):
        model.train()
        running = {"L_total": 0.0, "L_text": 0.0, "L_struct": 0.0, "L_eos": 0.0}
        accum_count = 0
        step_start = time.time()

        for step, batch in enumerate(dl, start=1):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_text    = batch["labels_text"].to(device)
            labels_struct  = batch["labels_struct"].to(device)
            labels_eos     = batch["labels_eos"].to(device)            

            with torch.amp.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", dtype=autocast_dtype, enabled=use_autocast):
                lm_logits, struct_logits, eos_logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss, parts = total_loss(
                    lm_logits, labels_text, 
                    struct_logits, labels_struct, 
                    eos_logits, labels_eos, 
                    spec, W,
                    eos_keep_families={"segment","lesion_type","actions"},
                )
                
                # ---- non-finite loss guard (every batch) ----
                if not torch.isfinite(loss):
                    print(f"[warn] ep{ep} step{step}: non-finite loss: {parts}")
                    optim.zero_grad(set_to_none=True)
                    continue

                # Optional visibility into LM targets
                lm_valid = int((labels_text != PAD_IGNORE).sum().item())
                if lm_valid == 0:
                    print(f"[warn] ep{ep} step{step}: zero LM targets in batch; continuing")
                    # you can choose to continue; lm_loss will return 0.0 now

                # Skip non-finite losses (defensive during debugging)
                if not torch.isfinite(torch.as_tensor(parts["L_total"])):
                    print(f"[warn] ep{ep} step{step}: non-finite loss: {parts}")
                    optim.zero_grad(set_to_none=True)
                    continue

                # ---- one-time diagnostics & shape sanity ----
                if not did_shape_assert:
                    # 1) Check all logits for NaNs / Infs
                    for nm, t in [
                        ("lm_logits", lm_logits),
                        ("struct_logits", struct_logits),
                        ("eos_logits", eos_logits),
                    ]:
                        if not torch.isfinite(t).all():
                            nf = (~torch.isfinite(t)).sum().item()
                            print(f"[nan] {nm} has {nf} non-finite values, shape={tuple(t.shape)}")
                            raise RuntimeError(f"Non-finite {nm}")

                    # 2) Check labels for NaNs / Infs
                    for nm, t in [
                        ("labels_struct", labels_struct),
                        ("labels_eos", labels_eos),
                        ("labels_text", labels_text.float()),
                    ]:
                        if not torch.isfinite(t).all():
                            print(f"[nan] {nm} has non-finite values")
                            raise RuntimeError(f"Non-finite {nm}")

                    # 3) Shape match once
                    sdim, edim = struct_logits.shape[-1], eos_logits.shape[-1]
                    if sdim != spec.total_dim or edim != len(spec.slots):
                        print(
                            f"[shape-mismatch] struct_logits={struct_logits.shape}, eos_logits={eos_logits.shape}, "
                            f"spec.total_dim={spec.total_dim}, num_slots={len(spec.slots)}"
                        )
                    assert sdim == spec.total_dim and edim == len(spec.slots)
                    print(f"[shape-ok] struct={sdim}, eos={edim} matched spec.")

                    did_shape_assert = True

            # scale for accumulation
            loss = loss / max(1, args.accum_steps)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            accum_count += 1
            grad_norm = None  # will log on optimizer step
            did_step = False

            if accum_count >= args.accum_steps:
                if args.grad_clip and args.grad_clip > 0:
                    if scaler.is_enabled():
                        scaler.unscale_(optim)
                    # Capture grad norm via clip helper (returns total norm)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
                    if wandb_run is not None:
                        wandb.log({"train/grad_norm": float(grad_norm)}, step=global_step)
                if scaler.is_enabled():
                    scaler.step(optim)
                    scaler.update()
                else:
                    optim.step()
                optim.zero_grad(set_to_none=True)
                sched.step()
                accum_count = 0
                global_step += 1
                did_step = True

            # running stats (un-averaged over accum)
            for k in running.keys():
                running[k] += parts[k]

            # periodic console + wandb logs
            if (step % args.log_every) == 0:
                denom = float(args.log_every)
                dt = time.time() - step_start
                step_start = time.time()
                # rough tokens/sec proxy: batch_size * max_input per log window (prefill-heavy)
                toks = args.batch_size * args.max_input * args.log_every
                tps = toks / max(dt, 1e-8)

                msg = (f"[ep {ep}] step {step:>5}  gs {global_step:>5}  "
                       f"L_total={running['L_total']/denom:.4f}  "
                       f"L_text={running['L_text']/denom:.4f}  "
                       f"L_struct={running['L_struct']/denom:.4f}  "
                       f"L_eos={running['L_eos']/denom:.4f}  "
                       f"toks/s~{tps:.1f}")
                print(msg)

                if wandb_run is not None:
                    log_dict = {
                        "train/L_total": running["L_total"]/denom,
                        "train/L_text": running["L_text"]/denom,
                        "train/L_struct": running["L_struct"]/denom,
                        "train/L_eos": running["L_eos"]/denom,
                        "train/tokens_per_s_approx": tps,
                        "train/epoch": ep,
                        "train/step_in_epoch": step,
                        "train/global_step": global_step,
                        "train/lr": optim.param_groups[0]["lr"],
                    }
                    if grad_norm is not None and did_step:
                        log_dict["train/grad_norm"] = grad_norm
                    wandb.log(log_dict, step=global_step)

                for k in running.keys():
                    running[k] = 0.0 

        print("\Done train!\n")
        # save epoch ckpt
        if args.save:
            if args.lora:
                # Save ONLY the LoRA adapter (small) from the backbone
                adapter_dir = os.path.join(args.save_dir, f"epoch{ep}_lora")
                os.makedirs(adapter_dir, exist_ok=True)

                # Save LoRA weights & config (creates adapter_config.json + adapter_model.safetensors)
                model.backbone.save_pretrained(adapter_dir)

                # Add a tiny meta file with run-specific info (handy when resuming)
                try:
                    meta = {
                        "epoch": ep,
                        "global_step": global_step,
                        "spec_kind": ("ALL" if args.unified_spec else args.exam_type),
                    }
                    with open(os.path.join(adapter_dir, "meta.json"), "w") as f:
                        json.dump(meta, f, ensure_ascii=False, indent=2)
                except Exception as e:
                    print(f"[save:lora] warning: failed to write meta.json: {e}")

                print(f"[save:lora] {adapter_dir}")
                if wandb_run is not None:
                    wandb.log({"ckpt/adapter_epoch": ep, "ckpt/adapter_path": adapter_dir}, step=global_step)

                # ---- optional best-by-last-epoch loss (same rule you had) ----
                if args.save_best and parts["L_total"] < best:
                    best = parts["L_total"]
                    best_dir = os.path.join(args.save_dir, "best_lora")
                    os.makedirs(best_dir, exist_ok=True)
                    model.backbone.save_pretrained(best_dir)
                    try:
                        with open(os.path.join(best_dir, "meta.json"), "w") as f:
                            json.dump({"best_L_total": best, "spec_kind": ("ALL" if args.unified_spec else args.exam_type)}, f, ensure_ascii=False, indent=2)
                    except Exception as e:
                        print(f"[best:lora] warning: failed to write meta.json: {e}")
                    print(f"[best:lora] {best_dir}  L_total={best:.4f}")
                    if wandb_run is not None:
                        wandb.log({"ckpt/best_L_total": best, "ckpt/best_adapter_path": best_dir}, step=global_step)

            else:
                # Full model checkpoint (non-LoRA)
                ckpt_path = os.path.join(args.save_dir, f"epoch{ep}.pt")
                torch.save(
                    {
                        "model": model.state_dict(),
                        "spec_kind": ("ALL" if args.unified_spec else args.exam_type),
                        "epoch": ep,
                        "global_step": global_step,
                    },
                    ckpt_path,
                )
                print(f"[save] {ckpt_path}")
                if wandb_run is not None:
                    wandb.log({"ckpt/epoch": ep, "ckpt/path": ckpt_path}, step=global_step)

                # ---- optional best-by-last-epoch loss (crude but simple) ----
                if args.save_best and parts["L_total"] < best:
                    best = parts["L_total"]
                    best_path = os.path.join(args.save_dir, "best.pt")
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "spec_kind": ("ALL" if args.unified_spec else args.exam_type),
                            "epoch": ep,
                            "global_step": global_step,
                            "best_L_total": best,
                        },
                        best_path,
                    )
                    print(f"[best] {best_path}  L_total={best:.4f}")
                    if wandb_run is not None:
                        wandb.log({"ckpt/best_L_total": best, "ckpt/best_path": best_path}, step=global_step)
        else:
            print(f"[skip-save] Epoch {ep}: checkpoints disabled (--save False)")
            if wandb_run is not None:
                wandb.log({"ckpt_skipped": True, "epoch": ep}, step=global_step)
    
    # -----Eval loop -------------
    print("\nEvaluation start......\n")

    print("[genconf] eos:", model.backbone.generation_config.eos_token_id, type(model.backbone.generation_config.eos_token_id))
    print("[genconf] pad:", model.backbone.generation_config.pad_token_id, type(model.backbone.generation_config.pad_token_id))
    print("[config ] eos:", model.backbone.config.eos_token_id, type(model.backbone.config.eos_token_id))
    print("[tok    ] eos:", tok.eos_token_id, type(tok.eos_token_id), " pad:", tok.pad_token_id, type(tok.pad_token_id))

    try:
        # If you later add a real val loader, bind it to `val_loader` before this point.
        data_loader_for_eval = dl
        eval_res = evaluate(
            model=model,
            data_loader=data_loader_for_eval,
            tokenizer=tok,
            FIELD_DICT=FIELD_DICT,
            families={"segments","lesion_type","actions"},
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            num_eval_batches=args.batch_size,
            max_new_tokens=args.max_target,
            bert_lang="zh",
            wandb_run=wandb_run
        )
    except Exception as e:
        print(f"[eval] skipped due to error: {e}")
    
    print("\nDone evaluation!\n")
    
    if wandb_run is not None:
        wandb_run.finish()

if __name__ == "__main__":
    main()

