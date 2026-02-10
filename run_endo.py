# run_endo.py

import os, math, json, argparse, random, time, wandb
import pandas as pd
import re, unicodedata
import numpy as np
import logging

from tqdm.auto import tqdm
from typing import Optional, Dict, List, Tuple
from dataclasses import asdict
from safetensors.torch import load_file
from collections import defaultdict

import torch
import torch.distributed as dist
import torch.nn.functional as F
import deepspeed
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_scheduler, GenerationConfig, StoppingCriteriaList
from transformers.utils import logging as hf_logging
from peft import PeftModel, PeftConfig, LoraConfig, get_peft_model

# local imports (your package)
from src.schema import build_struct_spec
from src.datamod import EndoDataset, PAD_IGNORE, _apply_chat, _to_ids, _needs_unified_names
from src.dataloader import collate_fn
from src.model import DualHeadLM
from src.losses import total_loss, struct_loss, LossWeights, compute_pos_weight_by_slot_from_loader
from src.field_dict import FIELD_DICT
from src.metrics import (
    rouge_l_char_corpus, chrf_corpus, bertscore_f1_corpus,
    text_score, struct_f1s, struct_score, consistency_f1, endo_score,
    eval_actions_fp_metrics,
    _safe_sigmoid_np, _decode_struct_binary_from_logits
)
from utils.schema_utils import make_eos_family_mask
from utils.alignment_utils import make_alignment
from utils.slot_extractors import extract_slots_with_pattern_map
from utils.corruption_detect import PROBE_EXAMPLES, looks_corrupted
from utils.stopper import StopAfterAdviceLine
from utils.headB_name2idx import spec_dim_names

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

    # mode
    ap.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "test"],
        help="train: train+eval on train/eval splits; test: test-only eval on <csv_path>.test.csv and export preds.",
    )
    ap.add_argument(
        "--baseline",
        action="store_true",
        help=(
            "Use text-only baseline:\n"
            "  - Train Head-A (text) only (no struct head, no EOS head loss).\n"
            "If not set, runs full dual-head training (Head-A + Head-B + EOS)."
        ),
    )

    # data / model
    ap.add_argument("--csv_path", type=str, required=True)
    ap.add_argument("--base_model", type=str, required=True, help="e.g., Qwen/Qwen3-0.6B")
    ap.add_argument("--exam_type", type=str, default="Colonoscopy", choices=["Colonoscopy", "EGD", "both"])
    ap.add_argument("--unified_spec", action="store_true", help="Use exam_type_scoped=False to train both exam types together")
    ap.add_argument("--max_input", type=int, default=512)
    ap.add_argument("--max_target", type=int, default=256)
    ap.add_argument("--use_instruct", action="store_true",
                help="Wrap Head-A with instruction")
    
    # LoRA
    ap.add_argument("--lora", action="store_true", help="Enable LoRA PEFT on the backbone")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.05)

    # Hyper-params
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_eval_batches", type=int, default=0,
                    help="Number of batches to use for mini in-process eval")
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
    ap.add_argument("--w_struct", type=float, default=0.5)
    ap.add_argument("--w_eos", type=float, default=0.3)

    # metrices
    metric_group = ap.add_argument_group("EndoScore / metric weights")
    metric_group.add_argument("--metric_wA", type=float, default=0.6,)
    metric_group.add_argument("--metric_wB", type=float, default=0.3,)
    metric_group.add_argument("--metric_wAB", type=float, default=0.1,)

    ap.add_argument(
        "--score_thresh",
        type=float,
        default=0.5,
        help=" "
    )

    # misc
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--save", action="store_true", help="Whether to save model checkpoints (default: False)")
    ap.add_argument("--save_dir", type=str, default="ckpts/run1")
    ap.add_argument("--save_best", action="store_true")
    ap.add_argument("--resume", type=str, default="", help="path to *.pt to resume model weights")
    ap.add_argument("--overfit_small", type=int, default=0, help="if >0, train on just N samples to sanity-check")
    ap.add_argument(
        "--test_output",
        type=str,
        default="test_predictions.csv",
        help="Path to save test predictions CSV when test mode is set.",
    )

    # wandb
    ap.add_argument("--wandb_project", type=str, default="endo-report-gen")
    ap.add_argument("--wandb_entity", type=str, default=None)
    ap.add_argument("--wandb_group", type=str, default=None)
    ap.add_argument("--wandb_tags", type=str, default="", help="comma-separated tags")
    ap.add_argument("--wandb_mode", type=str, default=None, choices=["online", "offline", "disabled"])
    ap.add_argument("--wandb_id", type=str, default=None, help="resume id (optional). Use with --wandb_mode=online.")
    ap.add_argument("--watch_model", action="store_true", help="wandb.watch(model) (can be heavy)")
    
    # debug
    ap.add_argument("--debug", action="store_true",
                    help="Enable verbose debug logging")
    ap.add_argument(
    "--lm_head_only",
    action="store_true",
    help="Freeze everything except backbone LM head (and optionally final norm). Debug mode to test learnability.")
    
    # DDP / deepspeed
    ap.add_argument(
       "--distributed",
       action="store_true",
       help="Use DistributedDataParallel (torchrun) for multi-GPU training.")
    
    ap.add_argument(
        "--deepspeed",
        type=str,
        default="",
        help=(
            "Path to a DeepSpeed JSON config. "
            "If set (non-empty), use DeepSpeed engine instead of plain DDP."
        ),
    )

    ap.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="Local rank passed by DeepSpeed/torchrun (ignored in manual device setup).",
    )

    # Qwen chat mode
    ap.add_argument("--chat_mode", action="store_true",
                        help="Use model/tokenizer chat template for Head-A prompt building when available.")
    ap.add_argument("--disable_thinking", action="store_true",
                        help="If tokenizer supports it (Qwen), pass enable_thinking=False in apply_chat_template.")
    ap.add_argument("--chat_system", type=str,
                        default="请根据镜下所见生成镜下诊断和建议。\n"
                                "必须严格输出两行：第一行以“诊断：”开头；第二行以“建议：”开头。不要输出其他内容、不要项目符号。",
                        help="System message used in chat_mode for Head-A.")
    ap.add_argument("--enforce_format", action="store_true",
                    help="Post-process Head-A output to exactly 2 lines: 诊断/建议")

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

def build_prompt_ids(tok, obs_text: str, args):
    obs_text = (obs_text or "").strip().replace("\r\n", "\n").replace("\r", "\n")

    if args.chat_mode and hasattr(tok, "apply_chat_template"):
        messages = []
        sys_txt = (args.chat_system or "").strip()
        if sys_txt:
            messages.append({"role": "system", "content": sys_txt})
        messages.append({"role": "user", "content": obs_text})

        # robust call (handles enable_thinking existence + return type)
        chat_out = _apply_chat(
            tok,
            messages,
            add_generation_prompt=True,
            disable_thinking=getattr(args, "disable_thinking", False),
            tokenize=True,
        )
        prompt_ids = _to_ids(chat_out)
        prompt_ids = torch.tensor(prompt_ids, dtype=torch.long).unsqueeze(0)
        assert prompt_ids.numel() > 0, "Empty prompt_ids from chat template"

        input_len = int(prompt_ids.size(1))
        return prompt_ids, input_len

    # non-chat fallback
    prompt_text, _ = EndoDataset._format_headA_prompt(obs_text, "占位诊断", "占位建议")
    prompt_ids = tok(prompt_text, return_tensors="pt", add_special_tokens=False).input_ids
    if prompt_ids.dim() == 1:
        prompt_ids = prompt_ids.unsqueeze(0)
    input_len = int(prompt_ids.size(1))
    return prompt_ids, input_len

def get_vocab_rows_from_adapter(adapter_dir: str) -> int | None:
    path = os.path.join(adapter_dir, "adapter_model.safetensors")
    if not os.path.exists(path):
        return None
    sd = load_file(path)

    cand_keys = [
        "base_model.model.model.embed_tokens.weight",
        "base_model.model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "embed_tokens.weight",
    ]
    for k in cand_keys:
        if k in sd:
            return sd[k].shape[0]
    return None

def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()

CORE_FAMILIES = ("segment:", "lesion_type:", "actions:")

def core_only(names: list[str]) -> list[str]:
    return [n for n in (names or []) if isinstance(n, str) and n.startswith(CORE_FAMILIES)]

def topk_core_only(topk_list, k=5):
    # topk_list is [(name, prob), ...]
    out = []
    for name, prob in (topk_list or []):
        if isinstance(name, str) and name.startswith(CORE_FAMILIES):
            out.append((name, prob))
        if len(out) >= k:
            break
    return out

def pretty_json(x, max_len=1200):
    try:
        s = json.dumps(x, ensure_ascii=False, sort_keys=True)
    except Exception:
        s = repr(x)
    if len(s) > max_len:
        s = s[:max_len] + "...(trunc)"
    return s

def exam_for_names(spec, ex_exam):
    return "ALL" if _needs_unified_names(spec, ex_exam) else ex_exam

def unified_spec_mask_logits(
    struct_logits: torch.Tensor,   # [B, D]
    exam_list,                     # list[str] length B (or tensor)
    *,
    headb_names_all: list[str],
    FIELD_DICT,
    neg_inf: float = -1e9,
):
    # --- normalize exam_list to python list[str] ---
    if torch.is_tensor(exam_list):
        exam_list = exam_list.detach().cpu().tolist()
    elif isinstance(exam_list, str):
        exam_list = [exam_list]
    elif not isinstance(exam_list, (list, tuple)):
        exam_list = list(exam_list)

    # --- precompute segment indices/labels ---
    seg_idx, seg_lab = [], []
    for j, name in enumerate(headb_names_all):
        if name.startswith("segment:"):
            seg_idx.append(j)
            seg_lab.append(name.split(":", 1)[1])

    if not seg_idx:
        return struct_logits

    seg_egd = set(FIELD_DICT["segments"]["EGD"])
    seg_col = set(FIELD_DICT["segments"]["Colonoscopy"])

    out = struct_logits.clone()
    device = out.device
    seg_idx_t = torch.tensor(seg_idx, device=device, dtype=torch.long)

    for i, ex in enumerate(exam_list):
        ex0 = str(ex).strip().lower()
        if "colon" in ex0:
            allow = seg_col
        elif ("egd" in ex0) or ("gast" in ex0) or ("upper" in ex0):
            allow = seg_egd
        else:
            continue  # unknown -> don't mask

        disallow = torch.tensor([lab not in allow for lab in seg_lab], device=device, dtype=torch.bool)
        if disallow.any():
            bad_idx = seg_idx_t[disallow]
            out[i, bad_idx] = neg_inf

    return out

def main():
    args = parse_args()

    # ---- argument sanity ----
    if args.chat_mode and args.use_instruct:
        raise ValueError(
            "Invalid config: --chat_mode and --prompt cannot be enabled at the same time. "
            "Use chat_mode for Qwen chat-template training, or prompt for legacy instruction mode."
        )

    use_deepspeed = bool(args.deepspeed)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    # Only use DDP when explicitly requested AND not using DeepSpeed
    use_ddp = (
        args.mode == "train"
        and args.distributed
        and world_size > 1
        and (not use_deepspeed)
    )

    is_main_process = (rank == 0)

    log_level = logging.INFO
    
    logging.basicConfig(
        level=log_level,
        format=f"[rank {rank}] %(asctime)s [%(levelname)s] %(message)s",
    )
    log = logging.getLogger(__name__)

    def _handle_eval_exception(e, msg):
        log.warning(f"{msg}", exc_info=args.debug)

    if is_main_process:
        hf_logging.set_verbosity_info()
    else:
        hf_logging.set_verbosity_error()

    if not is_main_process:
        logging.getLogger().setLevel(logging.ERROR)

    log.info(
        f"[dist] use_ddp={use_ddp} use_deepspeed={use_deepspeed} "
        f"world_size={world_size} rank={rank} local_rank={local_rank}"
    )

    if use_ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(
            backend=backend,
            rank=rank,
            world_size=world_size,
        )
        log.info(f"[ddp] init_process_group: backend={backend}, rank={rank}, world_size={world_size}")


    # # ---- Sanity: test mode must load a checkpoint / adapter ----
    # if args.mode == "test" and not args.resume:
    #     raise ValueError(
    #         "In test mode you must pass --resume pointing to a trained checkpoint "
    #         "(for full model .pt) or a LoRA adapter directory (with --lora)."
    #     )

    set_seed(args.seed + rank if use_ddp else args.seed)
    if args.save:
        os.makedirs(args.save_dir, exist_ok=True)

    # -------- Tokenizer --------
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=True)
    tok.padding_side = "left"

    # -------- Data path resolution: train + eval splits --------
    # Expect that args.csv_path points to the *base* file, e.g. `endo.csv`,
    # and that the following exist next to it:
    #   <base>.train.csv, <base>.eval.csv,  <base>.test.csv
    base_csv = os.path.abspath(args.csv_path)
    root, ext = os.path.splitext(base_csv)

    train_csv = f"{root}.train.csv"
    eval_csv  = f"{root}.eval.csv"
    test_csv  = f"{root}.test.csv"

    if args.mode == "train":
        # --- Normal train+eval mode ---
        if not os.path.exists(train_csv):
            raise FileNotFoundError(
                f"Train split not found: {train_csv}\n"
                f"Expected because base csv_path was: {base_csv}"
            )
        if not os.path.exists(eval_csv):
            raise FileNotFoundError(
                f"Eval split not found: {eval_csv}\n"
                f"Expected because base csv_path was: {base_csv}"
            )

        log.info(f"[data] train_csv={train_csv}")
        log.info(f"[data] eval_csv={eval_csv}")

        train_rows = load_rows(train_csv)
        eval_rows  = load_rows(eval_csv)

        train_rows = filter_rows(train_rows, args.exam_type)
        eval_rows  = filter_rows(eval_rows,  args.exam_type)

        if args.overfit_small > 0:
            train_rows = train_rows[:args.overfit_small]
            # usually we *don't* truncate eval, keep full eval set
            log.info(f"[overfit_small] using first {len(train_rows)} train rows")
    else:
        # --- Test-only mode: only require test split ---
        if not os.path.exists(test_csv):
            raise FileNotFoundError(
                f"Test split not found: {test_csv}\n"
                f"Expected because base csv_path was: {base_csv}"
            )
        log.info(f"[data] test_csv={test_csv}")

        test_rows = load_rows(test_csv)
        test_rows = filter_rows(test_rows, args.exam_type)

        if args.overfit_small > 0:
            test_rows = test_rows[:args.overfit_small]
            log.info(f"[overfit_small] using first {len(test_rows)} test rows")       

    # schema/spec
    if args.unified_spec:
        specs = build_struct_spec(exam_type_scoped=False)
        spec = specs["ALL"]
    else:
        specs = build_struct_spec(exam_type_scoped=True)
        if args.exam_type == "both":
            raise ValueError("Training both exam types requires --unified_spec (or implement exam-type bucketing).")
        spec = specs[args.exam_type]
    
    # ---- IMPORTANT: clear any stale per-spec caches ----
    for attr in ("_name_to_idx", "_name_to_idx_by_exam", "_slot_by_name"):
        if hasattr(spec, attr):
            delattr(spec, attr)

    # ---- spec sanity ----
    if args.debug:
        log.info(f"[spec] kind={'ALL' if args.unified_spec else args.exam_type}  "
            f"total_dim={spec.total_dim}  segment_span={spec.span('segment').start}:{spec.span('segment').stop}")
        
    # -------- Datasets & Dataloaders --------
    # -------- Train + Eval Datasets & Loaders --------
    if args.mode == 'train':
        train_sampler = None
        ds_train = EndoDataset(
            train_rows, tok, specs,
            max_input=args.max_input,
            max_target=args.max_target,
            use_instruct=args.use_instruct,
            chat_mode=args.chat_mode,
            disable_thinking=args.disable_thinking,
            chat_system=args.chat_system,
        )
        ds_eval = EndoDataset(
            eval_rows, tok, specs,
            max_input=args.max_input,
            max_target=args.max_target,
            use_instruct=args.use_instruct,
            chat_mode=args.chat_mode,
            disable_thinking=args.disable_thinking,
            chat_system=args.chat_system,
        )

        if use_ddp:
            train_sampler = DistributedSampler(
                ds_train,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
            )
        else:
            train_sampler = None

        dl_train = DataLoader(
            ds_train,
            batch_size=args.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=0,
            collate_fn=collate_fn,
        )
        dl_eval = DataLoader(
            ds_eval,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn,
        )
        ds_for_checks = ds_train

        # ---- compute frozen pos_weight once from train set ----
        pos_weight_by_slot = None
        if args.mode == "train" and getattr(args, "use_pos_weight", True):

            pos_weight_by_slot = compute_pos_weight_by_slot_from_loader(
                dl_train,
                spec=spec,
                slots=("actions", "lesion_type"),
                clamp=(1.0, 20.0),
                device="cpu",
                max_batches=None,  # full scan
            )

            if rank == 0:
                for k, w in pos_weight_by_slot.items():
                    log.info(
                        f"[train/pos_weight_frozen] slot={k} "
                        f"min={w.min().item():.3f} max={w.max().item():.3f} "
                        f"mean={w.mean().item():.3f} C={w.numel()}"
                    )
        
        # ---- sanity: inspect raw EndoDataset input text ----
        if args.debug and is_main_process:
            ex0 = ds_for_checks[0]
  
            ids_ds  = ex0["input_ids"]
            mask_ds = ex0["attention_mask"]
            L_ds    = int(ex0["input_len"])  # prompt length (incl. assistant marker in chat mode)

            # strip pads
            padless_ids_ds = [t for t, m in zip(ids_ds.tolist(), mask_ds.tolist()) if m == 1]

            # split prompt | target
            prompt_ids_ds = padless_ids_ds[:L_ds]
            target_ids_ds = padless_ids_ds[L_ds:]

            prompt_txt = tok.decode(prompt_ids_ds, skip_special_tokens=False)
            target_txt = tok.decode(target_ids_ds, skip_special_tokens=False)

            log.info(f"[sanity/ds_prompt_row0]\n{prompt_txt}")
            log.info(f"[sanity/ds_target_row0]\n{target_txt}")

            # Optional chat-mode assertion (safe, debug-only)
            if args.chat_mode:
                ok = any(s in prompt_txt.lower() for s in ["assistant", "<|assistant|>"])
                if not ok:
                    log.warning("[sanity] chat prompt may not contain literal assistant marker; continuing.")

            # NEW: raw headB_labels for ds row0 (same0 in DS space)
            raw_hb0 = ex0.get("headB_labels", None)
            raw_exam0 = ex0.get("exam_type", ex0.get("exam_types", None))
            log.info(f"[sanity/ds_exam0] {raw_exam0}")
            log.info(f"[sanity/ds_headb_labels_same0] {pretty_json(raw_hb0) }")

            # NEW: decode packed gold names from ds row0 labels_struct using SAME decoder as eval
            try:
                y0 = ex0.get("labels_struct", None)
                if y0 is not None:
                    headb_names_ds = spec_dim_names(spec, None if args.unified_spec else args.exam_type)
                    gold_ds0 = _decode_gold_names_from_packed(y0, spec, headb_names_ds)
                    log.info(f"[sanity/ds_gold_B_names0(all)] {core_only(gold_ds0) if True else gold_ds0}")
                    log.info(f"[sanity/ds_gold_B_names0(core)] {core_only(gold_ds0)}")
            except Exception as e:
                log.info(f"[sanity/ds_gold_B_names0] skipped: {type(e).__name__}: {e}")

        # # small subset of train rows for eval-on-train
        # if args.debug:
        #     dl_train_eval = None          
        #     train_eval_rows = train_rows[:min(256, len(train_rows))]
        #     ds_train_eval = EndoDataset(
        #         train_eval_rows, tok, specs,
        #         max_input=args.max_input,
        #         max_target=args.max_target,
        #         use_instruct=args.prompt,
        #     )
        #     dl_train_eval = DataLoader(
        #         ds_train_eval,
        #         batch_size=args.batch_size,
        #         shuffle=False,
        #         num_workers=0,
        #         collate_fn=collate_fn,
        #     )
        # else:
        #     dl_train_eval = None
        
        if args.debug and is_main_process:
            probe_examples = []
            for j in range(2):
                r = eval_rows[j]

                obs = str(r["镜下所见"]).strip()
                obs = obs.replace("\r\n", "\n").replace("\r", "\n")

                # Store RAW obs only — no prompt rendering here
                probe_examples.append({
                    "id": f"eval_{j}",
                    "obs": obs,
                })
        else:
            probe_examples = PROBE_EXAMPLES

    else:
        # -------- Test Dataset & Loader --------
        ds_test = EndoDataset(
            test_rows, tok, specs,
            max_input=args.max_input,
            max_target=args.max_target,
            use_instruct=args.use_instruct,
            chat_mode=args.chat_mode,
            disable_thinking=args.disable_thinking,
            chat_system=args.chat_system,
        )
        dl_test = DataLoader(
            ds_test,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn,
        )
        ds_for_checks = ds_test

    # ---- Tokenizer & data roundtrip sanity checks ----
    assert len(ds_for_checks) > 0, "Empty train dataset after filtering?"

    # 1) CSV gold field should roundtrip exactly (no tags here)
    sample_ref = str(ds_for_checks.rows[0]["诊断/建议"])
    ids = tok.encode(sample_ref, add_special_tokens=False)
    decoded = tok.decode(ids, skip_special_tokens=False)
    assert norm_text(decoded) == norm_text(sample_ref), (
        "Tokenizer roundtrip failed after normalization!\n"
        f"REF(norm): {norm_text(sample_ref)}\n"
        f"DEC(norm): {norm_text(decoded)}"
    )

    # 2) Dataset target should decode to colon-style (tags removed by skip_special_tokens=True)
    ex = ds_for_checks[0]  # uses EndoDataset.__getitem__
    labels_ids = ex["labels_text"].clone()
    labels_ids[labels_ids == PAD_IGNORE] = tok.pad_token_id  # unmask LM pads for decoding
    # keep only non-pad tokens (left-padded batch)
    labels_row = labels_ids.tolist()
    labels_row = [tid for tid in labels_row if tid != tok.pad_token_id]

    tgt_decoded_no_tags = tok.decode(labels_row, skip_special_tokens=True).strip()
    if args.chat_mode:
        assert tgt_decoded_no_tags.startswith("诊断："), (
            f"[chat_mode] target should start with 诊断：\n{tgt_decoded_no_tags[:80]!r}"
        )

    # ----- Loss weights & metric weights (common to train/test) -----
    if args.baseline:
        # Text-only baseline: train Head-A only, EndoScore from TextScore only.
        W = LossWeights(1.0, 0.0, 0.0)
    else:
        # Dual-head mode: use user-specified loss weights and EndoScore blend.
        W = LossWeights(args.w_text, args.w_struct, args.w_eos)
    
    metric_weights = {
        "A": args.metric_wA,
        "B": args.metric_wB,
        "AB": args.metric_wAB,
    }
    
    # ---- Loss weight sanity guard ----
    total_w = W.w_text + W.w_struct + W.w_eos
    if total_w <= 0:
        raise ValueError(
            "Invalid loss weights: w_text + w_struct + w_eos = 0.\n"
            "At least one of them must be > 0 "
            "(e.g., text-only baseline: --baseline OR --w_text=1 --w_struct=0 --w_eos=0)."
        )

    # ----- Config summary prints -----
    log.info("========== Training / Eval Config ==========")

    mode_desc = "YES (text-only Head-A)" if args.baseline else "NO (dual-head A+B+EOS)"
    log.info(f"use_deepspeed={use_deepspeed} use_ddp={use_ddp}")
    log.info(f"[config] mode={args.mode}  baseline={mode_desc}")
    log.info(f"[config] base_model={args.base_model}")
    log.info(f"[config] csv_path={args.csv_path}")
    log.info(f"[config] exam_type={args.exam_type}  unified_spec={args.unified_spec}")
    if args.chat_mode:
        log.info("[mode] Head-A: CHAT MODE (apply_chat_template, thinking=%s)", not args.disable_thinking)
    elif args.use_instruct:
        log.info("[mode] Head-A: INSTRUCTION MODE")
    else:
        log.info("[mode] Head-A: PLAIN LM MODE")

    log.info(
        f"[config] LoRA={args.lora} "
        f"(r={args.r}, alpha={args.lora_alpha}, dropout={args.lora_dropout})"
    )
    log.info(f"[config] resume={args.resume or 'None'}")

    if args.mode == "train":
        n_train = len(ds_train)
        n_eval  = len(ds_eval)
        log.info(
            f"[config] epochs={args.epochs}  batch_size={args.batch_size}  "
            f"accum_steps={args.accum_steps}"
        )
        log.info(
            f"[config] lr={args.lr:.2e}  weight_decay={args.weight_decay:g}  "
            f"scheduler={args.scheduler}  warmup_steps={args.warmup_steps}"
        )
        log.info(
            f"[config] num_train_samples={n_train}  num_eval_samples={n_eval}"
        )
    else:
        n_test = len(ds_test)
        log.info(f"[config] num_test_samples={n_test}")

    # precision flags (fp16 vs bf16)
    log.info(f"[config] precision flags: fp16={args.fp16}  bf16={args.bf16}")

    # Loss weights (training)
    log.info(
        f"[config] loss_weights (training): "
        f"w_text={W.w_text:.3f}  w_struct={W.w_struct:.3f}  w_eos={W.w_eos:.3f}"
    )

    # Metric weights for EndoScore
    log.info(
        f"[config] metric_weights (EndoScore): "
        f"A={metric_weights['A']:.3f}  B={metric_weights['B']:.3f}  AB={metric_weights['AB']:.3f}"
    )
    
    log.info(f"[config] score_thresh={args.score_thresh:.3f} (StructScore + ConsistScore)")
    log.info(f"[config] Checkpoint saving: {args.save} (save_dir={args.save_dir})")
    log.info("============================================")

    # -------- Model --------
    model = DualHeadLM(model_name=args.base_model, struct_spec=spec)

    # 1) Ensure PAD/EOS exist and are distinct (may add <|pad|>)
    if tok.pad_token_id is None:
        tok.add_special_tokens({"pad_token": "<|pad|>"})

    if tok.pad_token_id == tok.eos_token_id:
        if tok.pad_token != "<|pad|>":
            tok.add_special_tokens({"pad_token": "<|pad|>"})
        tok.pad_token = "<|pad|>"
        assert tok.pad_token_id != tok.eos_token_id, "PAD and EOS must be different!"
    
    # ---- Canonical EOS handling (Qwen may return a list) ----
    eos_id = getattr(tok, "eos_token_id", None)
    eos_id_main = (
        int(eos_id[0])
        if isinstance(eos_id, (list, tuple))
        else (int(eos_id) if eos_id is not None else None)
    )
    assert eos_id_main is not None, "Tokenizer must have an EOS token."    
    tok.eos_token_id = eos_id_main

    # 2) Make tokenizer/backbone shapes align BEFORE LoRA wrapping
    # (Must run AFTER pad/eos special-token handling above)

    if args.resume and args.lora:
        v_ckpt = get_vocab_rows_from_adapter(args.resume)
        assert v_ckpt is not None, f"could not read vocab rows from adapter at {args.resume}"

        v_tok = len(tok)
        assert v_ckpt >= v_tok, (
            f"Adapter embed_rows={v_ckpt} < len(tokenizer)={v_tok}. "
            "This usually means you are loading an adapter trained with a different tokenizer/vocab."
        )

        v_now = model.backbone.get_input_embeddings().weight.shape[0]
        log.info(f"[resume] adapter embed_rows={v_ckpt}  backbone embed_rows(before)={v_now}")

        if v_now != v_ckpt:
            log.info(f"[resume] resizing backbone token embeddings to {v_ckpt} to match adapter")
            model.backbone.resize_token_embeddings(v_ckpt)

    else:
        v_tok = len(tok)
        v_now = model.backbone.get_input_embeddings().weight.shape[0]
        log.info(
            f"[vocab] len(tok)={v_tok} emb_rows(before)={v_now} "
            f"config.vocab_size={getattr(model.backbone.config, 'vocab_size', None)}"
        )
        if v_tok > v_now:
            model.backbone.resize_token_embeddings(v_tok)

    # After resizing, sync config + enforce ids are valid
    n_rows = model.backbone.get_input_embeddings().weight.shape[0]
    model.backbone.config.vocab_size = int(n_rows)

    assert tok.pad_token_id is not None and tok.pad_token_id < n_rows, f"pad_id {tok.pad_token_id} >= emb_rows {n_rows}"
    assert tok.eos_token_id is not None and tok.eos_token_id < n_rows, f"eos_id {tok.eos_token_id} >= emb_rows {n_rows}"

    model.backbone.config.pad_token_id = int(tok.pad_token_id)
    model.backbone.config.eos_token_id = int(tok.eos_token_id)

    log.info(f"[tok] pad_token: {tok.pad_token} id: {tok.pad_token_id}")
    log.info(f"[tok] eos_token: {tok.eos_token} id: {tok.eos_token_id}")
    log.info(f"[vocab] emb_rows(after)={n_rows} config.vocab_size={model.backbone.config.vocab_size}")

    # 3) ---- Load LoRA / wrap ----
    if args.lora:
        if args.resume:
            peft_cfg = PeftConfig.from_pretrained(args.resume)
            log.info(f"[lora] loading adapter from {args.resume} (r={peft_cfg.r}, alpha={peft_cfg.lora_alpha})")
            model.backbone = PeftModel.from_pretrained(
                model.backbone,
                args.resume,
            )
        else:
            lora_config = LoraConfig(
                r=args.r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model.backbone = get_peft_model(model.backbone, lora_config)
            model.backbone.print_trainable_parameters()
    elif args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"], strict=False)

    # ---- Debug: lm_head-only training (no LoRA required) ----
    if args.lm_head_only:
        import torch.nn as nn
        log.info("[lm_head_only] Freezing all params except backbone lm_head (and maybe final norm).")

        # 1) Freeze everything in the whole DualHeadLM
        for p in model.parameters():
            p.requires_grad = False

        # --- UN-TIE word embeddings so lm_head can be trained alone ---
        try:
            if hasattr(model.backbone.config, "tie_word_embeddings"):
                model.backbone.config.tie_word_embeddings = False

            in_emb = model.backbone.get_input_embeddings()
            old_head = model.backbone.get_output_embeddings()
            assert in_emb is not None and old_head is not None

            new_head = nn.Linear(
                in_emb.weight.shape[1],   # hidden
                in_emb.weight.shape[0],   # vocab
                bias=False
            ).to(in_emb.weight.device)

            # init from tied weights (good default)
            new_head.weight.data.copy_(in_emb.weight.data)

            model.backbone.set_output_embeddings(new_head)
            log.info("[lm_head_only] untied lm_head from embed_tokens (new nn.Linear created).")
        except Exception as e:
            log.warning(f"[lm_head_only] failed to untie lm_head: {e}")

        # 2) Unfreeze ONLY the new output head
        head = model.backbone.get_output_embeddings()
        assert head is not None, "backbone.get_output_embeddings() returned None"
        for p in head.parameters():
            p.requires_grad = True

        # Optional: unfreeze final norm
        core = getattr(model.backbone, "model", None)
        if core is not None and hasattr(core, "norm") and core.norm is not None:
            for p in core.norm.parameters():
                p.requires_grad = True
            log.info("[lm_head_only] also unfroze backbone.model.norm")

        # Detect weight tying
        try:
            in_emb = model.backbone.get_input_embeddings()
            tied = (
                hasattr(head, "weight") and hasattr(in_emb, "weight")
                and (head.weight.data_ptr() == in_emb.weight.data_ptr())
            )
            log.info(f"[lm_head_only] weight_tied(lm_head<->embed_tokens)={tied}")
        except Exception as e:
            log.warning(f"[lm_head_only] weight tie check failed: {e}")

        # Stats
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in model.parameters())
        log.info(f"[lm_head_only] trainable params: {n_train} / {n_all} ({100.0*n_train/n_all:.6f}%)")

        trainable = [(n, p.numel(), tuple(p.shape)) for n,p in model.named_parameters() if p.requires_grad]
        trainable.sort(key=lambda x: x[1], reverse=True)
        log.info("[lm_head_only] top trainables:")
        for n, num, shape in trainable[:20]:
            log.info(f"  {n}: {num/1e6:.1f}M {shape}")
    
    # ---- Baseline mode: freeze Head-B and EOS heads ----
    if args.baseline:
        for n, p in model.named_parameters():
            if ("struct_head" in n) or ("eos_fc" in n) or n.startswith("pool."):
                p.requires_grad = False

    # CRITICAL: override HF generation_config AFTER loading checkpoints
    # (HF will silently reload generation_config.json otherwise)
    gc = GenerationConfig.from_model_config(model.backbone.config)
    gc.do_sample = False
    gc.num_beams = 1

    # disable sampling knobs (None lets HF fall back; with do_sample=False they won't be used)
    gc.temperature = None
    gc.top_p = None
    gc.top_k = None

    gc.use_cache = True
    gc.pad_token_id = int(tok.pad_token_id)
    gc.eos_token_id = int(tok.eos_token_id)

    # apply everywhere PEFT might consult
    model.generation_config = gc
    model.backbone.generation_config = gc
    if hasattr(model.backbone, "base_model"):
        model.backbone.base_model.generation_config = gc
    
    if hasattr(model.backbone, "base_model") and hasattr(model.backbone.base_model, "model"):
        model.backbone.base_model.model.generation_config = gc

    assert model.generation_config.do_sample is False
    assert model.backbone.generation_config.do_sample is False

    # Save tokenizer AFTER all additions so it matches the model embedding size
    if args.save:
        os.makedirs(args.save_dir, exist_ok=True)
        tok.save_pretrained(os.path.join(args.save_dir, "tokenizer"))
        log.info(f"[save] tokenizer with vocab_size={len(tok)} saved to {args.save_dir}/tokenizer")

    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    model.to(device)

    # ---- Enforce unified model dtype AFTER LoRA wrapping + move-to-device ----
    # (must be BEFORE DDP wrapping, otherwise DDP will capture old param dtypes)
    if (args.fp16 and args.bf16):
        raise ValueError("Pick one precision: --fp16 or --bf16, not both.")

    if args.bf16:
        target_dtype = torch.bfloat16
    elif args.fp16:
        target_dtype = torch.float16
    else:
        target_dtype = torch.float32

    model = model.to(dtype=target_dtype)

    # (optional) quick dtype sanity print
    try:
        bb = model.backbone
        log.info(
            f"[dtype] target={target_dtype} "
            f"backbone={next(bb.parameters()).dtype} "
            f"lm_head={bb.get_output_embeddings().weight.dtype if bb.get_output_embeddings() is not None else 'NA'} "
            f"pool={model.pool.weight.dtype}"
        )
    except Exception as e:
        log.warning(f"[dtype] sanity print failed: {e}")

    # Keep a handle to the underlying module for eval / saving
    base_model = model
    train_model = model

    if use_ddp and args.mode == "train":
        # Wrap ONLY for training; eval will use base_model on rank 0
        train_model = DDP(
            model,
            device_ids=[device.index] if (device.type == "cuda" and device.index is not None) else None,
            output_device=device.index if (device.type == "cuda" and device.index is not None) else None,
            find_unused_parameters=False,
        )
        log.info(f"[ddp] Wrapped model in DDP on device {device}")

    # ---- Evaluation  -----------------
    def _enforce_diag_adv_two_lines(text: str) -> str:
        if not text:
            return "诊断：未提供\n建议：请结合临床随访"

        t = str(text).replace("\r\n", "\n").replace("\r", "\n").strip()

        # 1) Prefer your existing extractor first (it may already return 2 lines)
        pair = _extract_diag_adv(t)
        if pair:
            t = pair.strip()

        # 2) Regex extract (handle 镜下诊断/镜下建议 too)
        #    Make everything single-line for regex robustness, but AFTER extractor attempt.
        one = re.sub(r"\s+", " ", t).strip()

        # diag: from (诊断/镜下诊断) to (建议/镜下建议)
        m = re.search(r"(?:诊断：|镜下诊断：)\s*(.+?)\s*(?:建议：|镜下建议：)\s*(.+)$", one)
        if m:
            diag = m.group(1)
            adv  = m.group(2)
        else:
            # fallback: split on first "建议"
            if "建议" in one:
                left, right = one.split("建议", 1)
                diag = re.sub(r"^(?:诊断：|镜下诊断：)\s*", "", left).strip()
                adv  = re.sub(r"^[:：]\s*", "", right).strip()
            else:
                diag = re.sub(r"^(?:诊断：|镜下诊断：)\s*", "", one).strip()
                adv  = "请结合病理及临床随访"

        # cleanup
        diag = diag.strip(" ；;。.\n")
        adv  = adv.strip(" ；;。.\n")

        # remove leading bullets/numbering
        diag = re.sub(r"^\s*([-\*\u2022]|(\d+[\.\、\)]))\s*", "", diag)
        adv  = re.sub(r"^\s*([-\*\u2022]|(\d+[\.\、\)]))\s*", "", adv)

        if not diag:
            diag = "未明确"
        if not adv:
            adv = "请结合临床随访"

        return f"诊断：{diag}\n建议：{adv}"
    
    def _generate_from_prompt_ids(
        *,
        model,
        tok,
        prompt_ids: torch.Tensor,  # [B, L]
        args,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int | None = None,
        input_len: int | None = None,
    ):
        device = next(model.parameters()).device

        eos_id = getattr(tok, "eos_token_id", None)
        if isinstance(eos_id, (list, tuple)):
            eos_id_main = int(eos_id[0])
        else:
            eos_id_main = int(eos_id) if eos_id is not None else None
        pad_id = getattr(tok, "pad_token_id", None)

        input_ids = prompt_ids.to(device)
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)

        # Attention mask
        if attention_mask is None:
            if pad_id is None:
                attn = torch.ones_like(input_ids, device=device, dtype=torch.long)
            else:
                attn = (input_ids != pad_id).long()
        else:
            attn = attention_mask.to(device).long()
            if attn.dim() == 1:
                attn = attn.unsqueeze(0)

        # critical shape asserts
        assert input_ids.dim() == 2, f"input_ids must be [B,L], got {tuple(input_ids.shape)}"
        assert attn.shape == input_ids.shape, f"attn {tuple(attn.shape)} != input_ids {tuple(input_ids.shape)}"

        # input_len: must match prompt width for correct slicing
        if input_len is None:
            input_len = int(input_ids.size(1))
        else:
            input_len = int(input_len)

        if max_new_tokens is None:
            max_new_tokens = args.max_target

        # ---------------- EOS / STOP SET ----------------
        # Base mode: stop ONLY on tokenizer eos (Qwen3-Base => <|endoftext|>)
        # chat_mode: add <|im_end|> as an extra stop token (and optionally keep eos too)
        eos_for_generate: list[int] = []
        if eos_id_main is not None:
            eos_for_generate.append(int(eos_id_main))

        # Only add chat stop tokens when chat_mode is enabled
        if getattr(args, "chat_mode", False):
            unk_id = getattr(tok, "unk_token_id", None)
            try:
                im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
            except Exception:
                im_end_id = None
            if isinstance(im_end_id, int) and im_end_id >= 0 and (unk_id is None or im_end_id != int(unk_id)):
                if int(im_end_id) not in eos_for_generate:
                    eos_for_generate.append(int(im_end_id))

        # For generate(): prefer scalar eos in non-chat to avoid list-eos weirdness
        if getattr(args, "chat_mode", False):
            eos_arg = eos_for_generate if eos_for_generate else None
        else:
            eos_arg = int(eos_for_generate[0]) if eos_for_generate else None

        assert isinstance(eos_for_generate, list), f"eos_for_generate must be list, got {type(eos_for_generate)}"

        if args.debug:
            log.info(
                f"[gen] model_class={model.__class__.__name__} "
                f"training={getattr(model, 'training', None)} "
                f"max_new_tokens={max_new_tokens} "
                f"eos={eos_for_generate} pad={pad_id}"
            )
            try:
                eos_strs = [tok.decode([i], skip_special_tokens=False) for i in eos_for_generate]
            except Exception:
                eos_strs = ["<decode_error>"]
            log.info(f"[gen_eos] chat_mode={getattr(args,'chat_mode',False)} eos_ids={eos_for_generate} eos_strs={eos_strs}")

            # optional mask sanity checks (debug only)
            row_sums = attn.sum(dim=1)
            assert int(row_sums.max().item()) <= input_ids.size(1), (
                f"mask sum max {row_sums.max().item()} > L {input_ids.size(1)}"
            )
            assert int(attn.max().item()) <= 1 and int(attn.min().item()) >= 0, (
                f"mask values not in {{0,1}}: min={attn.min().item()} max={attn.max().item()}"
            )
        
        # stopping = None
        # if args.chat_mode and args.enforce_format:
        #     stopping = StoppingCriteriaList([StopAfterAdviceLine(tok, start_len=input_len)])

        gen_out = model.generate(
            input_ids=input_ids,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_arg,
            pad_token_id=pad_id,
            return_dict_in_generate=False,
        )

        if not torch.is_tensor(gen_out) and hasattr(gen_out, "sequences"):
            gen_out = gen_out.sequences

        assert torch.is_tensor(gen_out) and gen_out.dim() == 2, (
            f"unexpected gen_out type/shape: {type(gen_out)} {getattr(gen_out, 'shape', None)}"
        )
        
        # ---- STOP TOKEN EMISSION CHECK (prompt-aware) ----
        if args.debug:
            stop_ids_for_log = list(dict.fromkeys(int(x) for x in eos_for_generate))  # dedup, stable order
            stop_set_for_log = set(stop_ids_for_log)

            for b in range(gen_out.size(0)):
                seq = gen_out[b].tolist()  # full: prompt + continuation

                # stop anywhere (diagnostic)
                stop_pos_any = next(
                    (i for i, tid in enumerate(seq) if tid in stop_set_for_log),
                    None
                )
                # stop in continuation only (what we *really* care about)
                cont = seq[input_len:]
                stop_pos_cont = next(
                    (i for i, tid in enumerate(cont) if tid in stop_set_for_log),
                    None
                )
                log.info(
                    f"[gen_stop] b={b} "
                    f"any_stop={stop_pos_any is not None} pos_any={stop_pos_any} | "
                    f"cont_stop={stop_pos_cont is not None} pos_cont={stop_pos_cont} "
                    f"stop_ids={stop_ids_for_log}"
                )
                if stop_pos_cont is not None:
                    tok_str = tok.decode([cont[stop_pos_cont]], skip_special_tokens=False)
                    log.info(f"[gen_stop] b={b} cont_stop_tok={tok_str!r}")

        # Sanity check: HF must not exceed prompt + max_new_tokens
        assert gen_out.size(1) <= input_ids.size(1) + max_new_tokens, (
            f"HF violation: gen_out={gen_out.size(1)} input_len={input_ids.size(1)} max_new_tokens={max_new_tokens}"
        )

        if args.debug:
            log.info(
                f"[gen_slice] prompt_width={input_ids.size(1)} "
                f"gen_out_shape={tuple(gen_out.shape)} "
                f"max_new_tokens={max_new_tokens}"
            )

        # Slice generated-only per example + trim at eos
        start = input_len
        gen_only_list = []
        stop_set = set(int(s) for s in eos_for_generate)

        for b in range(gen_out.size(0)):
            seq = gen_out[b].tolist()
            ids = seq[start:]
            cut = None
            
            # earliest stop position across all stop tokens
            for j, tid in enumerate(ids):
                if tid in stop_set:
                    cut = j
                    break
            if cut is not None:
                ids = ids[:cut]

            gen_only_list.append(ids)

        raw_texts = tok.batch_decode(gen_only_list, skip_special_tokens=True)
        raw_texts = [(x or "").strip() for x in raw_texts]

        pred_texts = raw_texts

        # If you're in tag-mode prompts (non-chat), keep your tag trimming
        if args.use_instruct:
            pred_texts = [_trim_after_tags(x).strip() for x in pred_texts]

        # ---- Final formatting / extraction ----
        processed = []
        for x in pred_texts:
            x = (x or "").strip()

            if args.chat_mode and args.enforce_format:
                pred = x

                # If model forgot prefixes, repair minimally
                if not pred.startswith("诊断："):
                    pred = "诊断：" + pred.lstrip()

                if "建议：" not in pred:
                    pred = pred.rstrip() + "\n建议："

                processed.append(pred.strip())
            else:
                # non-enforced path: keep your old extraction heuristic
                y = _extract_diag_adv(x)
                processed.append(y if y else x)

        pred_texts = processed

        # normalize whitespace
        pred_texts = [re.sub(r"[ \t]+", " ", x).strip() for x in pred_texts]

        assert len(raw_texts) == input_ids.size(0), "raw_texts batch mismatch"
        assert len(pred_texts) == input_ids.size(0), "pred_texts batch mismatch"

        return pred_texts, raw_texts

    def _decode_labels_to_text(labels_ids, tok):
        ids = labels_ids.detach().cpu().clone()
        ids[ids == PAD_IGNORE] = tok.pad_token_id
        texts = []
        for row in ids.tolist():                          # row is List[int]
            toks = [t for t in row if t != tok.pad_token_id]
            texts.append(tok.decode(toks, skip_special_tokens=True))
        return texts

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
    
    def _stop_ids_for_debug(tok):
        stop_ids = []
        unk_id = getattr(tok, "unk_token_id", None)

        for t in ["<|im_end|>", "<|endoftext|>"]:
            try:
                tid = tok.convert_tokens_to_ids(t)
            except Exception:
                tid = None
            if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != int(unk_id)):
                stop_ids.append(int(tid))

        eos = getattr(tok, "eos_token_id", None)
        if isinstance(eos, (list, tuple)):
            eos = eos[0]
        if isinstance(eos, int) and eos >= 0:
            stop_ids.append(int(eos))

        # dedup keep order
        out = []
        for x in stop_ids:
            if x not in out:
                out.append(x)
        return out
    
    def _extract_diag_adv(raw: str) -> str:
        text = raw.replace("\n", " ")
        # strip markdown markers
        text = re.sub(r"#+", "", text)
        text = text.replace("> ", " ")

        m_diag = re.search(r"诊断[:：]\s*(.*?)(?=建议[:：]|$)", text, flags=re.S)
        m_adv  = re.search(r"建议[:：]\s*(.*)$", text, flags=re.S)

        if not m_diag and not m_adv:
            return ""  # or None

        diag = m_diag.group(1).strip() if m_diag else ""
        adv  = m_adv.group(1).strip() if m_adv else ""

        return f"诊断：{diag}\n建议：{adv}".strip()

    # --- Light post-processing: cut echo and trailing tags ---
    def _trim_after_tags(p: str) -> str:
        m = re.search(r"</ADV>\s*", p)
        if m:
            return p[:m.end()]
        m = re.search(r"</DIAG>\s*", p)
        if m:
            return p[:m.end()]
        for t in ("<INPUT>", "<INSTR>"):
            k = p.find(t)
            if k != -1:
                return p[:k]
        return p

    def _build_alias_map_endo(FD: Dict, include_families=None) -> Tuple[Dict[int, List[str]], Dict[int, str]]:
        """
        include_families: e.g., {"segment","lesion_type","actions"}.
        Produces:
        alias_map: {idx: [aliases...]}, index_to_name: {idx: "family:label"}
        """
        if include_families is None:
            include_families = {"segment","orientation","lesion_type","actions","count","size_bucket","classifications"}

        alias_map: Dict[int, List[str]] = {}
        index_to_name: Dict[int, str] = {}
        idx = 0

        # segments (EGD + Colonoscopy + segment_aliases)
        if ("segments" in include_families) or ("segment" in include_families):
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

    def _build_pattern_map_from_alias_map(alias_map: Dict[int, List[str]], word_boundaries_for_latin=True):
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

    def _family_filter_indices(dim_names, include_families):
        fam_norm_map = {"segments": "segment", "segment": "segment"}
        include_norm = set(fam_norm_map.get(x, x) for x in include_families)

        kept = []
        for i, raw in enumerate(dim_names):
            fam = raw.split(":", 1)[0]
            fam2 = fam_norm_map.get(fam, fam)
            if fam2 in include_norm:
                kept.append(i)
        return np.asarray(kept, dtype=int)

    def _struct_indices_from_spec(spec, families):
        fam2slot = {"segments": "segment", "segment": "segment"}
        out = []
        for fam in families:
            slot = fam2slot.get(fam, fam)
            try:
                sl = spec.span(slot)          # guaranteed correct packed span
                out.extend(range(sl.start, sl.stop))
            except Exception:
                pass
        return np.asarray(out, dtype=int)
    
    def _decode_gold_names_from_packed(y_packed_1d: torch.Tensor, spec, headb_names: list) -> list:
        """
        Decode gold names from packed struct vector using global headb_names (spec-ordered).
        Works even when SlotSpec doesn't store per-slot class names.
        """
        names = []
        y = y_packed_1d.detach().cpu()
        for s in spec.slots:
            st, ed = int(s.start_idx), int(s.end_idx)
            v = y[st:ed]

            if s.kind == "multilabel":
                idxs = (v > 0.5).nonzero(as_tuple=False).view(-1).tolist()
                for j in idxs:
                    names.append(headb_names[st + j])
            elif s.kind in ("categorical", "ordinal_0_3", "range_0_9"):
                # IMPORTANT:
                # If the gold slice is all-zeros (slot absent), argmax would return 0 and
                # we'd incorrectly print the first class as "gold".
                # Only decode when the slice actually contains a positive one-hot.
                if (v > 0.5).any().item():
                    j = int(torch.argmax(v).item())
                    names.append(headb_names[st + j])
            elif s.kind == "float_min0":
                pass
        return names

    def _topk_pred_names_for_families(
        logits_1d: torch.Tensor,
        spec,
        headb_names: list,
        families=("segment", "lesion_type", "actions"),
        k=8,
    ) -> dict:
        """
        For each multilabel family, show top-k (name, prob) using sigmoid(logits).
        Names are looked up from global headb_names[st + idx].
        """
        out = {}
        x = logits_1d.detach().cpu()
        for s in spec.slots:
            if s.name not in families:
                continue
            if s.kind != "multilabel":
                continue

            st, ed = int(s.start_idx), int(s.end_idx)
            p = torch.sigmoid(x[st:ed])  # [C]
            kk = min(k, p.numel())
            vals, idxs = torch.topk(p, k=kk)

            out[s.name] = [(headb_names[st + int(i)], float(v)) for i, v in zip(idxs, vals)]
        return out
   
    def _decode_pred_names_from_logits(
        logits_1d: torch.Tensor,
        spec,
        headb_names: list,
        score_thresh: float,
        exam_type: str = None,   # kept for backward-compat; unused
        FIELD_DICT=None,         # kept for backward-compat; unused
    ):
        """
        Decode predicted names from logits (single sample):
        - multilabel: sigmoid >= score_thresh
        - categorical: argmax
        Returns list[str] of names in headb_names space.
        """
        x = logits_1d.detach().cpu()
        ybin = torch.zeros((spec.total_dim,), dtype=torch.bool)

        for s in spec.slots:
            st, ed = int(s.start_idx), int(s.end_idx)
            if s.kind == "multilabel":
                p = torch.sigmoid(x[st:ed])
                ybin[st:ed] = p >= score_thresh
            elif s.kind == "categorical":
                j = int(torch.argmax(x[st:ed]).item())
                ybin[st + j] = True

        idxs = torch.where(ybin)[0].tolist()
        return [headb_names[i] for i in idxs]

    @torch.no_grad()
    def evaluate(
        model,
        data_loader,
        tok,
        FIELD_DICT,
        spec,   
        *,
        families = {"segment","lesion_type","actions"},
        device = "cuda",
        num_eval_batches = 2,
        max_new_tokens = 128,
        bert_lang = "zh",
        global_step: int | None = None,
        wandb_run = None,
        score_thresh: float = 0.5,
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

        # Normalize device into a torch.device
        if isinstance(device, torch.device):
            pass
        elif isinstance(device, str):
            device = torch.device(device)
        else:
            # last-resort: try to construct (e.g., device=0)
            device = torch.device(device)

        # 1) Build spec-ordered Head-B dim names (THIS matches labels_struct/struct_logits)
        headb_names = spec_dim_names(spec, None if args.unified_spec else args.exam_type)
        headb_names_all = spec_dim_names(spec, "ALL") if args.unified_spec else None

        # ---- debug: which training step is this eval from? (prints once per eval call) ----
        if args.debug and is_main_process:
            log.info(f"[eval] global_step={global_step}")

        if args.debug and is_main_process:
            cat_dims = sum(
                (s.end_idx - s.start_idx) for s in spec.slots if s.kind == "categorical"
            )
            ml_dims = sum(
                (s.end_idx - s.start_idx) for s in spec.slots if s.kind == "multilabel"
            )
            fl_dims = sum(
                (s.end_idx - s.start_idx) for s in spec.slots if s.kind == "float_min0"
            )
            log.info(
                f"[eval/spec] total={spec.total_dim} "
                f"cat_dims={cat_dims} ml_dims={ml_dims} float_dims={fl_dims} "
                f"n_slots={len(spec.slots)}"
            )

            bad = [(s.name, s.kind, s.start_idx, s.end_idx) for s in spec.slots if int(s.end_idx) <= int(s.start_idx)]
            if bad:
                log.info(f"[spec] BAD/EMPTY spans found: {bad[:20]}")

        # Build extractor space (for ConsistScore)
        if FIELD_DICT:
            alias_map, index_to_name = _build_alias_map_endo(FIELD_DICT, include_families=families)
            pattern_map = _build_pattern_map_from_alias_map(alias_map)

            # Align extractor dims (E space) to spec dims (B space) by canonical string match
            # E names look like "segment:回盲部" / "lesion_type:溃疡" / "actions:ESD"
            # headb_names are spec-packed names in the same "family:label" format.
            E_idx, B_idx, mask, headB_name_to_idx = make_alignment(families, index_to_name, headb_names)
        else:
            alias_map, index_to_name, pattern_map = {}, {}, {}
            E_idx, B_idx = [], []

        # Additionally, enforce the family filter directly in spec-dim space for StructScore
        B_idx_struct = _struct_indices_from_spec(spec, families)
        if args.debug:
            log.info(f"[eval] StructScore dims: {len(B_idx_struct)} / {spec.total_dim}")

        # 2) Accumulators
        preds_text, refs_text = [], []
        Y_true_struct, Y_pred_struct = [], []
        Y_from_text_inter, Y_from_headB_inter = [], []

        # Debug-only sparsity / overlap stats (aligned B_idx space)
        A_slot_counts = []   
        B_slot_counts = []   
        AB_jaccards   = []   

        # 3) Iterate a few batches
        max_batches = min(num_eval_batches, len(data_loader))

        pbar = tqdm(
            data_loader,
            total=max_batches,
            desc="Eval",
            dynamic_ncols=True,
            leave=True,
            disable=not is_main_process,
        )

        for b_idx, batch in enumerate(pbar):
            if b_idx >= max_batches:
                break
            if args.debug:
                log.info(f"[eval] batch {b_idx+1}/{max_batches} …")

            try:
                # Keep originals for Head-B forward later
                orig_input_ids      = batch["input_ids"].to(device)
                orig_attention_mask = batch["attention_mask"].to(device)
                labels_text         = batch["labels_text"].to(device)
                labels_struct       = batch["labels_struct"].to(device)

                # ---- debug prints ONLY ----
                if args.debug and b_idx == 0:
                    stop_ids = _stop_ids_for_debug(tok)

                    for i in range(min(2, labels_text.size(0))):
                        # only target tokens (exclude prompt / ignored)
                        y = labels_text[i].tolist()
                        y = [t for t in y if t != PAD_IGNORE]

                        stop_in_target = any(s in y for s in stop_ids)
                        stop_count = sum(y.count(s) for s in stop_ids)

                        log.info(
                            f"[gold_eos] row{i} target_len={len(y)} "
                            f"stop_ids={stop_ids} stop_in_target={stop_in_target} stop_count={stop_count} "
                            f"last20={y[-20:]}"
                        )
               
                    ids_np  = batch["input_ids"].cpu().numpy()
                    mask_np = batch["attention_mask"].cpu().numpy()

                    in_lens = batch["attention_mask"].sum(dim=1)
                    tgt_lens = (labels_text != PAD_IGNORE).sum(dim=1)
                    log.info(
                        f"[debug/prompt] prompt_len(batch['input_len'])={batch['input_len'].tolist()}  "
                        f"full_L={batch['input_ids'].size(1)}"
                    )
                    log.info(f"[debug/fullseq] attention_mask.sum(1): {in_lens.tolist()}")
                    log.info(f"[debug] batch['input_len']: {batch['input_len'].tolist()}")
                    log.info(f"[debug] target_len: {tgt_lens.tolist()}")
                    log.info(f"[debug] stop= trim_at_eos({tok.eos_token_id}), max_new_tokens={max_new_tokens}")

                    log.info(f"[debug/batch_keys] {list(batch.keys())}")

                # Build prompt-only ids by using labels_text == PAD_IGNORE
                ids_list   = orig_input_ids.detach().cpu().tolist()
                mask_list  = orig_attention_mask.detach().cpu().tolist()
                lab_list   = labels_text.detach().cpu().tolist()

                prompt_ids, prompt_mask = [], []
                pad_id = tok.pad_token_id

                for row_ids, row_mask, row_lab in zip(ids_list, mask_list, lab_list):
                    # strip left pads
                    real_ids  = [t for t, m in zip(row_ids, row_mask) if m == 1]
                    real_lab  = [y for y, m in zip(row_lab, row_mask) if m == 1]
                    # prompt tokens are exactly where labels are ignored
                    p_ids = [t for t, y in zip(real_ids, real_lab) if y == PAD_IGNORE]
                    prompt_ids.append(p_ids)
                    prompt_mask.append([1] * len(p_ids))

                # left-pad prompt-only batch
                maxL = max(len(x) for x in prompt_ids) if prompt_ids else 0
                
                prompt_ids  = [[pad_id] * (maxL - len(x)) + x for x in prompt_ids]
                prompt_mask = [[0]      * (maxL - len(x)) + x for x in prompt_mask]

                input_ids      = torch.tensor(prompt_ids, device=device, dtype=orig_input_ids.dtype)
                attention_mask = torch.tensor(prompt_mask, device=device, dtype=orig_attention_mask.dtype).long()

                if args.debug and b_idx == 0:
                    assert input_ids.size(1) == attention_mask.size(1), (
                        f"prompt len mismatch: input_ids L={input_ids.size(1)} "
                        f"attn L={attention_mask.size(1)}"
                    )

                decoded, decoded_raw = _generate_from_prompt_ids(
                    model=model.backbone,
                    tok=tok,
                    prompt_ids=input_ids,
                    attention_mask=attention_mask,
                    input_len=input_ids.size(1),
                    max_new_tokens=args.max_target,
                    args=args,
                )

                assert len(decoded) == input_ids.size(0), (
                    f"decoded batch mismatch: len(decoded)={len(decoded)} "
                    f"batch={input_ids.size(0)}"
                )
                
                if isinstance(decoded_raw, list):
                    assert len(decoded_raw) == input_ids.size(0), (
                        f"decoded_raw batch mismatch: len(decoded_raw)={len(decoded_raw)} "
                        f"batch={input_ids.size(0)}"
                    )

                # DEBUG_EVAL_BATCH_EVERY = 32  # only dump for every 32nd eval batch
                # if args.debug and (b_idx % DEBUG_EVAL_BATCH_EVERY == 0):
                if b_idx == 0:
                    show_n = min(2, len(decoded))

                    # prompt view
                    ids_np  = batch["input_ids"].cpu().numpy()
                    mask_np = batch["attention_mask"].cpu().numpy()
                    input_texts = []
                    for row_ids, row_mask in zip(ids_np, mask_np):
                        real_ids = [t for t, m in zip(row_ids, row_mask) if m == 1]
                        input_texts.append(tok.decode(real_ids, skip_special_tokens=False))

                    gold_texts = _decode_labels_to_text(labels_text, tok)

                    for i in range(show_n):
                        log.info(f"================= EVAL DEBUG SAMPLE {i} =================")
                        real_prompt_ids = input_ids[i][attention_mask[i].to(torch.bool)].tolist()
                        log.info(f"[PROMPT]: {tok.decode(real_prompt_ids, skip_special_tokens=False)[:400]!r}")
                        log.info(f"[GOLD]: {gold_texts[i]!r}")
                        log.info(f"[PRED]: {decoded[i]!r}")
                        log.info(f"[RAW]: {decoded_raw[i]!r}")

                # Store for metrics
                if decoded:
                    refs_raw = _decode_labels_to_text(labels_text, tok)
                    refs_text_batch = [re.sub(r"\s+", " ", r.strip()) for r in refs_raw]
                    refs_text.extend(refs_text_batch)                  
                    preds_text.extend(decoded)
                    
                    # # post-processing debug
                    # if args.debug:
                    #     log.info(f"[trimmed0]: {decoded[0][:200]}")
                    #     # Optional debug — only print once (batch 0)
                    #     if b_idx == 0:
                    #         log.info(f"[debug] refs_text0: {refs_text_batch[0][:120] if refs_raw else ''}")

                lm_logits, struct_logits, eos_logits = model(
                    input_ids=orig_input_ids,
                    attention_mask=orig_attention_mask
                )

                # ---- DEBUG: spec/logit alignment (ALL-space) ----
                if args.debug and args.unified_spec:
                    assert struct_logits.shape[1] == len(headb_names_all), (
                        f"logit dim mismatch: logits={struct_logits.shape[1]} "
                        f"names_all={len(headb_names_all)}"
                    )
                
                # ---- Unified-spec exam-type masking (LOGITS, pre-decoding) ----
                struct_logits_masked = struct_logits
                if args.unified_spec and FIELD_DICT is not None:
                    exam_list = batch.get("exam_types", batch.get("exam_type", None))
                    if exam_list is not None:
                        struct_logits_masked = unified_spec_mask_logits(
                            struct_logits,
                            exam_list,
                            headb_names_all=headb_names_all,
                            FIELD_DICT=FIELD_DICT,
                            neg_inf=-1e9,
                        )

                # ---- now freeze numpy views AFTER masking ----
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                logits_np = struct_logits_masked.detach().float().cpu().numpy()
                labels_np = labels_struct.detach().float().cpu().numpy()
           
                # ---- Batch-local sanity dump (B-side, sample0, first batch only) ----
                if args.debug and b_idx == 0:
                    try:
                        def _get0(x):
                            if x is None:
                                return None
                            if torch.is_tensor(x):
                                x = x.detach().cpu().tolist()
                            if isinstance(x, (list, tuple)):
                                return x[0]
                            return x

                        ex_exam0 = _get0(batch.get("exam_types", batch.get("exam_type", None))) if isinstance(batch, dict) else None

                        # ---- NEW: raw headB_labels (best effort) ----
                        raw0 = None
                        if isinstance(batch, dict):
                            raw_list = batch.get("headB_labels", None)  # list[dict] from collate_fn
                            if isinstance(raw_list, (list, tuple)) and len(raw_list) > 0:
                                raw0 = raw_list[0]
                        try:
                            raw0 = _ensure_dict(raw0) if raw0 is not None else None
                        except Exception:
                            pass

                        gold0 = _decode_gold_names_from_packed(labels_struct[0], spec, headb_names)
                        gold0_core = core_only(gold0)
                        
                        topk0_pre  = _topk_pred_names_for_families(struct_logits[0], spec, headb_names, k=8)
                        topk0_post= _topk_pred_names_for_families(struct_logits_masked[0], spec, headb_names, k=8)

                        predB0 = _decode_pred_names_from_logits(
                            struct_logits_masked[0],
                            spec,
                            headb_names,
                            score_thresh=score_thresh,
                            exam_type=ex_exam0,       # post-mask in eval (unified_spec)
                            FIELD_DICT=FIELD_DICT,
                        )
                        predB0_core = core_only(predB0)

                        p = torch.sigmoid(struct_logits_masked[0].float()).detach().cpu().numpy()
                        order = np.argsort(-p)  # descending
                        inv_rank = np.empty_like(order)
                        inv_rank[order] = np.arange(len(order))
                        name_to_idx = {n:i for i,n in enumerate(headb_names)}  # headb_names is ALL-space in unified

                        for key in ["lesion_type:息肉", "actions:冷切", "actions:圈套"]:
                            j = name_to_idx.get(key, None)
                            if j is not None:
                                log.info(
                                    f"[eval/same0] rank({key})={int(inv_rank[j])} "
                                    f"prob={p[j]:.6f}"
                                )
                            else:
                                log.info(f"[eval/same0] rank({key})=NA (missing dim)")

                        log.info(f"[eval/same0] rank({key})={int(inv_rank[j])} prob={p[j]:.6f}")
                        log.info(f"[eval/same0] exam0={ex_exam0} exam_for_names={exam_for_names(spec, ex_exam0)} score_thresh={score_thresh:.3f}")
                        log.info(f"[eval/same0] raw_headb_labels0={pretty_json(raw0)}")
                        log.info(f"[eval/same0] gold_B_names0(core)={gold0_core}")
                        log.info(f"[eval/same0] pred_topk0(segment, pre-mask)={topk_core_only(topk0_pre.get('segment', []), k=5)}")
                        log.info(f"[eval/same0] pred_topk0(segment, post-mask)={topk_core_only(topk0_post.get('segment', []), k=5)}")
                        log.info(f"[eval/same0] pred_topk0(lesion_type)={topk_core_only(topk0_post.get('lesion_type', []), k=5)}")
                        log.info(f"[eval/same0] pred_topk0(actions, post-mask)={topk_core_only(topk0_post.get('actions', []), k=5)}")
                        log.info(f"[eval/same0] pred_thresh_B_names0(post-mask, core)={predB0_core[:60]}")

                    except Exception as e:
                        log.info(f"[eval/same0] B-side sanity skipped: {type(e).__name__}: {e}")

                # ---- DEBUG: gold label density on aligned dims (same space as consistency) ----
                if args.debug and b_idx == 0:
                    # 1) aligned boolean labels (same space as your same0 logs)
                    if len(B_idx) > 0:
                        y_true_dbg = (labels_np[:, B_idx] > 0.5)
                    else:
                        y_true_dbg = (labels_np > 0.5)

                    # 2) dim names for the SAME aligned space
                    #    use the same exam_for_names logic you use in [train/eval/same0]
                    dim_names_all = spec_dim_names(spec, exam_for_names(spec, ex_exam0))
                    if len(B_idx) > 0:
                        dim_names_dbg = [dim_names_all[i] for i in B_idx]
                    else:
                        dim_names_dbg = dim_names_all

                    # 3) overall + per-family mean positive count
                    total_mean = y_true_dbg.sum(axis=1).mean()
                    sample0_total = int(y_true_dbg[0].sum())

                    def _fam_mean(prefix: str) -> float:
                        idx = [i for i, n in enumerate(dim_names_dbg) if n.startswith(prefix + ":")]
                        if not idx:
                            return 0.0
                        return float(y_true_dbg[:, idx].sum(axis=1).mean())

                    seg_mean = _fam_mean("segment")
                    lesion_mean = _fam_mean("lesion_type")
                    act_mean = _fam_mean("actions")

                    log.info(
                        "[debug/label_density] "
                        f"true_slots/eg={total_mean:.2f} "
                        f"segment={seg_mean:.2f} "
                        f"lesion_type={lesion_mean:.2f} "
                        f"actions={act_mean:.2f} "
                        f"sample0={sample0_total}"
                    )

                # Restrict to families for structural F1
                Y_true_struct.append(labels_np)
                Y_pred_struct.append(logits_np)

                # Build A (from Head-A text) on extractor space and project to B space
                if FIELD_DICT and len(B_idx) > 0:
                    B = orig_input_ids.size(0)
                    texts_batch = preds_text[-B:]
                    E = extract_slots_with_pattern_map(texts_batch, len(index_to_name), pattern_map)  # [B, L_E] bool

                    # A extraction on SAME sample0
                    if args.debug and b_idx == 0:
                        log.info(f"[eval/same0] gen_text0={texts_batch[0][:200]!r}")
                        log.info(f"[eval/same0] E_slots/eg={float(E.sum(axis=1).mean()):.2f} dims={E.shape[1]}")
                        try:
                            e_idx0 = np.where(E[0])[0].tolist()
                            a_names0_local = [index_to_name[i] for i in e_idx0] if index_to_name is not None else e_idx0
                            log.info(f"[eval/same0] A_names0_local={a_names0_local[:60]}")
                            log.info(f"[eval/same0] |A0|={len(a_names0_local)}")
                        except Exception as e:
                            log.info(f"[eval/same0] A-side sanity skipped: {type(e).__name__}: {e}")

                    probs = _safe_sigmoid_np(logits_np)          # [B, D] in [0,1]
                    ret = _decode_struct_binary_from_logits(
                        logits_np,
                        spec,
                        score_thresh=score_thresh,
                        float_mode="eps",
                        cat_mode="gate",
                        cat_conf_thresh=0.5,
                        return_cat_stats=True,   
                    )      
        
                    if isinstance(ret, tuple):
                        Bbin, cat_conf = ret
                    else:
                        Bbin = ret
                        cat_conf = np.array([], dtype=np.float32)

                    # # --- EOS-gate Bbin so absent slots contribute 0s ---
                    # eos_np = eos_logits.detach().float().cpu().numpy()  # [B, num_slots]
                    # eos_prob = 1.0 / (1.0 + np.exp(-np.clip(eos_np, -60, 60)))
                    # eos_present = (eos_prob >= 0.5)  # try 0.5 first

                    # for slot_idx, s in enumerate(spec.slots):
                    #     st, ed = int(s.start_idx), int(s.end_idx)
                    #     Bbin[~eos_present[:, slot_idx], st:ed] = False
                    
                    if args.debug and b_idx == 0 and exam_list is not None:
                        log.info(f"[debug/exam_used] exam0={exam_list[0]}")
            
                    if args.debug and b_idx == 0:
                        # after masking, in the SAME space used by consistency
                        if len(B_idx) > 0:
                            dbg_idx = B_idx
                        elif len(B_idx_struct) > 0:
                            dbg_idx = B_idx_struct
                        else:
                            dbg_idx = None

                        if dbg_idx is not None:
                            bb_post = Bbin[:, dbg_idx]
                            log.info(
                                f"[debug/postmask] "
                                f"B_slots/eg={bb_post.sum(axis=1).mean():.2f} "
                                f"sample0={int(bb_post[0].sum())}"
                            )

                    # ---- debug: decoded Head-B bins (slot-aware) ----
                    if args.debug and b_idx == 0:
                        if len(B_idx_struct) > 0:
                            bb = Bbin[:, B_idx_struct]
                            yy = (labels_np[:, B_idx_struct] > 0.5)
                        else:
                            bb = Bbin
                            yy = (labels_np > 0.5)

                        log.info(
                            f"frac_pos={float(bb.mean()):.3f} "
                            f"B_slots/eg={float(bb.sum(axis=1).mean()):.2f} "
                            f"dims={bb.shape[1]}"
                        )
                        log.info(
                            f"dims={yy.shape[1]}"
                        )

                    D = logits_np.shape[1]

                    if args.debug:
                        assert D == labels_struct.shape[1], f"struct dim mismatch: logits={D}, labels={labels_struct.shape[1]}"
                        assert len(B_idx) == len(E_idx), f"alignment mismatch: |B_idx|={len(B_idx)} |E_idx|={len(E_idx)}"
                        if len(B_idx) > 0:
                            assert max(B_idx) < D, f"alignment index out of range: max(B_idx)={max(B_idx)} >= D={D}"

                    # project A (E space) and B (Head-B space) into the aligned B_idx subspace
                    A_inter = np.zeros((E.shape[0], D), dtype=bool)
                    B_inter = np.zeros((E.shape[0], D), dtype=bool)
                    A_inter[:, B_idx] = E[:, E_idx]
                    B_inter[:, B_idx] = Bbin[:, B_idx]

                    Y_from_text_inter.append(A_inter[:, B_idx])
                    Y_from_headB_inter.append(B_inter[:, B_idx])

                    # ---------------- debug-only sparsity stats ----------------
                    if args.debug:
                        A_bin = A_inter[:, B_idx]   # [B, |B_idx|]
                        B_bin = B_inter[:, B_idx]

                        A_slot_counts.extend(A_bin.sum(axis=1).astype(int).tolist())
                        B_slot_counts.extend(B_bin.sum(axis=1).astype(int).tolist())

                        inter = np.logical_and(A_bin, B_bin).sum(axis=1).astype(np.float32)
                        union = np.logical_or(A_bin,  B_bin).sum(axis=1).astype(np.float32)
                        jac = inter / (union + 1e-12)
                        AB_jaccards.extend(jac.tolist())
                            
            except Exception as e:
                # Skip only this batch; keep eval going
                _handle_eval_exception(e, f"[eval] batch {b_idx+1} skipped due to error: {e}")

        # 4) Concatenate
        y_true = np.concatenate(Y_true_struct, axis=0) if Y_true_struct else np.zeros((0, 0), dtype=np.float32)
        y_pred = np.concatenate(Y_pred_struct, axis=0) if Y_pred_struct else np.zeros((0, 0), dtype=np.float32)
        if Y_from_text_inter and Y_from_headB_inter:
            yA = np.concatenate(Y_from_text_inter, axis=0)
            yB = np.concatenate(Y_from_headB_inter, axis=0)
        else:
            yA = np.zeros((0, 0), dtype=bool)
            yB = np.zeros((0, 0), dtype=bool)

        # # --- Debug: print first few decoded samples ---
        # if args.debug:
        #     for i in range(min(2, len(preds_text))):
        #         log.info(f"[pred{i}] {repr(preds_text[i])}")
        #         log.info(f"[ref {i}] {repr(refs_text[i])}")

        # 5) Compute metrics
        rougeL = rouge_l_char_corpus(preds_text, refs_text)
        chrf   = chrf_corpus(preds_text, refs_text)
        bertF  = bertscore_f1_corpus(preds_text, refs_text, lang=bert_lang, device=device if "cuda" in str(device) else None)
        A_text = text_score(bertF, rougeL, chrf, w=(0.5, 0.3, 0.2))

        if y_true.size > 0:
            s = struct_f1s(
                y_true, y_pred, spec,
                score_thresh=score_thresh,      
                float_mode="always0",
                cat_mode="gate",
                cat_conf_thresh=0.5,
                keep_families=families,
            )

            if args.debug and is_main_process:
                log.info(
                    f"[eval/struct_slotaware] score_thresh={score_thresh} "
                    f"cat_mode=gate cat_conf_thresh=0.5 "
                    f"f1_macro={s['f1_macro']:.4f} f1_micro={s['f1_micro']:.4f}"
                )
            
            # ---- debug-only: actions FP pressure metrics ----
            if args.debug and is_main_process:
                try:
                    # Log schema info once (avoids spam)
                    if not hasattr(evaluate, "_actions_dbg_logged"):
                        try:
                            log.info(f"[dbg/spec] slots={[ss.name for ss in spec.slots]}")
                            log.info(f"[dbg/spec] actions_span={spec.span('actions')}")
                        except Exception:
                            pass
                        evaluate._actions_dbg_logged = True

                    # Guard: empty arrays
                    if y_true.size == 0 or y_pred.size == 0:
                        log.info("[eval/actions_fp] skipped (empty y_true/y_pred)")
                    else:
                        y_true_t = torch.from_numpy(y_true).to(device)
                        y_pred_t = torch.from_numpy(y_pred).to(device)

                        # 1) actions-only FP metrics (thresholded)
                        actm = eval_actions_fp_metrics(
                            y_true_struct=y_true_t,
                            y_pred_logits=y_pred_t,
                            spec=spec,
                            score_thresh=score_thresh,
                        )

                        # 2) mean sigmoid prob on actions negatives/positives (continuous)
                        sl = spec.span("actions")
                        logits_a = y_pred_t[:, sl]
                        labels_a = y_true_t[:, sl]

                        sig_a = torch.sigmoid(logits_a)

                        neg = (labels_a < 0.5)
                        if neg.any():
                            mean_neg_prob = sig_a[neg].mean().item()
                            log.info(f"[eval/actions_prob] mean_sigmoid_neg={mean_neg_prob:.4f}")
                        else:
                            log.info("[eval/actions_prob] mean_sigmoid_neg=NA(no_neg)")

                        pos = (labels_a >= 0.5)
                        if pos.any():
                            mean_pos_prob = sig_a[pos].mean().item()
                            log.info(f"[eval/actions_prob] mean_sigmoid_pos={mean_pos_prob:.4f}")
                        else:
                            log.info("[eval/actions_prob] mean_sigmoid_pos=NA(no_pos)")

                        if actm:
                            log.info(
                                "[eval/actions_fp] "
                                f"num_pred={actm.get('actions/num_pred', 0.0):.3f} "
                                f"tp={int(actm.get('actions/tp', 0))} "
                                f"fp={int(actm.get('actions/fp', 0))} "
                                f"fn={int(actm.get('actions/fn', 0))} "
                                f"prec={actm.get('actions/precision', 0.0):.4f} "
                                f"rec={actm.get('actions/recall', 0.0):.4f}"
                            )
                        else:
                            log.info("[eval/actions_fp] skipped (no actions slot found)")

                        # 3) Top FP action names (counts per dim)
                        try:
                            pred_a = (sig_a >= score_thresh)
                            fp_a = pred_a & (labels_a < 0.5)  # [N, A] bool

                            st, ed = int(sl.start), int(sl.stop)
                            action_names = headb_names[st:ed]  # e.g. "actions:止血"

                            fp_counts = fp_a.sum(dim=0).detach().cpu().tolist()
                            top = sorted(range(len(fp_counts)), key=lambda i: fp_counts[i], reverse=True)[:10]
                            top_str = [(action_names[i], int(fp_counts[i])) for i in top if fp_counts[i] > 0]

                            log.info(f"[eval/actions_fp_top] {top_str}")
                        except Exception as e:
                            log.info(f"[eval/actions_fp_top] error: {type(e).__name__}: {e}")

                except Exception as e:
                    log.info(f"[eval/actions_fp] error: {type(e).__name__}: {e}")

            B_struct = struct_score(s["f1_macro"], s["f1_micro"], alpha=0.7)
        else:
            s = {"f1_macro": 0.0, "f1_micro": 0.0}
            B_struct = 0.0

        if yA.size > 0 and yB.size > 0 and yA.shape == yB.shape:
            AB_consist = consistency_f1(yA, yB)
            if args.debug:
                inter = np.logical_and(yA, yB).sum(axis=1).astype(np.float32)
                a = yA.sum(axis=1).astype(np.float32)
                b = yB.sum(axis=1).astype(np.float32)

                A2B = float((inter / (a + 1e-12)).mean())  # recall: A → B
                B2A = float((inter / (b + 1e-12)).mean())  # precision: B → A

                log.info(
                    f"[eval/consist_dbg] "
                    f"A2B={A2B:.4f} "
                    f"B2A={B2A:.4f} "
                    f"F1={AB_consist:.4f}"
                )
        else:
            AB_consist = 0.0      
        
        # Names for aligned dims (yA/yB are in B_idx subspace)
        slot_names_aligned = None
        if FIELD_DICT and len(B_idx) > 0:
            # headb_names is spec-ordered over full D; B_idx selects aligned dims
            slot_names_aligned = [headb_names[j] for j in B_idx]
        
        if args.debug and is_main_process and yA.size > 0 and yB.size > 0:
            a_pos = float(yA.sum(axis=1).mean())  # avg positives per example
            b_pos = float(yB.sum(axis=1).mean())
            inter = float(np.logical_and(yA, yB).sum(axis=1).mean())
            log.info(
                f"[eval/consist] "
                f"A_pos/eg={a_pos:.2f} "
                f"B_pos/eg={b_pos:.2f} "
                f"(A&B)_pos/eg={inter:.2f} "
                f"ConsistF1={AB_consist:.4f}"
            )

            # ---- A/B name dump for sample0 (print once; avoids spam) ----
            if slot_names_aligned is not None:
                a_idx0 = np.where(yA[0])[0].tolist()
                b_idx0 = np.where(yB[0])[0].tolist()

                a_names0 = [slot_names_aligned[i] for i in a_idx0]
                b_names0 = [slot_names_aligned[i] for i in b_idx0]
                inter_names0 = sorted(set(a_names0) & set(b_names0))

                # Optional: clip to avoid huge logs when baseline is dense
                log.info(f"[eval/a2b_dbg] A∩B={inter_names0[:30]}")
                log.info(f"[eval/a2b_dbg] |A|={len(a_names0)} |B|={len(b_names0)} |I|={len(inter_names0)}")

        # ---- debug-only summary: is baseline "winning" by being sparse/empty? ----
        if args.debug:
            if A_slot_counts and B_slot_counts:
                A_density = float(np.mean(A_slot_counts))
                B_density = float(np.mean(B_slot_counts))
                AB_jacc   = float(np.mean(AB_jaccards)) if AB_jaccards else 0.0
                log.info(
                    f"[eval/sparsity] thr={float(score_thresh):.3f} "
                    f"A_slots/eg={A_density:.2f}  B_slots/eg={B_density:.2f}  Jaccard(A,B)={AB_jacc:.3f}"
                )
            else:
                log.info("[eval/sparsity] skipped (no A/B aligned slots built)")
        
        final_endo = endo_score(A_text, B_struct, AB_consist, weights=metric_weights)
        
        # 6) Print + wandb
        log.info(f"Samples: {len(preds_text)}")
        log.info(f"Text → ROUGE-L={rougeL:.4f}  ChrF={chrf:.4f}  BERT-F1={bertF:.4f}  TextScore={A_text:.4f}")
        log.info(f"Struct → macroF1={s['f1_macro']:.4f}  microF1={s['f1_micro']:.4f}  StructScore={B_struct:.4f}")
        log.info(f"A↔B   → ConsistScore={AB_consist:.4f}")
        log.info(f"EndoScore={final_endo:.4f}")

        if wandb_run is not None:
            log_dict = {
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
            }

            if global_step is not None:
                log_dict["eval/global_step"] = global_step
                wandb.log(log_dict, step=global_step)
            else:
                wandb.log(log_dict)
            
        return {
            "TextScore": A_text, "StructScore": B_struct, "ConsistScore": AB_consist, "EndoScore": final_endo,
            "rougeL": rougeL, "chrf": chrf, "bertF1": bertF,
            "struct_f1_macro": s["f1_macro"], "struct_f1_micro": s["f1_micro"],
            "E_idx": E_idx if FIELD_DICT else [], "B_idx": B_idx if FIELD_DICT else [],
            "headb_names": headb_names, "index_to_name": index_to_name,
            "preds_text": preds_text,"refs_text": refs_text,
        }
    
    if args.mode == "train":
        # -------- Optimizer / Scheduler / Engine --------
        if use_deepspeed:
            if not args.deepspeed:
                raise ValueError("use_deepspeed=True but --deepspeed path is empty.")

            # IMPORTANT: build optimizer from THE SAME model you pass to deepspeed.initialize
            ds_params = [p for p in model.parameters() if p.requires_grad]

            optim = torch.optim.AdamW(
                ds_params,
                lr=args.lr,
                weight_decay=args.weight_decay
            )

            # Load DeepSpeed config JSON
            with open(args.deepspeed, "r") as f:
                ds_config = json.load(f)

            model_engine, optim, _, _ = deepspeed.initialize(
                model=model,
                optimizer=optim,
                model_parameters=ds_params,
                config=ds_config,
            )
            train_model = model_engine
            log.info("[deepspeed] Engine initialized.")

        else:
            optim = torch.optim.AdamW(train_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        # How many batches THIS rank will iterate per epoch
        if use_ddp and train_sampler is not None:
            # DistributedSampler length is already per-rank shard size
            per_rank_samples = len(train_sampler)
        else:
            per_rank_samples = len(ds_train)

        steps_per_epoch = max(1, math.ceil(per_rank_samples / args.batch_size))

        # total optimizer steps (after grad accumulation) for THIS rank
        total_steps = max(
            1,
            (args.epochs * steps_per_epoch) // max(1, args.accum_steps)
        )

        if is_main_process:
            log.info(
                f"[sched] per_rank_samples={per_rank_samples} steps_per_epoch={steps_per_epoch} "
                f"total_steps={total_steps} world_size={world_size} accum={args.accum_steps}"
            )

        if use_deepspeed:
            # Let DeepSpeed handle LR scheduling (or keep LR constant).
            sched = None
        else:
            sched = get_scheduler(
                name=args.scheduler,
                optimizer=optim,
                num_warmup_steps=args.warmup_steps,
                num_training_steps=total_steps,
            )

        use_autocast = (args.fp16 or args.bf16) and (not use_deepspeed)
        autocast_dtype = (
            torch.bfloat16 if args.bf16 else
            (torch.float16 if args.fp16 else None)
        )

        # When using DeepSpeed, let it handle scaling / precision; disable GradScaler.
        if use_deepspeed:
            scaler = torch.amp.GradScaler(enabled=False)
        else:
            scaler = torch.amp.GradScaler(enabled=args.fp16 and torch.cuda.is_available())

        
        eos_mask = make_eos_family_mask(spec, {"segment","lesion_type","actions"})
        log.info(f"EOS keep sum = {int(eos_mask.sum().item())} / {len(spec.slots)}")
        log.info(f"[precision-runtime] autocast={use_autocast}  dtype={autocast_dtype}")

        # -------- Save Config & Init W&B --------
        # Build config in-memory ALWAYS, write to disk ONLY if --save
        cfg_to_save = {**vars(args), "loss_weights": asdict(W)}

        if args.save:
            train_cfg_path = os.path.join(args.save_dir, "train_config.json")
            with open(train_cfg_path, "w") as f:
                json.dump(cfg_to_save, f, ensure_ascii=False, indent=2)

        wandb_run = init_wandb(args, cfg_to_save) if is_main_process else None
        if wandb_run is not None:
            wandb.config.update({"vocab_size": len(tok), 
                                "num_samples": len(ds_train),
                                "spec/mode": "ALL" if args.unified_spec else args.exam_type,
                                "spec/total_dim": spec.total_dim,
                                "spec/segment_span": (
                                        spec.span("segment").start,
                                        spec.span("segment").stop
                                    ),
                                }, allow_val_change=True)
            if args.watch_model:
                wandb.watch(model, log="gradients", log_freq=max(1, args.log_every), log_graph=False)

        log.info(f"[train] steps_per_epoch={steps_per_epoch}, total_steps={total_steps}")

        # -------- Train Loop --------
        log.info("Train start......")
        best_endo = float("-inf")   # track best EndoScore across epochs
        best_epoch = None
        global_step = 0
        did_shape_assert = False
        probe_batch_fixed = None
        headb_names = spec_dim_names(spec, "ALL" if args.unified_spec else args.exam_type)
        headb_names_all = spec_dim_names(spec, "ALL") if args.unified_spec else None
        egd_only = set(FIELD_DICT["egd_specific"].keys())
        colon_only = {
            "bbps_right",
            "bbps_transverse",
            "bbps_left",
            "bbps_total",
            "withdrawal_time_min",
        }
        struct_loss._hnm_actions_k = 6        
        struct_loss._hnm_warmup_steps = 20     
        struct_loss._hnm_lambda = 2.0
        struct_loss._lam_sparse_actions = 0.5

        # slot-level check
        if args.debug:
            has_egd_slots = any(s.name in egd_only for s in spec.slots)
            has_colon_slots = any(s.name in colon_only for s in spec.slots)

            log.info(
                f"[spec_check] keys={list(specs.keys())} "
                f"unified_flag={args.unified_spec} "
                f"exam_type={args.exam_type}"
            )

            log.info(
                f"[spec_check] has_egd_slots={has_egd_slots} "
                f"has_colon_slots={has_colon_slots}"
            )

            seg_slot = next((s for s in spec.slots if s.name == "segment"), None)
            if seg_slot is not None:
                st, ed = int(seg_slot.start_idx), int(seg_slot.end_idx)
                seg_all = headb_names[st:ed]
                head = seg_all[:12]
                tail = seg_all[-12:] if len(seg_all) > 12 else []
                log.info(
                    f"[spec_check] segment_span={st}:{ed} segment_dim={len(seg_all)} "
                    f"head={head} tail={tail}"
                )

        for ep in range(1, args.epochs + 1):
            train_model.train()
            if use_ddp and train_sampler is not None:
                train_sampler.set_epoch(ep)
            running = {"L_total": 0.0, "L_text": 0.0, "L_struct": 0.0, "L_eos": 0.0}
            log_count = 0 
            accum_count = 0
            step_start = time.time()

            # tqdm over training batches for this epoch
            pbar = tqdm(
                dl_train,
                total=len(dl_train),
                desc=f"Train ep{ep}",
                dynamic_ncols=True,
                leave=True,
                disable=not is_main_process,
            )
            
            did_sanity_check = False
            for step, batch in enumerate(pbar, start=1):
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels_text    = batch["labels_text"].to(device)
                labels_struct  = batch["labels_struct"].to(device)
                labels_eos     = batch["labels_eos"].to(device)
                
                # # ---- cache a fixed probe batch once (for consistent tf probe across steps) ----
                # if args.debug and is_main_process and probe_batch_fixed is None:
                #     keys = ["input_ids", "attention_mask", "labels_text", "input_len"]
                #     probe_batch_fixed = {k: batch[k].detach().cpu() for k in keys}
                #     log.info("[train_probe] cached fixed probe batch (cpu).")
                # # ------------------------------------------------------------------------------
                
                # # ---- training-time sanity check for Head-A text labels (run once) ----
                # if args.debug and not did_sanity_check:
                #     did_sanity_check = True

                #     ids0      = input_ids[0].detach().cpu()
                #     mask0     = attention_mask[0].detach().cpu()
                #     prompt_L0 = int(batch["input_len"][0])  # # of non-pad tokens belonging to the prompt

                #     # strip pads using attention_mask
                #     padless_ids0 = [t for t, m in zip(ids0.tolist(), mask0.tolist()) if m == 1]

                #     # split into [prompt | target] using input_len
                #     prompt_ids0 = padless_ids0[:prompt_L0]
                #     target_ids0 = padless_ids0[prompt_L0:]

                #     prompt_txt0 = tok.decode(prompt_ids0, skip_special_tokens=False)
                #     target_txt0 = tok.decode(target_ids0, skip_special_tokens=False)

                #     log.info(f"[train/sanity/prompt0]\n{prompt_txt0}")
                #     log.info(f"[train/sanity/target0]\n{target_txt0}")
                # # ----------------------------------------------------------------------

                with torch.amp.autocast(
                    device_type="cuda" if torch.cuda.is_available() else "cpu",
                    dtype=autocast_dtype,
                    enabled=use_autocast,
                ):
                    lm_logits, struct_logits, eos_logits = train_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask
                    )

                    if args.debug and args.unified_spec:
                        assert struct_logits.shape[1] == len(headb_names_all), (
                            f"logit dim mismatch: logits={struct_logits.shape[1]} "
                            f"names_all={len(headb_names_all)}"
                        )

                    will_step = (accum_count + 1) >= args.accum_steps
                    gs_probe = global_step + 1
                    # ---- Unified-spec exam-type masking (LOGITS) ----
                    struct_logits_masked = struct_logits
                    if args.unified_spec and FIELD_DICT is not None:
                        exam_list = batch.get("exam_types", batch.get("exam_type", None))
                        if exam_list is not None:
                            struct_logits_masked = unified_spec_mask_logits(
                                struct_logits,
                                exam_list,
                                headb_names_all=headb_names_all,
                                FIELD_DICT=FIELD_DICT,
                                neg_inf=-1e9,
                            )

                    # ---- rank probe (train) ----                   
                    if will_step and args.debug and is_main_process and gs_probe in {1,5,10,20,30,50,100,200}:
                        with torch.no_grad():
                            p = torch.sigmoid(struct_logits_masked[0].float()).detach().cpu().numpy()
                            order = np.argsort(-p)
                            inv_rank = np.empty_like(order)
                            inv_rank[order] = np.arange(len(order))

                            name_to_idx = {n: i for i, n in enumerate(headb_names_all)}  # ALL-space
                            for key in ["lesion_type:息肉", "actions:冷切", "actions:圈套"]:
                                j = name_to_idx.get(key)
                                if j is not None:
                                    log.info(
                                        f"[train/rank_probe] gs={gs_probe} "
                                        f"rank({key})={int(inv_rank[j])} prob={p[j]:.6f}"
                                    )

                    struct_loss._global_step = global_step if train_model.training else -1

                    loss, parts = total_loss(
                        lm_logits, labels_text,
                        struct_logits_masked, labels_struct,
                        eos_logits, labels_eos,
                        spec, W,
                        eos_keep_families={"segment","lesion_type","actions"},
                        frozen_pos_weight_by_slot=pos_weight_by_slot,
                    )

                    # ---- non-finite loss guard (every batch) ----
                    if not torch.isfinite(loss):
                        log.warning(f"[warn] ep{ep} step{step}: non-finite loss: {parts}")
                        if use_deepspeed:
                            train_model.zero_grad()
                        else:
                            optim.zero_grad(set_to_none=True)
                        continue
                    
                    # ---- TRAIN same0: unified Head-B debug (sample0, once) ----
                    if args.debug and is_main_process and not did_sanity_check:
                        did_sanity_check = True
                        try:
                            # exam_type scalar (best effort)
                            ex_exam0 = batch.get("exam_types", batch.get("exam_type", None))
                            if torch.is_tensor(ex_exam0):
                                ex_exam0 = ex_exam0.detach().cpu().tolist()
                            if isinstance(ex_exam0, (list, tuple)):
                                ex_exam0 = ex_exam0[0]

                            # raw headB_labels dict (best effort)
                            raw0 = batch.get("headB_labels", None)
                            raw0 = raw0[0] if isinstance(raw0, (list, tuple)) else raw0
                            try:
                                raw0 = _ensure_dict(raw0)
                            except Exception:
                                pass

                            # gold decode from packed labels_struct using SAME decoder as eval
                            gold0 = _decode_gold_names_from_packed(labels_struct[0], spec, headb_names)
                            gold0_core = core_only(gold0)

                            log.info(f"[train/same0] exam0={ex_exam0} exam_for_names={exam_for_names(spec, ex_exam0)} score_thresh={args.score_thresh}")
                            log.info(f"[train/same0] raw_headb_labels0={pretty_json(raw0)}")
                            log.info(f"[train/same0] gold_B_names0(core)={gold0_core}")

                        except Exception as e:
                            log.info(f"[train/same0] skipped: {type(e).__name__}: {e}")

                    # Optional visibility into LM targets
                    lm_valid = int((labels_text != PAD_IGNORE).sum().item())
                    if lm_valid == 0:
                        log.warning(f"[warn] ep{ep} step{step}: zero LM targets in batch; continuing")
                        # you can choose to continue; lm_loss will return 0.0 now

                    # ---- one-time diagnostics & shape sanity ----
                    if not did_shape_assert:
                        # 1) Check all logits for NaNs / Infs
                        for nm, t in [
                            ("lm_logits", lm_logits),
                            ("struct_logits_masked", struct_logits_masked),  # <-- use masked
                            ("eos_logits", eos_logits),
                        ]:
                            if not torch.isfinite(t).all():
                                nf = (~torch.isfinite(t)).sum().item()
                                log.warning(f"[nan] {nm} has {nf} non-finite values, shape={tuple(t.shape)}")
                                raise RuntimeError(f"Non-finite {nm}")

                        # 2) Check labels for NaNs / Infs
                        for nm, t in [
                            ("labels_struct", labels_struct),
                            ("labels_eos", labels_eos),
                            ("labels_text", labels_text.float()),
                        ]:
                            if not torch.isfinite(t).all():
                                log.warning(f"[nan] {nm} has non-finite values")
                                raise RuntimeError(f"Non-finite {nm}")

                        # 3) Shape match once
                        sdim = struct_logits_masked.shape[-1]  # <-- masked
                        edim = eos_logits.shape[-1]
                        if sdim != spec.total_dim or edim != len(spec.slots):
                            log.warning(
                                f"[shape-mismatch] struct_logits_masked={struct_logits_masked.shape}, eos_logits={eos_logits.shape}, "
                                f"spec.total_dim={spec.total_dim}, num_slots={len(spec.slots)}"
                            )
                        assert sdim == spec.total_dim and edim == len(spec.slots)
                        log.info(f"[shape-ok] struct={sdim}, eos={edim} matched spec.")

                        did_shape_assert = True

                # ---- backward & accumulation ----
                loss = loss / max(1, args.accum_steps)

                if use_deepspeed:
                    # DeepSpeed handles backward/step; no GradScaler here.
                    train_model.backward(loss)
                else:
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                accum_count += 1
                grad_norm = None  # will log on optimizer step
                did_step = False

                if accum_count >= args.accum_steps:
                    if use_deepspeed:
                        # Gradient clipping is typically configured in the DeepSpeed config.
                        # If you want, you can also call: train_model.clip_grad_norm(args.grad_clip)
                        train_model.step()
                        train_model.zero_grad()
                    else:
                        if args.grad_clip and args.grad_clip > 0:
                            if scaler.is_enabled():
                                scaler.unscale_(optim)
                            # Capture grad norm via clip helper (returns total norm)
                            grad_norm = torch.nn.utils.clip_grad_norm_(
                                train_model.parameters(), args.grad_clip
                            ).item()
                            if wandb_run is not None:
                                wandb.log({"train/grad_norm": float(grad_norm)}, step=global_step)

                        if scaler.is_enabled():
                            scaler.step(optim)
                            scaler.update()
                        else:
                            optim.step()
                        
                        # ---- debug: compare weight AFTER the first optimizer step ----
                        if args.debug and is_main_process and hasattr(model, "_w_ref_name") and not hasattr(model, "_w_changed_printed"):
                            m_for_w = train_model.module if use_deepspeed else model
                            for n, p in m_for_w.named_parameters():
                                if n == model._w_ref_name:
                                    cur = p.data.detach().float().view(-1)[:50].cpu()
                                    diff = (cur - model._w_ref).abs().mean().item()
                                    log.info(f"[train/w_change] param={n} mean_abs_diff={diff:.8f}")
                                    model._w_changed_printed = True
                                    break

                        # Non-DeepSpeed path: always zero grads here
                        optim.zero_grad(set_to_none=True)

                    if not use_deepspeed and sched is not None:
                        sched.step()

                    accum_count = 0
                    global_step += 1
                    did_step = True

                    # # --- Train-batch probe (uses actual training tensors; LEFT-PAD SAFE) ---
                    # PROBE_STEPS = {1, 5, 10, 20, 40, 80}

                    # if args.debug and is_main_process and did_step and (global_step in PROBE_STEPS):
                    #     log.info(f"[train_probe] ep={ep} step_in_epoch={step} gs={global_step} did_step={did_step}")
                    #     # pick the same module that actually has LoRA + .generate()
                    #     probe_model = train_model
                    #     if hasattr(probe_model, "module"):  # DDP wrapper
                    #         probe_model = probe_model.module
                    #     if not hasattr(probe_model, "generate") and hasattr(probe_model, "backbone"):
                    #         probe_model = probe_model.backbone

                    #     # quick check LoRA is really on the probed module
                    #     full_m = train_model.module if hasattr(train_model, "module") else train_model
                    #     n_lora_full  = sum(1 for n, _ in full_m.named_parameters() if "lora" in n.lower())
                    #     n_lora_probe = sum(1 for n, _ in probe_model.named_parameters() if "lora" in n.lower())
                    #     log.info(f"[train_probe] lora_named_params full={n_lora_full} probe={n_lora_probe}")

                    #     was_training = probe_model.training
                    #     probe_model.eval()
                    #     device = next(probe_model.parameters()).device

                    #     try:
                    #         # Use a fixed probe batch (cached from first seen batch) so probe is comparable across steps
                    #         b = probe_batch_fixed if probe_batch_fixed is not None else batch

                    #         # Decode / alignment on CPU
                    #         input_len = int(b["input_len"][0])  # unpadded prompt length (kept_inp)

                    #         ids0 = b["input_ids"][0].detach().cpu()        # [L]
                    #         msk0 = b["attention_mask"][0].detach().cpu()   # [L]
                    #         lab0 = b["labels_text"][0].detach().cpu()      # [L]

                    #         # --- Check A: ensure we NEVER supervise pad positions ---
                    #         if global_step == 1 and is_main_process:
                    #             pad_lab = lab0[msk0 == 0]
                    #             bad = pad_lab[pad_lab != -100]
                    #             assert bad.numel() == 0, f"[align] supervised tokens on PAD positions: {bad[:10].tolist()}"

                    #         # Teacher-forcing tensors on device
                    #         one_ids  = b["input_ids"][:1].to(device)
                    #         one_attn = b["attention_mask"][:1].to(device)
                    #         lab      = b["labels_text"][:1].to(device)

                    #         L = int(ids0.numel())
                    #         assert 0 < input_len <= L, f"[train_probe] bad input_len={input_len} L={L}"

                    #         # left pad count: attention_mask==0 prefix
                    #         need = int((msk0 == 0).sum().item())
                    #         assert 0 <= need <= L, f"[train_probe] bad need={need} L={L}"
                    #         assert need + input_len <= L, f"[train_probe] bad slice: need={need} input_len={input_len} L={L}"

                    #         # Slice the real prompt region (drop left pads)
                    #         prompt_ids_cpu  = ids0[need : need + input_len]
                    #         prompt_attn_cpu = msk0[need : need + input_len]

                    #         assert int(prompt_ids_cpu.numel()) == input_len, "[train_probe] prompt width mismatch"
                    #         assert int(prompt_attn_cpu.numel()) == input_len, "[train_probe] attn/prompt mismatch"

                    #         log.info(f"[train_probe] GS={global_step} need={need} input_len={input_len} prompt_shape={(1, input_len)}")
                    #         log.info(f"[train_probe] PROMPT_TAIL={tok.decode(prompt_ids_cpu.tolist()[-120:], skip_special_tokens=False)!r}")

                    #         with torch.no_grad():
                    #             out = probe_model(input_ids=one_ids, attention_mask=one_attn)

                    #             if isinstance(out, (tuple, list)):
                    #                 lm_logits = out[0]
                    #             else:
                    #                 lm_logits = out.logits  # [1, L, V]

                    #             # ---- CORRECT CAUSAL SHIFT ----
                    #             # logits at t predict token at t+1
                    #             shift_logits = lm_logits[:, :-1, :]    # [1, L-1, V]
                    #             shift_labels = lab[:, 1:]              # [1, L-1]
                    #             shift_mask   = (shift_labels != -100)

                    #             pred = shift_logits.argmax(dim=-1)     # [1, L-1]
                    #             has_lab = bool(shift_mask.any().item())

                    #             acc = (pred[shift_mask] == shift_labels[shift_mask]).float().mean().item() if has_lab else 0.0

                    #             logp = torch.log_softmax(shift_logits, dim=-1)
                    #             nll_tok = -logp.gather(-1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                    #             nll = nll_tok[shift_mask].mean().item() if has_lab else 0.0

                    #             # ---- Check C: compute CE in the same style as total_loss should do ----
                    #             # (make sure: import torch.nn.functional as F  is at file top)

                    #             if has_lab:
                    #                 ce = F.cross_entropy(
                    #                     shift_logits.reshape(-1, shift_logits.size(-1)),
                    #                     shift_labels.reshape(-1),
                    #                     ignore_index=-100,
                    #                     reduction="mean",
                    #                 ).item()
                    #                 log.info(
                    #                     f"[tf_loss_cmp] ce_F={ce:.4f} "
                    #                     f"nll_shifted={nll:.4f} "
                    #                     f"diff={ce - nll:+.4f}"
                    #                 )
                    #             else:
                    #                 log.info("[tf_loss_cmp] skip: no labeled tokens")

                    #             log.info(
                    #                 f"[tf_loss_cmp] parts_L_text={float(parts['L_text']):.4f} "
                    #                 f"parts_L_total={float(parts['L_total']):.4f}"
                    #             )

                    #             # ---- FIRST LABELED TOKEN (correct index) ----
                    #             # first_pos is in ORIGINAL lab indexing
                    #             pos0 = (lab[0] != -100).nonzero(as_tuple=False)
                    #             first_pos = int(pos0[0].item()) if pos0.numel() else None

                    #             if first_pos is not None and first_pos > 0:
                    #                 j = first_pos - 1  # shift index where logits predict label at first_pos
                    #                 gold_id = int(lab[0, first_pos].item())
                    #                 gold_tok = tok.decode([gold_id], skip_special_tokens=False)

                    #                 pred_id = int(pred[0, j].item())
                    #                 pred_tok = tok.decode([pred_id], skip_special_tokens=False)

                    #                 gold_lp = float(logp[0, j, gold_id].item())

                    #                 log.info(f"[tf_gold] first_pos={first_pos} j={j} gold_id={gold_id} gold_tok={gold_tok!r} top1={pred_tok!r} gold_lp={gold_lp:.2f}")

                    #                 first_gold = gold_tok
                    #                 first_pred = pred_tok
                    #                 first_logp = gold_lp
                    #             else:
                    #                 first_gold, first_pred, first_logp = None, None, float("nan")

                    #             log.info(
                    #                 f"[tf] acc_shifted={acc:.3f} nll_shifted={nll:.3f} labeled={int(shift_mask.sum().item())} "
                    #                 f"first_pos={first_pos} first_gold={first_gold!r} first_pred={first_pred!r} first_logp={first_logp:.3f}"
                    #             )
                                
                    #             # ---- Probe around the gold "建议" token ----
                    #             try:
                    #                 suggest_ids = tok.encode("建议", add_special_tokens=False)

                    #                 # ================= SINGLE-TOKEN CASE =================
                    #                 if len(suggest_ids) == 1:
                    #                     sid = int(suggest_ids[0])
                    #                     pos_s = (lab[0] == sid).nonzero(as_tuple=False).squeeze(-1)

                    #                     if pos_s.numel() > 0:
                    #                         p = int(pos_s[0].item())      # label index
                    #                         j = p - 1                     # shifted logit index

                    #                         if not (0 <= j < pred.size(1)):
                    #                             log.info(
                    #                                 f"[tf_suggest][single] skip: p={p} j={j} pred_len={pred.size(1)}"
                    #                             )
                    #                         else:
                    #                             pred_id = int(pred[0, j].item())
                    #                             gold_id = sid

                    #                             pred_tok = tok.decode([pred_id], skip_special_tokens=False)
                    #                             gold_tok = tok.decode([gold_id], skip_special_tokens=False)
                    #                             gold_lp  = float(logp[0, j, gold_id].item())

                    #                             log.info(
                    #                                 f"[tf_suggest][single] p={p} "
                    #                                 f"gold={gold_tok!r} pred={pred_tok!r} "
                    #                                 f"gold_lp={gold_lp:.2f}"
                    #                             )

                    #                     else:
                    #                         log.info("[tf_suggest][single] no '建议' token found in this example")

                    #                 # ================= MULTI-TOKEN CASE =================
                    #                 elif len(suggest_ids) > 1:
                    #                     lab_ids = lab[0].tolist()
                    #                     match_p = None
                    #                     for i in range(len(lab_ids) - len(suggest_ids) + 1):
                    #                         if lab_ids[i : i + len(suggest_ids)] == suggest_ids:
                    #                             match_p = i
                    #                             break

                    #                     if match_p is None:
                    #                         log.info(f"[tf_suggest][multi] '建议' sequence not found: ids={suggest_ids}")
                    #                     else:
                    #                         p = match_p
                    #                         j = p - 1

                    #                         if not (0 <= j < pred.size(1)):
                    #                             log.info(
                    #                                 f"[tf_suggest][multi] skip: p={p} j={j} pred_len={pred.size(1)}"
                    #                             )
                    #                         else:
                    #                             gold_id = int(suggest_ids[0])   # probe first subtoken
                    #                             pred_id = int(pred[0, j].item())

                    #                             pred_tok = tok.decode([pred_id], skip_special_tokens=False)
                    #                             gold_tok = tok.decode([gold_id], skip_special_tokens=False)
                    #                             gold_lp  = float(logp[0, j, gold_id].item())

                    #                             log.info(
                    #                                 f"[tf_suggest][multi] p={p} "
                    #                                 f"gold={gold_tok!r} pred={pred_tok!r} "
                    #                                 f"gold_lp(first)={gold_lp:.2f} "
                    #                                 f"ids={suggest_ids}"
                    #                             )

                    #                 else:
                    #                     log.info("[tf_suggest] empty tokenization for '建议' (unexpected)")

                    #             except Exception as e:
                    #                 log.warning(f"[tf_suggest] probe failed: {e}")
                                
                    #             # ---- Probe around the gold EOS token ----
                    #             try:
                    #                 im_end_id = tok.convert_tokens_to_ids("<|endoftext|>")
                    #                 unk = getattr(tok, "unk_token_id", None)

                    #                 if not isinstance(im_end_id, int) or im_end_id < 0 or (unk is not None and im_end_id == int(unk)):
                    #                     log.info(f"[tf_EOS] skip: bad im_end_id={im_end_id} unk={unk}")
                    #                 else:
                    #                     pos_e = (lab[0] == int(im_end_id)).nonzero(as_tuple=False).squeeze(-1)

                    #                     if pos_e.numel() > 0:
                    #                         p = int(pos_e[0].item())   # label index where gold is <|im_end|>
                    #                         j = p - 1                  # shifted logit index

                    #                         if not (0 <= j < pred.size(1)):
                    #                             log.info(f"[tf_EOS] skip: p={p} j={j} pred_len={pred.size(1)}")
                    #                         else:
                    #                             pred_id = int(pred[0, j].item())
                    #                             pred_tok = tok.decode([pred_id], skip_special_tokens=False)

                    #                             gold_lp = float(logp[0, j, int(im_end_id)].item())
                    #                             gold_tok = tok.decode([int(im_end_id)], skip_special_tokens=False)

                    #                             log.info(
                    #                                 f"[tf_EOS] p={p} gold={gold_tok!r} pred={pred_tok!r} gold_lp={gold_lp:.2f}"
                    #                             )

                    #                     else:
                    #                         log.info("[tf_EOS] no EOS token found in this example")

                    #             except Exception as e:
                    #                 log.warning(f"[tf_EOS] probe failed: {e}")

                    #             # log input context around the first supervised token
                    #             if first_pos is not None:
                    #                 src_pos = first_pos - 1  # logits position that predicts label at first_pos
                    #                 if 0 <= src_pos < one_ids.size(1):
                    #                     prev_in = tok.decode([int(one_ids[0, src_pos - 1].item())], skip_special_tokens=False) if src_pos - 1 >= 0 else None
                    #                     cur_in  = tok.decode([int(one_ids[0, src_pos].item())],     skip_special_tokens=False)
                    #                     nxt_in  = tok.decode([int(one_ids[0, src_pos + 1].item())], skip_special_tokens=False) if src_pos + 1 < one_ids.size(1) else None
                    #                     log.info(f"[tf_ctx] src_pos={src_pos} prev_in={prev_in!r} cur_in={cur_in!r} next_in={nxt_in!r} (predicts first_gold)")

                    #         # keep as a guard, not a log spam
                    #         if global_step == 1:
                    #             first_lab = int((lab0 != -100).nonzero(as_tuple=False)[0].item())
                    #             assert first_lab == need + input_len, f"[align_regress] first_lab={first_lab} exp={need+input_len}"

                    #         # # Move prompt to device for generation
                    #         # prompt_ids  = prompt_ids_cpu.unsqueeze(0).to(device)
                    #         # prompt_attn = prompt_attn_cpu.unsqueeze(0).to(device)

                    #         # # generate using the same path as eval (EOS list + stopping + trimming)
                    #         # pred_texts, raw_texts = _generate_from_prompt_ids(
                    #         #     model=probe_model,
                    #         #     tok=tok,
                    #         #     prompt_ids=prompt_ids,
                    #         #     attention_mask=prompt_attn,
                    #         #     input_len=input_len,
                    #         #     max_new_tokens=args.max_target,
                    #         #     args=args,
                    #         # )

                    #         # log.info(f"[train_probe] RAW={raw_texts[0]!r}")
                    #         # log.info(f"[train_probe] PRED={pred_texts[0]!r}")

                    #         # Optional corruption kill-switch (enable if you want)
                    #         # if looks_corrupted(pred_texts[0]):
                    #         #     log.error(f"[train_probe] DETECTED CORRUPTION at global_step={global_step}")
                    #         #     raise SystemExit("LoRA divergence detected")

                    #         # GOLD: supervised span from labels_text (ignore -100)
                    #         gold_ids = lab0[lab0 != -100].tolist()
                    #         gold = tok.decode(gold_ids, skip_special_tokens=True)
                    #         gold_sup = tok.decode(gold_ids, skip_special_tokens=False)

                    #         log.info(f"[train_probe] GOLD={gold!r}")
                    #         log.info(f"[train_probe] SUPERVISED_TEXT_HEAD={gold_sup[:300]!r}")
                    #         log.info(
                    #             f"[train_probe] SUPERVISED_TEXT_HAS_SUGGEST={('建议：' in gold_sup)} "
                    #             f"len={len(gold_ids)}"
                    #         )

                    #     finally:
                    #         if was_training:
                    #             probe_model.train()
                    # # --- end train-batch probe ---

                # running stats (accumulate per OPTIMIZER step)
                if did_step:
                    for k in running:
                        running[k] += parts[k]
                    log_count += 1

                # periodic console + wandb logs (by optimizer step)
                if did_step and (global_step % args.log_every) == 0:
                    denom = float(max(1, log_count))
                    dt = time.time() - step_start
                    step_start = time.time()

                    # rough tokens/sec proxy: per optimizer step you process batch_size * max_input tokens
                    toks = args.batch_size * args.max_input * denom
                    tps = toks / max(dt, 1e-8)

                    avg_L_total  = running["L_total"] / denom
                    avg_L_text   = running["L_text"]  / denom
                    avg_L_struct = running["L_struct"]/ denom
                    avg_L_eos    = running["L_eos"]   / denom

                    msg = (f"[ep {ep}] step {step:>5}  gs {global_step:>5}  "
                        f"L_total={avg_L_total:.4f}  "
                        f"L_text={avg_L_text:.4f}  "
                        f"L_struct={avg_L_struct:.4f}  "
                        f"L_eos={avg_L_eos:.4f}  "
                        f"toks/s~{tps:.1f}")
                    log.info(msg)

                    pbar.set_postfix({
                        "L_total": f"{avg_L_total:.3f}",
                        "L_text":  f"{avg_L_text:.3f}",
                        "L_struct":f"{avg_L_struct:.3f}",
                        "L_eos":   f"{avg_L_eos:.3f}",
                        "toks/s":  f"{tps:.0f}",
                    })

                    if wandb_run is not None:
                        if use_deepspeed:
                            try:
                                current_lr = train_model.get_lr()[0]
                            except Exception:
                                current_lr = optim.param_groups[0]["lr"]
                        else:
                            current_lr = optim.param_groups[0]["lr"]

                        log_dict = {
                            "train/L_total": avg_L_total,
                            "train/L_text": avg_L_text,
                            "train/L_struct": avg_L_struct,
                            "train/L_eos": avg_L_eos,
                            "train/tokens_per_s_approx": tps,
                            "train/epoch": ep,
                            "train/step_in_epoch": step,
                            "train/global_step": global_step,
                            "train/lr": current_lr,
                        }
                        if grad_norm is not None:
                            log_dict["train/grad_norm"] = float(grad_norm)

                        wandb.log(log_dict, step=global_step)

                    # reset window (UNCONDITIONAL)
                    for k in running:
                        running[k] = 0.0
                    log_count = 0

            log.info("Done train!")

            # ----- Eval after this epoch -----
            eval_res = None
            if is_main_process:
                log.info(f"Evaluation on eval split after epoch {ep}...")
                try:
                    data_loader_for_eval = dl_eval
                    eval_batches = args.num_eval_batches
                    if eval_batches <= 0:
                        eval_batches = len(data_loader_for_eval)

                    # use the underlying (non-DDP) module for eval
                    eval_res = evaluate(
                        model=base_model,
                        data_loader=data_loader_for_eval,
                        tok=tok,
                        FIELD_DICT=FIELD_DICT,
                        spec=spec,
                        families={"segment","lesion_type","actions"},
                        device=("cuda" if torch.cuda.is_available() else "cpu"),
                        num_eval_batches=eval_batches,
                        max_new_tokens=args.max_target,
                        bert_lang="zh",
                        global_step=global_step,
                        wandb_run=wandb_run,
                        score_thresh=args.score_thresh,
                    )
                except Exception as e:
                    if is_main_process:
                        _handle_eval_exception(e, f"[eval] epoch {ep} skipped due to error: {e}")
            
            # # ----- Eval on small train subset (debug only) -----
            # if is_main_process and args.debug and dl_train_eval is not None:
            #     train_eval_res = None
            #     log.info(f"Evaluation on *train subset* after epoch {ep}...")
            #     try:
            #         data_loader_for_train_eval = dl_train_eval
            #         # For the small subset, just use the full loader
            #         train_eval_batches = len(data_loader_for_train_eval)

            #         train_eval_res = evaluate(
            #             model=base_model,
            #             data_loader=data_loader_for_train_eval,
            #             tok=tok,
            #             FIELD_DICT=FIELD_DICT,
            #             families={"segment", "lesion_type", "actions"},
            #             device=("cuda" if torch.cuda.is_available() else "cpu"),
            #             num_eval_batches=train_eval_batches,
            #             max_new_tokens=args.max_target,
            #             bert_lang="zh",
            #             # (optional) log to the same wandb run; you could also pass None
            #             wandb_run=wandb_run,
            #         )
            #     except Exception as e:
            #         log.warning(f"[eval-train] epoch {ep} skipped due to error: {e}")

            # -------- Save epoch ckpt + best-by-EndoScore (rank 0 only) --------
            if args.save and is_main_process:
                # Per-epoch save
                if args.lora:
                    # Save ONLY the LoRA adapter (small) from the backbone
                    adapter_dir = os.path.join(args.save_dir, f"epoch{ep}_lora")
                    os.makedirs(adapter_dir, exist_ok=True)

                    base_model.backbone.save_pretrained(adapter_dir)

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
                        _handle_eval_exception(e, f"[save:lora] warning: failed to write meta.json: {e}")

                    log.info(f"[save:lora] {adapter_dir}")
                    if wandb_run is not None:
                        wandb.log({"ckpt/adapter_epoch": ep, "ckpt/adapter_path": adapter_dir}, step=global_step)

                    # ---- Best checkpoint by EndoScore ----
                    if args.save_best and eval_res is not None:
                        cur_endo = eval_res.get("EndoScore", None)
                        if cur_endo is not None and cur_endo > best_endo:
                            best_endo = cur_endo
                            best_epoch = ep
                            best_dir = os.path.join(args.save_dir, "best_lora")
                            os.makedirs(best_dir, exist_ok=True)
                            base_model.backbone.save_pretrained(best_dir)
                            try:
                                with open(os.path.join(best_dir, "meta.json"), "w") as f:
                                    json.dump(
                                        {
                                            "best_EndoScore": best_endo,
                                            "best_epoch": best_epoch,
                                            "spec_kind": ("ALL" if args.unified_spec else args.exam_type),
                                        },
                                        f,
                                        ensure_ascii=False,
                                        indent=2,
                                    )
                            except Exception as e:
                                _handle_eval_exception(e, f"[best:lora] warning: failed to write meta.json: {e}")
                            log.info(f"[best:lora] {best_dir}  EndoScore={best_endo:.4f}")
                            if wandb_run is not None:
                                wandb.log(
                                    {"ckpt/best_EndoScore": best_endo, "ckpt/best_adapter_path": best_dir},
                                    step=global_step,
                                )

                else:
                    # Full model checkpoint (non-LoRA)
                    ckpt_path = os.path.join(args.save_dir, f"epoch{ep}.pt")
                    torch.save(
                        {
                            "model": base_model.state_dict(),
                            "spec_kind": ("ALL" if args.unified_spec else args.exam_type),
                            "epoch": ep,
                            "global_step": global_step,
                        },
                        ckpt_path,
                    )
                    log.info(f"[save] {ckpt_path}")
                    if wandb_run is not None:
                        wandb.log({"ckpt/epoch": ep, "ckpt/path": ckpt_path}, step=global_step)

                    # ---- Best checkpoint by EndoScore ----
                    if args.save_best and eval_res is not None:
                        cur_endo = eval_res.get("EndoScore", None)
                        if cur_endo is not None and cur_endo > best_endo:
                            best_endo = cur_endo
                            best_epoch = ep
                            best_path = os.path.join(args.save_dir, "best.pt")
                            torch.save(
                                {
                                    "model": base_model.state_dict(),
                                    "spec_kind": ("ALL" if args.unified_spec else args.exam_type),
                                    "epoch": ep,
                                    "global_step": global_step,
                                    "best_EndoScore": best_endo,
                                },
                                best_path,
                            )
                            log.info(f"[best] {best_path}  EndoScore={best_endo:.4f}")
                            if wandb_run is not None:
                                wandb.log(
                                    {"ckpt/best_EndoScore": best_endo, "ckpt/best_path": best_path},
                                    step=global_step,
                                )
            else:
                if is_main_process:
                    log.info(f"[skip-save] Epoch {ep}: checkpoints disabled (--save False)")
                    if wandb_run is not None:
                        wandb.log({"ckpt_skipped": True, "epoch": ep}, step=global_step)

        # end for ep in ...
        log.info("Training + per-epoch eval finished.")
        if wandb_run is not None:
            wandb_run.finish()
    
    else: # args.mode == "test"
        # ---------- Test-only mode ----------
        if is_main_process:
            log.info("Test mode: skipping training and running evaluation on test split only.")

            wandb_run = None

            test_batches = args.num_eval_batches
            if test_batches <= 0:
                test_batches = len(dl_test)
            test_res = evaluate(
                model=base_model,
                data_loader=dl_test,
                tok=tok,
                FIELD_DICT=FIELD_DICT,
                spec=spec,
                families={"segment","lesion_type","actions"},
                device=("cuda" if torch.cuda.is_available() else "cpu"),
                num_eval_batches=test_batches,
                max_new_tokens=args.max_target,
                bert_lang="zh",
                wandb_run=wandb_run,
                score_thresh=args.score_thresh,
            )

            preds = test_res.get("preds_text", [])
            refs  = test_res.get("refs_text", [])

            # Export to CSV for manual inspection / comparison
            rows_out = []
            for i, (p, r) in enumerate(zip(preds, refs)):
                rows_out.append({
                    "idx": i,
                    "pred_text": p,
                    "ref_text": r,
                })
            df_out = pd.DataFrame(rows_out)
            df_out.to_csv(args.test_output, index=False, encoding="utf-8-sig")

            log.info(f"[test] wrote {len(rows_out)} rows to {args.test_output}")
    
    if use_ddp and dist.is_initialized():
        dist.destroy_process_group()  

if __name__ == "__main__":
    main()

