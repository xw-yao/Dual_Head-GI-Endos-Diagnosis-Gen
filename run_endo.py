# run_endo.py

import os, math, json, argparse, random, time, wandb
import pandas as pd
import re, unicodedata
import numpy as np
import logging
from tqdm.auto import tqdm
from typing import Optional, Dict, List, Tuple
from dataclasses import asdict

import torch
import torch.distributed as dist
import deepspeed
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_scheduler, GenerationConfig, StoppingCriteriaList
from transformers.utils import logging as hf_logging
from transformers.generation.logits_process import LogitsProcessorList, NoRepeatNGramLogitsProcessor
from peft import PeftModel, PeftConfig, LoraConfig, get_peft_model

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
from utils.logits_processor import CopyNgramPenalty
from utils.stoptag import StopOnAnySequence
from utils.corruption_detect import PROBE_EXAMPLES, tiny_generate, looks_corrupted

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
            "  - During evaluation, EndoScore = TextScore only.\n"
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
    ap.add_argument("--prompt", action="store_true",
                help="Wrap Head-A with instruction tags (<INSTR>/<INPUT>/<DIAG>/<ADV>)")
    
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
    ap.add_argument("--w_struct", type=float, default=1.0)
    ap.add_argument("--w_eos", type=float, default=0.5)

    # metrices
    metric_group = ap.add_argument_group("EndoScore / metric weights")
    metric_group.add_argument("--metric_wA", type=float, default=0.4,)
    metric_group.add_argument("--metric_wB", type=float, default=0.4,)
    metric_group.add_argument("--metric_wAB", type=float, default=0.2,)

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
    ap.add_argument("--wandb_mode", type=str, default=None, choices=[None, "online", "offline", "disabled"])
    ap.add_argument("--wandb_id", type=str, default=None, help="resume id (optional). Use with --wandb_mode=online.")
    ap.add_argument("--watch_model", action="store_true", help="wandb.watch(model) (can be heavy)")
    
    # debug
    ap.add_argument("--debug", action="store_true",
                    help="Enable verbose debug logging")
    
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

    use_deepspeed = bool(args.deepspeed)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    # Only use DDP when explicitly requested AND not using DeepSpeed
    use_ddp = args.distributed and world_size > 1 and (not use_deepspeed)
    is_main_process = (rank == 0)

    log_level = logging.INFO
    
    logging.basicConfig(
        level=log_level,
        format=f"[rank {rank}] %(asctime)s [%(levelname)s] %(message)s",
    )
    log = logging.getLogger(__name__)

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

    # Add instruction tags so they tokenize as single tokens
    INSTR_TOKS = ["<INSTR>", "</INSTR>", "<INPUT>", "</INPUT>", "<DIAG>", "</DIAG>", "<ADV>", "</ADV>"]
    tok.add_special_tokens({"additional_special_tokens": sorted(set(INSTR_TOKS + tok.additional_special_tokens))})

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

    # ---- debug print for spec sanity ----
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
            use_instruct=args.prompt,
        )
        ds_eval = EndoDataset(
            eval_rows, tok, specs,
            max_input=args.max_input,
            max_target=args.max_target,
            use_instruct=args.prompt,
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
        
        # ---- sanity: inspect raw EndoDataset input text ----
        if args.debug and is_main_process:
            ex0 = ds_for_checks[0]
            ids_ds  = ex0["input_ids"]
            mask_ds = ex0["attention_mask"]
            L_ds    = int(ex0["input_len"])  # prompt length in non-pad tokens

            # strip pads
            padless_ids_ds = [t for t, m in zip(ids_ds.tolist(), mask_ds.tolist()) if m == 1]

            # split prompt | target
            prompt_ids_ds = padless_ids_ds[:L_ds]
            target_ids_ds = padless_ids_ds[L_ds:] 

            prompt_txt = tok.decode(prompt_ids_ds, skip_special_tokens=False)
            target_txt = tok.decode(target_ids_ds, skip_special_tokens=False)

            log.info(f"[sanity/ds_prompt_row0]\n{prompt_txt}")
            log.info(f"[sanity/ds_target_row0]\n{target_txt}")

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
                # Build the same style prompt as training
                prompt_text, _ = EndoDataset._format_headA_prompt(obs, "占位诊断", "占位建议")
                probe_examples.append({"id": f"eval_{j}", "text": prompt_text})
        else:
            probe_examples = PROBE_EXAMPLES  # or []

    else:
        # -------- Test Dataset & Loader --------
        ds_test = EndoDataset(
            test_rows, tok, specs,
            max_input=args.max_input,
            max_target=args.max_target,
            use_instruct=args.prompt,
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

    # 0) Special tokens exist (so skip_special_tokens=True will drop tags, not content)
    for t in ["<DIAG>", "</DIAG>", "<ADV>", "</ADV>"]:
        assert t in tok.get_added_vocab(), f"Missing special token in tokenizer: {t}"

    # 1) CSV gold field should roundtrip exactly (no tags here)
    sample_ref = str(ds_for_checks.rows[0]["诊断/建议"]).strip()
    ids = tok.encode(sample_ref, add_special_tokens=False)
    decoded = tok.decode(ids, skip_special_tokens=False)
    assert decoded == sample_ref, f"Tokenizer roundtrip failed!\nREF: {sample_ref}\nDEC: {decoded}"

    # 2) Dataset target should decode to colon-style (tags removed by skip_special_tokens=True)
    ex = ds_for_checks[0]  # uses EndoDataset.__getitem__
    labels_ids = ex["labels_text"].clone()
    labels_ids[labels_ids == PAD_IGNORE] = tok.pad_token_id  # unmask LM pads for decoding
    # keep only non-pad tokens (left-padded batch)
    labels_row = labels_ids.tolist()
    labels_row = [tid for tid in labels_row if tid != tok.pad_token_id]

    tgt_decoded_no_tags = tok.decode(labels_row, skip_special_tokens=True).strip()
    assert "诊断：" in tgt_decoded_no_tags and "建议：" in tgt_decoded_no_tags, \
        f"Decoded target missing colon headers:\n{tgt_decoded_no_tags}"

    # 3) Stop token should be a single id (fast EOS path)
    adv_ids_once = tok.encode("</ADV>", add_special_tokens=False)
    assert len(adv_ids_once) == 1, f"</ADV> should be one token, got {adv_ids_once}"

    # ----- Loss weights & metric weights (common to train/test) -----
    if args.baseline:
        # Text-only baseline: train Head-A only, EndoScore from TextScore only.
        W = LossWeights(1.0, 0.0, 0.0)
        metric_weights = {"A": 1.0, "B": 0.0, "AB": 0.0}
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
    log.info(f"[config] mode={args.mode}  baseline={mode_desc}")
    log.info(f"[config] base_model={args.base_model}")
    log.info(f"[config] csv_path={args.csv_path}")
    log.info(f"[config] exam_type={args.exam_type}  unified_spec={args.unified_spec}")
    log.info(f"[config] prompt_instruction={args.prompt}")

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

    log.info(f"[config] Checkpoint saving: {args.save} (save_dir={args.save_dir})")
    log.info("============================================")

    # -------- Model --------
    model = DualHeadLM(model_name=args.base_model, struct_spec=spec)

    # 1) Ensure PAD/EOS exist and are distinct (may add <|pad|>)
    if tok.pad_token_id is None:
        tok.add_special_tokens({"pad_token": "<|pad|>"})

    assert tok.eos_token_id is not None, "Tokenizer must have an EOS token."

    if tok.pad_token_id == tok.eos_token_id:
        # Create a distinct PAD if a weird tokenizer uses EOS as PAD
        tok.add_special_tokens({"pad_token": "<|pad|>"})
        assert tok.pad_token_id != tok.eos_token_id, "PAD and EOS must be different!"

    # 2) Make tokenizer/backbone shapes align BEFORE LoRA wrapping (unconditional)
    model.backbone.resize_token_embeddings(len(tok))

    # Push ids into the backbone config
    model.backbone.config.pad_token_id = tok.pad_token_id
    model.backbone.config.eos_token_id = tok.eos_token_id
    log.info(f"[tok] pad_token: {tok.pad_token} id: {tok.pad_token_id}")
    log.info(f"[tok] eos_token: {tok.eos_token} id: {tok.eos_token_id}")

    # 3) Wrap ONLY the backbone with LoRA so your custom heads remain trainable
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

    # 4) (Re)apply a clean generation config LAST so warnings go away
    gc = GenerationConfig.from_model_config(model.backbone.config)
    gc.do_sample = False
    gc.pad_token_id = int(tok.pad_token_id)
    gc.eos_token_id = int(tok.eos_token_id)
    model.backbone.generation_config = gc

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
    def _slice_prompt(ids_row, mask_row, prompt_len_tokens=None, *, tok=None):
        """
        If prompt_len_tokens is provided (non-instruction mode), slice by that length.
        Otherwise (instruction mode), slice to </INPUT> (inclusive). Falls back to unpadded prefix.
        """
        row = [t for t, a in zip(ids_row, mask_row) if a == 1]  # drop left-padding
        if prompt_len_tokens is not None:
            return row[:prompt_len_tokens], [1] * min(prompt_len_tokens, len(row))

        # instruction-mode path: look for </INPUT>
        end_id = tok.convert_tokens_to_ids("</INPUT>") if tok else None
        if end_id is not None and end_id in row:
            j = row.index(end_id)
            row = row[: j + 1]  # keep through </INPUT>
        return row, [1] * len(row)
    
    def _truncate_after_complete_pair(text: str) -> str:
        # Find the end of 【建议】 sentence; cut there if no </ADV>
        import re
        if "</ADV>" in text:
            return text
        # crude: stop after first full stop following 【建议】
        m = re.search(r"(【建议】.*?[。！？])", text)
        if m:
            return text[:m.end()]
        return text

    def _decode_labels_to_text(labels_ids, tok):
        ids = labels_ids.detach().cpu().clone()
        ids[ids == PAD_IGNORE] = tok.pad_token_id
        texts = []
        for row in ids.tolist():                          # row is List[int]
            toks = [t for t in row if t != tok.pad_token_id]
            texts.append(tok.decode(toks, skip_special_tokens=True))
        return texts

    def _safe_sigmoid_np(x):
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
    
    META_PAT = re.compile(
        r"(?:</?think>.*?$)|"              # <think> ... </think>
        r"(?:\*\*?\s*注释\s*\*\*?.*?$)|"   # **注释** ...
        r"(?:\s*注释[:：].*?$)|"           # 注释：...
        r"(?:\s*附录[:：].*?$)|"           # 附录：...
        r"(?:\s*附注[:：].*?$)|"           # 附注：...
        r"(?:<tool_call>.*?$)|"            # <tool_call> ...
        r"(?:<tool_response>.*?$)|"        # <tool_response> ...
        r"(?:Human:.*?$)|"                 # Human: ...
        r"(?:User:.*?$)|"                  # User: ...
        r"(?:Assistant:.*?$)",             # Assistant: ...
        flags=re.S | re.I
    )

    def _strip_meta_blocks(s: str) -> str:
        # Remove meta/comment blocks and count how many times triggered.
        m = META_PAT.search(s)
        if m:
            return s[:m.start()].strip()
        return s
    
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

        return f"诊断：{diag} 建议：{adv}".strip()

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
    
    # --- Optional: keep only first 诊断+建议 pair ---
    def _keep_first_pair(text: str) -> str:
        # Prefer colon first
        s = re.sub(r"\s+", " ", text).strip()

        # Colon-style pair
        m = re.search(r"(诊断[:：]\s*.+?)(建议[:：]\s*.+?)(?:诊断[:：]|$)", s, flags=re.S)
        if m:
            d = m.group(1).strip()
            a = m.group(2).strip()
            # Discard if either side is trivial single-token like “和/报告”
            TRIVIAL = {"诊断：和", "建议：报告"}
            if d in TRIVIAL or a in TRIVIAL: 
                return ""
            return d + "\n" + a

        # Bracket fallback -> convert to colon
        m = re.search(r"(【诊断】\s*.+?)(【建议】\s*.+?)(?:【诊断】|$)", s, flags=re.S)
        if m:
            d = re.sub(r"^【诊断】", "诊断：", m.group(1)).strip()
            a = re.sub(r"^【建议】", "建议：", m.group(2)).strip()
            if d in {"诊断：和"} or a in {"建议：报告"}:
                return ""
            return d + "\n" + a

        # Tag fallback
        m = re.search(r"(<DIAG>.*?</DIAG>).*?(<ADV>.*?</ADV>)", text, flags=re.S)
        if m:
            diag = re.sub(r"</?DIAG>", "", m.group(1)).strip()
            adv  = re.sub(r"</?ADV>",  "", m.group(2)).strip()
            if not diag and not adv:
                return ""
            return f"诊断：{diag}\n建议：{adv}"

        # If nothing reliable, return empty
        return ""

    def _extract_json_diag_adv(text: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Try to extract 诊断 / 建议 from simple JSON-like output:
        { "诊断": "...", "建议": "..." }
        Very forgiving: not a full JSON parser, just regexes.
        """
        # Collapse whitespace to simplify regex
        compact = re.sub(r"\s+", " ", text)
        diag_match = re.search(r'"诊断"\s*:\s*"([^"]+)"', compact)
        adv_match  = re.search(r'"建议"\s*:\s*"([^"]+)"', compact)

        diag = diag_match.group(1).strip() if diag_match else None
        adv  = adv_match.group(1).strip() if adv_match else None
        return diag, adv

    def _extract_md_diag_adv(text: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Handle markdown-ish outputs like:
        ### 诊断：
        ...
        ### 建议：
        ...
        or with bullets under each.
        """
        # Normalize line breaks
        lines = text.splitlines()

        # Join into one string with special marker for heading splits
        normalized = "\n".join(lines)

        # Patterns for headings like "### 诊断", "### ✅ 诊断", "**诊断**", etc.
        # We'll just look for the word '诊断' and '建议' in heading-like lines.
        # Create crude sections.
        sections = re.split(r"(###\s*.*诊断.*|诊断[:：]\s*|[*_]*诊断[*_]*\s*[:：]?)", normalized)
        # sections structure is messy; safer to just find indices.
        diag_idx = None
        adv_idx  = None

        for m in re.finditer(r"(###\s*.*诊断.*|诊断[:：])", normalized):
            diag_idx = m.start()
            break

        for m in re.finditer(r"(###\s*.*建议.*|建议[:：])", normalized):
            adv_idx = m.start()
            break

        if diag_idx is None and adv_idx is None:
            return None, None

        diag_text = None
        adv_text  = None

        if diag_idx is not None:
            # From '诊断' heading/start until either 建议 or end
            end = adv_idx if (adv_idx is not None and adv_idx > diag_idx) else len(normalized)
            diag_block = normalized[diag_idx:end]
            # Strip header like "### 诊断" and keep the body
            diag_block = re.sub(r"^.*?诊断[:：]?", "", diag_block, flags=re.DOTALL)
            diag_text = diag_block.strip()

        if adv_idx is not None:
            adv_block = normalized[adv_idx:]
            adv_block = re.sub(r"^.*?建议[:：]?", "", adv_block, flags=re.DOTALL)
            adv_text = adv_block.strip()

        return diag_text or None, adv_text or None

    def _normalize_headA_to_colon(text: str) -> str:
        """
        Normalize various free-text / markdown / JSON styles into:
        '诊断：... 建议：...'
        Returns '' only if no reasonable 诊断/建议 can be found.
        """

        if not text:
            return ""

        # 1) If we already have colon style, use that directly.
        if "诊断：" in text and "建议：" in text:
            # Start from the first '诊断：'
            start = text.index("诊断：")
            norm = text[start:]
            return norm.strip()

        # 2) Try JSON-like extraction
        diag, adv = _extract_json_diag_adv(text)
        if diag or adv:
            diag_part = f"诊断：{diag}" if diag else ""
            adv_part  = f" 建议：{adv}" if adv else ""
            return (diag_part + adv_part).strip()

        # 3) Try markdown / heading style
        diag, adv = _extract_md_diag_adv(text)
        if diag or adv:
            diag_part = f"诊断：{diag}" if diag else ""
            adv_part  = f" 建议：{adv}" if adv else ""
            return (diag_part + adv_part).strip()

        # 4) Very loose fallback: look for first '诊断' and take everything after.
        m_diag = re.search(r"诊断[:：]", text)
        if m_diag:
            diag_text = text[m_diag.start():].strip()
            return diag_text

        # If we got here, we truly didn't find anything usable.
        return ""
    
    def build_src_ngram_maps(input_ids, attention_mask, tok, n=3):
        inp_id = tok.convert_tokens_to_ids("<INPUT>")
        end_id = tok.convert_tokens_to_ids("</INPUT>")

        # If tokenizer doesn’t know the tags, return empty maps so the processor is a no-op
        unk = tok.unk_token_id if hasattr(tok, "unk_token_id") else None
        if inp_id in (None, unk) or end_id in (None, unk):
            return [{} for _ in range(input_ids.size(0))]

        maps = []
        B, _ = input_ids.shape
        for i in range(B):
            row = input_ids[i].tolist()
            attn = attention_mask[i].tolist()
            row = [t for t, a in zip(row, attn) if a == 1]  # real tokens only
            try:
                s = row.index(inp_id) + 1
                e = row.index(end_id, s)
            except ValueError:
                maps.append({})
                continue

            span = row[s:e] if e > s else []
            m = {}
            if len(span) >= n:
                for j in range(len(span) - n + 1):
                    key = tuple(span[j:j+n-1])
                    nxt = span[j+n-1]
                    if key in m:
                        # allow multiple possible next ids
                        if isinstance(m[key], set):
                            m[key].add(nxt)
                        else:
                            m[key] = {m[key], nxt}
                    else:
                        m[key] = nxt
            maps.append(m)
        return maps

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
        tok,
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
            if args.debug:
                log.info(f"[eval] batch {b_idx+1}/{len(data_loader)} …")
            if taken >= num_eval_batches:
                break
            taken += 1

            if args.debug and b_idx == 0:
                ids_np  = batch["input_ids"].cpu().numpy()
                mask_np = batch["attention_mask"].cpu().numpy()
                for i in range(min(2, ids_np.shape[0])):
                    real_ids = [t for t, m in zip(ids_np[i], mask_np[i]) if m == 1]
                    txt = tok.decode(real_ids, skip_special_tokens=False)
                    log.info("[sanity/batch0_row%d]\n%s", i, txt)
            
            try:
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels_text    = batch["labels_text"].to(device)
                labels_struct  = batch["labels_struct"].to(device)  # [B, total_dim]

                # --- sanity check: left padding lengths ---
                in_lens = attention_mask.sum(dim=1)
                if args.debug and b_idx == 0:
                    log.info(f"[debug] attention_mask.sum(1): {in_lens.tolist()}")
                    log.info(f"[debug] batch['input_len']: {batch['input_len'].tolist()}")

                    # Optional: also show target lengths derived from labels
                    tgt_lens = (labels_text != PAD_IGNORE).sum(dim=1)
                    log.info(f"[debug] target_len: {tgt_lens.tolist()}")

                # Head-A generation
                # Encode </ADV> once
                adv_ids_once = tok.encode("</ADV>", add_special_tokens=False)

                # If </ADV> is a single token, use eos fast path; otherwise use sequence stopping
                eos_arg = adv_ids_once[0] if len(adv_ids_once) == 1 else None
                stopping_criteria = None if eos_arg is not None else StoppingCriteriaList([StopOnAnySequence([adv_ids_once])])

                if args.debug:
                    log.info(f"[debug] stop= {'single-token' if eos_arg is not None else f'sequence {adv_ids_once}'}")

                # Build bad_words_ids
                ban_tokens = [
                    "<|im_start|>",
                    "<|im_end|>",
                    "<tool_call>",
                    "&nbsp;", "&Anbsp;", "&Bsquo;",
                ]
                _bwi = []
                for t in ban_tokens:
                    ids = tok.encode(t, add_special_tokens=False)
                    # Only ban if it’s a single, known token
                    if len(ids) == 1 and ids[0] != tok.unk_token_id:
                        _bwi.append([int(ids[0])])

                bad_words_ids = _bwi or None

                # Keep originals for Head-B forward later
                orig_input_ids = input_ids
                orig_attention_mask = attention_mask

                # --- Build a prompt-only context up to </INPUT> (instruct) or by input_len (non-instruct) ---
                ids_list  = orig_input_ids.detach().cpu().tolist()
                mask_list = orig_attention_mask.detach().cpu().tolist()

                # if args.prompt == True -> instruct mode -> slice to </INPUT>
                # else -> non-instruct -> slice by input_len
                if args.prompt:
                    prompt_only_lengths = None
                else:
                    ilen = batch["input_len"]
                    if torch.is_tensor(ilen):
                        prompt_only_lengths = ilen.detach().cpu().tolist()
                    else:
                        prompt_only_lengths = list(ilen)

                prompt_ids, prompt_mask = [], []
                for i in range(len(ids_list)):
                    pl = None if prompt_only_lengths is None else int(prompt_only_lengths[i])
                    row_ids, row_mask = _slice_prompt(ids_list[i], mask_list[i],
                                                    prompt_len_tokens=pl, tok=tok)
                    # (defensive) if pl was longer than the row, slice_prompt already handled it,
                    # but you can clamp here too if you want.
                    prompt_ids.append(row_ids)
                    prompt_mask.append(row_mask)

                # pad to equal length
                maxL = max(len(x) for x in prompt_ids) if prompt_ids else 0
                pad_id = tok.pad_token_id

                # LEFT padding: pads at the front, real tokens at the end
                prompt_ids  = [[pad_id] * (maxL - len(x)) + x for x in prompt_ids]
                prompt_mask = [[0]      * (maxL - len(x)) + x for x in prompt_mask]

                input_ids      = torch.tensor(prompt_ids, device=orig_input_ids.device, dtype=orig_input_ids.dtype)
                attention_mask = torch.tensor(prompt_mask, device=orig_attention_mask.device, dtype=orig_attention_mask.dtype)

                # # (Optional) prefix-nudge into <DIAG> after </INPUT>
                # prefix_ids = tok.encode("<DIAG>诊断：", add_special_tokens=False)
                # if prefix_ids:
                #     B = input_ids.size(0)
                #     prefix = torch.tensor(prefix_ids, device=input_ids.device, dtype=input_ids.dtype).unsqueeze(0).repeat(B, 1)
                #     input_ids = torch.cat([input_ids, prefix], dim=1)
                #     attn_prefix = torch.ones((B, prefix.size(1)), device=attention_mask.device, dtype=attention_mask.dtype)
                #     attention_mask = torch.cat([attention_mask, attn_prefix], dim=1)

                # HF prefers integer masks
                attention_mask = attention_mask.long()

                src_maps = build_src_ngram_maps(input_ids, attention_mask, tok, n=3)

                # --- Optional sanity print ---
                if args.debug and b_idx == 0:
                    num_keys = [len(m) for m in src_maps]
                    log.info(f"[copy-penalty] ngram_keys_per_row={num_keys} (n=3)")
                    log.info(f"[debug] '</ADV>' tokenized to {adv_ids_once}")  

                logits_processor = LogitsProcessorList([
                    NoRepeatNGramLogitsProcessor(3),  
                ])

                gen_out = model.backbone.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    num_beams=1,
                    do_sample=False,                 
                    eos_token_id=eos_arg if eos_arg is not None else None,
                    stopping_criteria=stopping_criteria,
                    bad_words_ids=bad_words_ids,
                    logits_processor=logits_processor,
                    use_cache=True,
                    return_dict_in_generate=True,
                    output_scores=False,
                    # no_repeat_ngram_size=8,
                    # repetition_penalty=1.15,
                )

                # Slice generated-only per row
                sequences = gen_out.sequences  # [B, T_total]
                prefix_len = input_ids.size(1)  # current prompt length
                gen_only = sequences[:, prefix_len:]

                gen_only_list, new_lens = [], []

                if eos_arg is not None:
                    # single-token </ADV>
                    for row in gen_only:
                        ids = row.tolist()
                        if eos_arg in ids:
                            k = ids.index(eos_arg) + 1
                            ids = ids[:k]
                        t = torch.tensor(ids, device=row.device, dtype=row.dtype)
                        gen_only_list.append(t); new_lens.append(t.numel())
                else:
                    # multi-token sequence stop; trim if found, else keep all
                    L = len(adv_ids_once)
                    def _find_subseq(a, b):
                        for i in range(0, max(0, len(a)-len(b))+1):
                            if a[i:i+len(b)] == b:
                                return i
                        return -1
                    for row in gen_only:
                        ids = row.tolist()
                        idx = _find_subseq(ids, adv_ids_once)
                        if idx != -1:
                            ids = ids[:idx+L]
                        t = torch.tensor(ids, device=row.device, dtype=row.dtype)
                        gen_only_list.append(t); new_lens.append(t.numel())

                # --- sanity prints ---
                if args.debug:
                    log.info(f"[debug] prefix_len: {prefix_len} gen_total: {sequences.size(1)}")
                    log.info(f"[debug] new_len: {new_lens}")
                if all(l == 0 for l in new_lens):
                    log.warning("[warn] zero-length generations — check stop condition and prefix slicing")

                # Decode just the new tokens
                to_decode = [t.detach().cpu().tolist() for t in gen_only_list]
                decoded   = tok.batch_decode(to_decode, skip_special_tokens=False)
              
                # post-process preds
                decoded_raw = decoded  # keep a copy for debug
                decoded = [_trim_after_tags(x).strip() for x in decoded]

                _processed = []
                for x in decoded:
                    y = _extract_diag_adv(x)
                    # fallback: if extractor fails completely, keep original
                    _processed.append(y if y else x)
                decoded = _processed

                # decoded = [_normalize_headA_to_colon(x) for x in decoded]
                # decoded = [_keep_first_pair(x) for x in decoded]
                # decoded = [_truncate_after_complete_pair(x) for x in decoded]
                decoded = [re.sub(r"\s+", " ", x).strip() for x in decoded]

                # Improved per-batch debug prints (show first up to 2 items of this batch)
                DEBUG_EVAL_BATCH_EVERY = 32  # only dump for every 32nd eval batch
                if args.debug and (b_idx % DEBUG_EVAL_BATCH_EVERY == 0):
                    show_n = min(2, len(decoded), len(gen_only_list))

                    # 1) per-batch token-level / intermediate views
                    for i in range(show_n):
                        gen_text = tok.decode(gen_only_list[i].tolist(), skip_special_tokens=True)[:160]
                        log.info(f"[batch{b_idx}/i{i}] gen_only_raw: {gen_text}")
                        log.info(f"[batch{b_idx}/i{i}] decoded_raw: {decoded_raw[i][:160]}")
                        log.info(f"[batch{b_idx}/i{i}] decoded_norm: {decoded[i][:160]}")

                    # 2) Input + gold + pred views
                    gold_texts  = _decode_labels_to_text(labels_text, tok)
                    ids_np  = batch["input_ids"].cpu().numpy()
                    mask_np = batch["attention_mask"].cpu().numpy()
                    input_texts = []
                    for row_ids, row_mask in zip(ids_np, mask_np):
                        real_ids = [t for t, m in zip(row_ids, row_mask) if m == 1]
                        input_texts.append(tok.decode(real_ids, skip_special_tokens=False))

                    for i in range(show_n):
                        log.info("\n================= EVAL DEBUG SAMPLE %d =================", i)
                        log.info("[INPUT]: %r", input_texts[i][:400])
                        log.info("[GOLD]: %r", gold_texts[i])
                        log.info("[PRED]: %r", decoded[i])
                        log.info("[RAW]: %r", decoded_raw[i])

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

                # Head-B forward pass (logits)
                lm_logits, struct_logits, eos_logits = model(input_ids=orig_input_ids, attention_mask=orig_attention_mask)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                logits_np = struct_logits.detach().float().cpu().numpy()
                labels_np = labels_struct.detach().float().cpu().numpy()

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
                log.warning(f"[eval] batch {taken} skipped due to error: {e}")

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
            s = struct_f1s(y_true, y_pred, threshold=0.5, is_logits=True)
            B_struct = struct_score(s["f1_macro"], s["f1_micro"], alpha=0.7)
        else:
            s = {"f1_macro": 0.0, "f1_micro": 0.0}
            B_struct = 0.0

        if yA.size > 0 and yB.size > 0 and yA.shape == yB.shape:
            AB_consist = consistency_macro_f1(yA, yB)
        else:
            AB_consist = 0.0
        
        final_endo = endo_score(A_text, B_struct, AB_consist, weights=metric_weights)
        
        # 6) Print + wandb
        log.info(f"Samples: {len(preds_text)}")
        log.info(f"Text → ROUGE-L={rougeL:.4f}  ChrF={chrf:.4f}  BERT-F1={bertF:.4f}  TextScore={A_text:.4f}")
        log.info(f"Struct → macroF1={s['f1_macro']:.4f}  microF1={s['f1_micro']:.4f}  StructScore={B_struct:.4f}")
        log.info(f"A↔B   → ConsistScore={AB_consist:.4f}")
        log.info(f"EndoScore={final_endo:.4f}")

        if wandb_run is not None:
            wandb.log({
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
                "eval/global_step": global_step,
            },
            step=global_step,
            )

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

            # Trainable parameters only
            parameters = [p for p in model.parameters() if p.requires_grad]

            optim = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)

            # Load DeepSpeed config JSON
            with open(args.deepspeed, "r") as f:
                ds_config = json.load(f)

            model_engine, optim, _, _ = deepspeed.initialize(
                model=model,
                optimizer=optim,
                model_parameters=parameters,
                config=ds_config,
            )
            train_model = model_engine
            log.info("[deepspeed] Engine initialized.")

        else:
            # Plain / DDP path
            optim = torch.optim.AdamW(train_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        steps_per_epoch = max(1, math.ceil(len(ds_train) / args.batch_size))
        total_steps = args.epochs * steps_per_epoch // max(1, args.accum_steps)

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

        for ep in range(1, args.epochs + 1):
            train_model.train()
            if use_ddp and train_sampler is not None:
                train_sampler.set_epoch(ep)
            running = {"L_total": 0.0, "L_text": 0.0, "L_struct": 0.0, "L_eos": 0.0}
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

                # ---- training-time sanity check for Head-A text labels (run once) ----
                if args.debug and not did_sanity_check:
                    did_sanity_check = True

                    ids0      = input_ids[0].detach().cpu()
                    mask0     = attention_mask[0].detach().cpu()
                    prompt_L0 = int(batch["input_len"][0])  # # of non-pad tokens belonging to the prompt

                    # strip pads using attention_mask
                    padless_ids0 = [t for t, m in zip(ids0.tolist(), mask0.tolist()) if m == 1]

                    # split into [prompt | target] using input_len
                    prompt_ids0 = padless_ids0[:prompt_L0]
                    target_ids0 = padless_ids0[prompt_L0:]

                    prompt_txt0 = tok.decode(prompt_ids0, skip_special_tokens=False)
                    target_txt0 = tok.decode(target_ids0, skip_special_tokens=False)

                    # REAL leak check: DIAG/ADV tags must NOT appear in the *prompt*
                    if "<DIAG>" in prompt_txt0 or "<ADV>" in prompt_txt0:
                        log.error("[BUG] Head-A PROMPT leaked DIAG/ADV! This is a dataset or packing bug!")
                        log.error(f"[prompt0]\n{prompt_txt0}")
                        log.error(f"[target0]\n{target_txt0}")
                        raise RuntimeError("Label leakage detected in Head-A prompt")

                    log.info(f"[train/sanity/prompt0]\n{prompt_txt0}")
                    log.info(f"[train/sanity/target0]\n{target_txt0}")
                # ----------------------------------------------------------------------

                with torch.amp.autocast(
                    device_type="cuda" if torch.cuda.is_available() else "cpu",
                    dtype=autocast_dtype,
                    enabled=use_autocast,
                ):
                    lm_logits, struct_logits, eos_logits = train_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask
                    )
                    loss, parts = total_loss(
                        lm_logits, labels_text,
                        struct_logits, labels_struct,
                        eos_logits, labels_eos,
                        spec, W,
                        eos_keep_families={"segment","lesion_type","actions"},
                    )
                    
                    # ---- non-finite loss guard (every batch) ----
                    if not torch.isfinite(loss):
                        log.warning(f"[warn] ep{ep} step{step}: non-finite loss: {parts}")
                        if use_deepspeed:
                            train_model.zero_grad()
                        else:
                            optim.zero_grad(set_to_none=True)
                        continue

                    # Optional visibility into LM targets
                    lm_valid = int((labels_text != PAD_IGNORE).sum().item())
                    if lm_valid == 0:
                        log.warning(f"[warn] ep{ep} step{step}: zero LM targets in batch; continuing")
                        # you can choose to continue; lm_loss will return 0.0 now

                    # Skip non-finite losses (defensive during debugging)
                    if not torch.isfinite(torch.as_tensor(parts["L_total"])):
                        log.warning(f"[warn] ep{ep} step{step}: non-finite loss: {parts}")
                        if use_deepspeed:
                            train_model.zero_grad()
                        else:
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
                        sdim, edim = struct_logits.shape[-1], eos_logits.shape[-1]
                        if sdim != spec.total_dim or edim != len(spec.slots):
                            log.warning(
                                f"[shape-mismatch] struct_logits={struct_logits.shape}, eos_logits={eos_logits.shape}, "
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

                        # Non-DeepSpeed path: always zero grads here
                        optim.zero_grad(set_to_none=True)

                    # ---- Tiny probe eval callback ----
                    if args.debug and is_main_process:
                        EVAL_EVERY = 30  # adjust as you like

                        if EVAL_EVERY > 0 and global_step % EVAL_EVERY == 0 and global_step > 0:
                            log.info(f"[probe] Running tiny eval at global_step={global_step}...")
                            was_training = model.backbone.training
                            model.backbone.eval()
                            try:
                                for i, ex in enumerate(probe_examples):
                                    prompt_text = ex["text"]
                                    pred_text   = tiny_generate(model.backbone, tok, prompt_text)
                                    log.info(f"[probe/{i}/prompt]\n{prompt_text}")
                                    log.info(f"[probe/{i}/pred]\n{pred_text}")
                                    if looks_corrupted(pred_text):
                                        log.error(f"[probe/{i}] DETECTED CORRUPTION — aborting training!")
                                        raise SystemExit("LoRA divergence detected")
                            finally:
                                if was_training:
                                    model.backbone.train()
                    # ---- End tiny probe eval ----

                    if not use_deepspeed and sched is not None:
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

                    avg_L_total  = running["L_total"]/denom
                    avg_L_text   = running["L_text"]/denom
                    avg_L_struct = running["L_struct"]/denom
                    avg_L_eos    = running["L_eos"]/denom

                    msg = (f"[ep {ep}] step {step:>5}  gs {global_step:>5}  "
                        f"L_total={avg_L_total:.4f}  "
                        f"L_text={avg_L_text:.4f}  "
                        f"L_struct={avg_L_struct:.4f}  "
                        f"L_eos={avg_L_eos:.4f}  "
                        f"toks/s~{tps:.1f}")
                    log.info(msg)

                    # keep tqdm bar aligned with the same stats
                    pbar.set_postfix({
                        "L_total": f"{avg_L_total:.3f}",
                        "L_text":  f"{avg_L_text:.3f}",
                        "L_struct":f"{avg_L_struct:.3f}",
                        "L_eos":   f"{avg_L_eos:.3f}",
                        "toks/s":  f"{tps:.0f}",
                    })

                    if wandb_run is not None:
                        if use_deepspeed:
                            # DeepSpeed engine tracks LR internally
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
                            "train/lr": optim.param_groups[0]["lr"],
                        }
                        if grad_norm is not None and did_step:
                            log_dict["train/grad_norm"] = grad_norm
                        wandb.log(log_dict, step=global_step)

                    for k in running.keys():
                        running[k] = 0.0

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
                        families={"segments","lesion_type","actions"},
                        device=("cuda" if torch.cuda.is_available() else "cpu"),
                        num_eval_batches=eval_batches,
                        max_new_tokens=args.max_target,
                        bert_lang="zh",
                        wandb_run=wandb_run,
                    )
                except Exception as e:
                    if is_main_process:
                        log.warning(f"[eval] epoch {ep} skipped due to error: {e}")
            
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
            #             families={"segments", "lesion_type", "actions"},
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
                        log.warning(f"[save:lora] warning: failed to write meta.json: {e}")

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
                                log.warning(f"[best:lora] warning: failed to write meta.json: {e}")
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
            res = evaluate(
                model=base_model,
                data_loader=dl_test,
                tok=tok,
                FIELD_DICT=FIELD_DICT,
                families={"segments","lesion_type","actions"},
                device=("cuda" if torch.cuda.is_available() else "cpu"),
                num_eval_batches=test_batches,
                max_new_tokens=args.max_target,
                bert_lang="zh",
                wandb_run=wandb_run,
            )

            preds = res.get("preds_text", [])
            refs  = res.get("refs_text", [])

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

