# src/metrics.py

"""
Minimal metrics for Endoscopy Report Generator (Day 5 - blended version)

Included:
- ROUGE-L (char, robust for Chinese)
- ChrF (via sacrebleu if available)
- BERTScore-F1 (if bert-score installed)
- Head-A TextScore blend
- Head-B macro/micro F1 + blended StructScore
- A↔B ConsistScore (macro-F1 between text-extracted slots and Head-B slots)
- Final EndoScore blend
"""

from __future__ import annotations
from typing import List, Dict, Iterable, Tuple, Callable, Optional
import numpy as np

# Optional deps
try:
    import sacrebleu  # for ChrF
except Exception:
    sacrebleu = None

try:
    from bert_score import score as bert_score
except Exception:
    bert_score = None


# ------------------------------
# Utility helpers
# ------------------------------
def _safe_sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))

def _decode_struct_binary_from_logits(
    logits_np: np.ndarray,
    spec,
    *,
    score_thresh: float = 0.3,
    float_eps: float = 1e-6,
    float_mode: str = "eps",
    cat_mode: str = "gate",
    cat_conf_thresh: float = 0.5,
    return_cat_stats: bool = False,   # <<< NEW
):
    B, D = logits_np.shape
    out = np.zeros((B, D), dtype=bool)

    cat_confs = []  
    _logged_bad_span = False

    def _softmax_np(x):
        x = x - np.max(x, axis=1, keepdims=True)
        x = np.clip(x, -60.0, 60.0)
        ex = np.exp(x)
        return ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    
    for s in spec.slots:
        st, ed = int(s.start_idx), int(s.end_idx)

        if st < 0 or ed > D or ed <= st:
            if not _logged_bad_span:
                print(f"[decode_struct] BAD SPAN slot={getattr(s,'name',None)} kind={getattr(s,'kind',None)} st={st} ed={ed} D={D} (skipping)")
                _logged_bad_span = True
            continue
            
        span = logits_np[:, st:ed]

        if s.kind == "categorical":
            prob = _softmax_np(span)
            idx = np.argmax(prob, axis=1)
            conf = prob[np.arange(B), idx]
            cat_confs.append(conf)

            if cat_mode == "always":
                out[np.arange(B), st + idx] = True
            else:
                keep = conf >= cat_conf_thresh
                if np.any(keep):
                    out[np.where(keep)[0], st + idx[keep]] = True

        elif s.kind == "multilabel":
            prob = _safe_sigmoid_np(span)
            out[:, st:ed] = (prob >= score_thresh)

        elif s.kind == "float_min0":
            if float_mode == "always0":
                pass
            elif float_mode == "always1":
                out[:, st:ed] = True
            else:
                out[:, st] = (span[:, 0] > float_eps)

    if return_cat_stats:
        if cat_confs:
            cat_conf_all = np.concatenate(cat_confs, axis=0)
        else:
            cat_conf_all = np.array([], dtype=np.float32)
        return out, cat_conf_all

    return out

def _to_bool2d(arr) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype != bool:
        a = a.astype(bool)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {a.shape}")
    return a

def _prf1_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int,int,int]:
    tp = int(np.logical_and(y_true, y_pred).sum())
    fp = int(np.logical_and(~y_true, y_pred).sum())
    fn = int(np.logical_and(y_true, ~y_pred).sum())
    return tp, fp, fn

def _p_r_f1(tp: int, fp: int, fn: int) -> Tuple[float,float,float]:
    p = tp / (tp + fp + 1e-12)
    r = tp / (tp + fn + 1e-12)
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(p), float(r), float(f1)

def eval_actions_fp_metrics(*, y_true_struct, y_pred_logits, spec, score_thresh: float) -> dict:
    """
    Actions-only FP pressure metrics.
    """
    import torch
    device = y_pred_logits.device

    # ---- locate actions span ----
    try:
        if hasattr(spec, "span"):
            sl = spec.span("actions")   # slice(start, end)
        else:
            return {}
    except Exception:
        return {}

    logits_a = y_pred_logits[:, sl]          # [N, A]
    true_a   = y_true_struct[:, sl]          # [N, A]
    true_a   = (true_a > 0)

    pred_a = (torch.sigmoid(logits_a) >= float(score_thresh))

    tp = (pred_a & true_a).sum().item()
    fp = (pred_a & (~true_a)).sum().item()
    fn = ((~pred_a) & true_a).sum().item()

    num_pred = pred_a.sum(dim=1).float().mean().item()

    precision = tp / (tp + fp + 1e-9)
    recall    = tp / (tp + fn + 1e-9)

    return {
        "actions/num_pred": float(num_pred),
        "actions/tp": float(tp),
        "actions/fp": float(fp),
        "actions/fn": float(fn),
        "actions/precision": float(precision),
        "actions/recall": float(recall),
    }

# ------------------------------
# Head-A: text metrics
# ------------------------------
def rouge_l_char(pred: str, ref: str) -> float:
    """Character-level ROUGE-L F (robust for Chinese)."""
    a = list(pred.replace(" ", "").replace("\n", ""))
    b = list(ref.replace(" ", "").replace("\n", ""))
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0

    dp = [0] * (m + 1)
    for i in range(1, n + 1):
        prev = 0
        ai = a[i - 1]
        for j in range(1, m + 1):
            tmp = dp[j]
            if ai == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = tmp

    lcs = dp[m]
    prec = lcs / (n + 1e-12)
    rec  = lcs / (m + 1e-12)
    f = 2 * prec * rec / (prec + rec + 1e-12)
    return float(f)

def rouge_l_char_corpus(preds: List[str], refs: List[str]) -> float:
    assert len(preds) == len(refs)
    if not preds:
        return 0.0
    vals = [rouge_l_char(p, r) for p, r in zip(preds, refs)]
    return float(np.mean(vals))

def chrf_corpus(preds: List[str], refs: List[str]) -> float:
    """ChrF via sacrebleu (scaled to [0,1]); returns 0.0 if sacrebleu missing."""
    if sacrebleu is None or not preds:
        return 0.0
    return float(sacrebleu.corpus_chrf(preds, [refs]).score / 100.0)

def bertscore_f1_corpus(preds: List[str], refs: List[str], lang: str = "zh", device: Optional[str] = None) -> float:
    """BERTScore-F1 (rescaled baseline). Returns 0.0 if bert-score missing."""
    if bert_score is None or not preds:
        return 0.0
    P, R, F = bert_score(preds, refs, lang=lang, rescale_with_baseline=True, device=device)
    return float(F.mean().item())

def text_score(bert_f1: float, rougeL: float, chrf: float, w=(0.5, 0.3, 0.2)) -> float:
    """Blend to a single TextScore."""
    w_bert, w_rouge, w_chrf = w
    s = w_bert + w_rouge + w_chrf
    if s <= 0: s = 1.0
    w_bert, w_rouge, w_chrf = w_bert/s, w_rouge/s, w_chrf/s
    return float(w_bert*bert_f1 + w_rouge*rougeL + w_chrf*chrf)

# ------------------------------
# Head-B: structure metrics
# ------------------------------
def struct_f1s(
    y_true_struct: np.ndarray,      # [N, D] packed labels_struct (one-hot/multi-hot)
    y_pred_logits: np.ndarray,      # [N, D] raw logits
    spec,                           # StructSpec
    *,
    score_thresh: float = 0.5,      # used for multilabel decoding only
    float_mode: str = "always0",    # usually ignore floats in F1
    cat_mode: str = "gate",         # "always" or "gate"
    cat_conf_thresh: float = 0.5,   # gate threshold for categorical slots
    keep_families: set[str] | None = None,   
) -> Dict[str, float]:
    """
    Slot-aware decoding + F1 over dims.

    If keep_families is provided, only dims belonging to those slot families
    are included in the macro/micro counts (without slicing the packed vectors).
    """

    y_true = (np.asarray(y_true_struct) > 0.5)

    # slot-aware binarization in the same packed space as labels_struct
    Bbin = _decode_struct_binary_from_logits(
        np.asarray(y_pred_logits),
        spec,
        score_thresh=float(score_thresh),
        float_mode=str(float_mode),
        cat_mode=str(cat_mode),
        cat_conf_thresh=float(cat_conf_thresh),
        return_cat_stats=False,
    )

    # Build an "allowed dims" mask in packed space
    if keep_families is not None:
        D = y_true.shape[1]
        dim_mask = np.zeros((D,), dtype=bool)
        for s in spec.slots:
            fam = str(getattr(s, "name", ""))  # your code uses s.name as family
            if fam in keep_families:
                st, ed = int(s.start_idx), int(s.end_idx)
                # guard bad spans
                if 0 <= st < ed <= D:
                    dim_mask[st:ed] = True

        # If nothing matched, fall back to full vector to avoid all-zero mask weirdness
        if dim_mask.any():
            y_true_use = y_true[:, dim_mask]
            Bbin_use   = Bbin[:, dim_mask]
        else:
            y_true_use = y_true
            Bbin_use   = Bbin
    else:
        y_true_use = y_true
        Bbin_use   = Bbin

    # micro
    tp, fp, fn = _prf1_counts(y_true_use, Bbin_use)
    _, _, f1_micro = _p_r_f1(tp, fp, fn)

    # macro (avg over dims)
    L = y_true_use.shape[1]
    f1s = []
    for j in range(L):
        tpj, fpj, fnj = _prf1_counts(y_true_use[:, j], Bbin_use[:, j])
        _, _, f1j = _p_r_f1(tpj, fpj, fnj)
        f1s.append(f1j)
    f1_macro = float(np.mean(f1s)) if L else 0.0

    return {"f1_macro": float(f1_macro), "f1_micro": float(f1_micro)}

def struct_score(f1_macro: float, f1_micro: float, alpha: float = 0.7) -> float:
    """Blend macro/micro F1 into a single StructScore."""
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    return float(alpha * f1_macro + (1.0 - alpha) * f1_micro)


# ------------------------------
# A↔B: consistency (macro-F1 on slots)
# ------------------------------
def consistency_macro_f1(
    y_slots_from_text: np.ndarray,
    y_slots_from_headb: np.ndarray,
) -> float:
    """
    y_slots_from_text: [N, L] bool/binary extracted from Head-A text
    y_slots_from_headb: [N, L] bool/binary from Head-B predictions (thresholded externally if desired)
    Returns macro-F1 across slots.
    """
    A = _to_bool2d(y_slots_from_text)
    B = _to_bool2d(y_slots_from_headb)
    if A.shape != B.shape:
        raise ValueError(f"Inconsistent shapes for consistency check: {A.shape} vs {B.shape}")

    L = A.shape[1]
    f1s = []
    for j in range(L):
        tpj, fpj, fnj = _prf1_counts(A[:, j], B[:, j])
        _, _, f1j = _p_r_f1(tpj, fpj, fnj)
        f1s.append(f1j)
    return float(np.mean(f1s)) if L else 0.0

def consistency_A_to_B(
    y_slots_from_text: np.ndarray,
    y_slots_from_headb: np.ndarray,
    *,
    ignore_empty_A: bool = True,
) -> float:
    """
    Asymmetric consistency: only evaluate indices where A==1 (Head-A mentions).
    Computes per-example recall: |A ∩ B| / |A|, then averages over examples.

    If an example has no A positives:
      - ignore_empty_A=True  -> exclude from average (recommended)
      - ignore_empty_A=False -> define score as 0.0 for that example
    """
    A = _to_bool2d(y_slots_from_text)
    B = _to_bool2d(y_slots_from_headb)
    if A.shape != B.shape:
        raise ValueError(f"Inconsistent shapes for consistency check: {A.shape} vs {B.shape}")

    denom = A.sum(axis=1).astype(np.float32)  # [N]
    numer = np.logical_and(A, B).sum(axis=1).astype(np.float32)

    if ignore_empty_A:
        mask = denom > 0
        if not np.any(mask):
            return 0.0
        return float(np.mean(numer[mask] / (denom[mask] + 1e-12)))
    else:
        per_ex = numer / (denom + 1e-12)
        per_ex = np.where(denom > 0, per_ex, 0.0)
        return float(np.mean(per_ex))

def consistency_f1(yA: np.ndarray, yB: np.ndarray) -> float:
    # yA,yB: [N, D] bool
    inter = np.logical_and(yA, yB).sum(axis=1).astype(np.float32)
    a = yA.sum(axis=1).astype(np.float32)
    b = yB.sum(axis=1).astype(np.float32)

    prec = inter / (b + 1e-12)  # B→A
    rec  = inter / (a + 1e-12)  # A→B
    f1   = 2 * prec * rec / (prec + rec + 1e-12)
    return float(f1.mean())

# ------------------------------
# Final composite
# ------------------------------
def endo_score(
    text_score_val: float,
    struct_score_val: float,
    consist_score_val: float,
    weights: Dict[str, float] = None
) -> float:
    """
    EndoScore = wA*Text + wB*Struct + wAB*Consistency; defaults (0.4, 0.4, 0.2).
    """
    if weights is None:
        weights = {"A": 0.4, "B": 0.4, "AB": 0.2}
    wA = float(weights.get("A", 0.4))
    wB = float(weights.get("B", 0.4))
    wAB = float(weights.get("AB", 0.2))
    s = wA + wB + wAB
    if s <= 0: s = 1.0
    wA, wB, wAB = wA/s, wB/s, wAB/s
    return float(wA*text_score_val + wB*struct_score_val + wAB*consist_score_val)
