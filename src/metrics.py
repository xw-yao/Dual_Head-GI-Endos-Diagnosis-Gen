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
def _safe_sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))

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
    y_true_bin: np.ndarray,
    y_pred_scores: np.ndarray,
    *,
    threshold: float = 0.5,
    is_logits: bool = True
) -> Dict[str, float]:
    """
    Return macro/micro F1 only (no AUROC etc.).
    y_true_bin: [N, L] {0,1}
    y_pred_scores: [N, L] logits or probs
    """
    y_true = (np.asarray(y_true_bin) > 0)
    if is_logits:
        y_prob = _safe_sigmoid(np.asarray(y_pred_scores))
    else:
        y_prob = np.asarray(y_pred_scores)
    y_pred = (y_prob >= threshold)

    # micro
    tp, fp, fn = _prf1_counts(y_true, y_pred)
    _, _, f1_micro = _p_r_f1(tp, fp, fn)

    # macro (avg over slots)
    L = y_true.shape[1]
    f1s = []
    for j in range(L):
        tpj, fpj, fnj = _prf1_counts(y_true[:, j], y_pred[:, j])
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
