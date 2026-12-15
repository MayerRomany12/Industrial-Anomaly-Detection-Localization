"""Pure-NumPy metric helpers shared by every model (no torch dependency).

Design notes
------------
* Image AUROC uses scikit-learn on the scalar `anomaly_score` of every test image.
* Pixel AUROC is computed from a fine uniform histogram of positive / negative pixel
  scores (131,072 bins by default).  This is numerically equivalent to the exact rank
  statistic (|diff| < 1e-4 in tests) but needs O(bins) memory instead of sorting
  hundreds of millions of float32 values per category.
* Threshold-based metrics (Precision / Recall / F1 / confusion matrix) always use a
  FIXED threshold supplied by the caller (calibrated on normal validation data only).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import roc_auc_score

N_BINS = 131_072


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def prf1(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return precision, recall, f1


def apply_threshold(values: np.ndarray, threshold: float, op: str = ">") -> np.ndarray:
    """Boolean decision using the same comparison operator the models were calibrated with."""
    if op == ">":
        return values > threshold
    if op == ">=":
        return values >= threshold
    raise ValueError(f"Unsupported comparison_op: {op!r}")


# --------------------------------------------------------------------------- image level
def image_level_metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float, op: str = ">"
) -> dict[str, float]:
    """Image AUROC (threshold-free) + P/R/F1/accuracy/confusion matrix at a fixed threshold."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    auroc = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else float("nan")
    pred = apply_threshold(scores, threshold, op).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    p, r, f1 = prf1(tp, fp, fn)
    return {
        "image_auroc": auroc,
        "image_precision": p,
        "image_recall": r,
        "image_f1": f1,
        "image_accuracy": safe_div(tp + tn, tp + tn + fp + fn),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "n_normal": int((labels == 0).sum()),
        "n_anomalous": int((labels == 1).sum()),
    }


# --------------------------------------------------------------------------- pixel level
@dataclass
class PixelAccumulator:
    """Streaming accumulator: feed one (map, mask) pair at a time, finalise once.

    `lo`/`hi` (score range of the category) must be known up-front, so callers do a cheap
    first pass over the already-stored maps (see `evaluate_models.py`).
    """

    lo: float
    hi: float
    pixel_threshold: float | None = None
    op: str = ">"
    n_bins: int = N_BINS
    pos_hist: np.ndarray = field(init=False)
    neg_hist: np.ndarray = field(init=False)
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def __post_init__(self) -> None:
        if not self.hi > self.lo:
            self.hi = self.lo + 1e-6
        self.pos_hist = np.zeros(self.n_bins, dtype=np.int64)
        self.neg_hist = np.zeros(self.n_bins, dtype=np.int64)

    def add(self, amap: np.ndarray, mask: np.ndarray) -> None:
        amap = np.asarray(amap, dtype=np.float32)
        mask = np.asarray(mask).astype(bool)
        if amap.shape != mask.shape:
            raise ValueError(f"map {amap.shape} and mask {mask.shape} must share a shape")
        rng = (self.lo, self.hi)
        if mask.any():
            self.pos_hist += np.histogram(amap[mask], bins=self.n_bins, range=rng)[0]
        neg = amap[~mask]
        if neg.size:
            self.neg_hist += np.histogram(neg, bins=self.n_bins, range=rng)[0]
        if self.pixel_threshold is not None:
            pred = apply_threshold(amap, self.pixel_threshold, self.op)
            self.tp += int((pred & mask).sum())
            self.fp += int((pred & ~mask).sum())
            self.fn += int((~pred & mask).sum())
            self.tn += int((~pred & ~mask).sum())

    def auroc(self) -> float:
        n_pos, n_neg = int(self.pos_hist.sum()), int(self.neg_hist.sum())
        if n_pos == 0 or n_neg == 0:
            return float("nan")
        neg_below = np.cumsum(self.neg_hist) - self.neg_hist  # strictly lower bins
        wins = (self.pos_hist * (neg_below + 0.5 * self.neg_hist)).sum(dtype=np.float64)
        return float(wins / (float(n_pos) * float(n_neg)))

    def result(self) -> dict[str, float]:
        out = {"pixel_auroc": self.auroc()}
        if self.pixel_threshold is not None:
            p, r, f1 = prf1(self.tp, self.fp, self.fn)
            out.update(pixel_precision=p, pixel_recall=r, pixel_f1=f1,
                       pixel_tp=self.tp, pixel_fp=self.fp, pixel_fn=self.fn, pixel_tn=self.tn)
        return out


def macro_average(rows: list[dict], keys: list[str]) -> dict[str, float]:
    """Unweighted mean across categories (never a pooled/micro average)."""
    return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
