"""Classification metrics for the shared prediction format.

Macro-F1 is averaged over every label that occurs in the gold labels or among the valid
predictions (sklearn's convention), so a type the model invents for a set where it never
occurs counts as an F1 of 0. An invalid prediction (None) is a miss for the gold label
and a false positive for nothing.

Micro-F1 pools the counts over all labels: precision = correct / valid predictions,
recall = correct / clauses (= accuracy). With no invalid predictions it equals accuracy;
invalid answers lower recall but not precision.

bootstrap_ci resamples the clauses with replacement (n_resamples times, fixed seed) and
recomputes the metrics on each resample; the interval is the percentile interval.
"""
from collections import Counter

import numpy as np

INVALID = "(invalid)"


def per_label(gold: list[str], pred: list[str | None]) -> dict[str, dict]:
    tp, fp, fn = Counter(), Counter(), Counter()
    for g, p in zip(gold, pred, strict=True):
        if p == g:
            tp[g] += 1
        else:
            fn[g] += 1
            if p is not None:
                fp[p] += 1
    out = {}
    for label in sorted(set(gold) | {p for p in pred if p is not None}):
        denom = 2 * tp[label] + fp[label] + fn[label]
        out[label] = {"tp": tp[label], "fp": fp[label], "fn": fn[label],
                      "support": tp[label] + fn[label],
                      "f1": 2 * tp[label] / denom if denom else 0.0}
    return out


def micro_f1(n_correct: int, n_valid: int, n: int) -> float:
    if n_correct == 0:
        return 0.0
    precision, recall = n_correct / n_valid, n_correct / n
    return 2 * precision * recall / (precision + recall)


def scores(gold: list[str], pred: list[str | None]) -> dict:
    labels = per_label(gold, pred)
    n = len(gold)
    correct = sum(g == p for g, p in zip(gold, pred))
    return {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "macro_f1": sum(v["f1"] for v in labels.values()) / len(labels) if labels else 0.0,
        "micro_f1": micro_f1(correct, sum(p is not None for p in pred), n),
        "invalid": sum(p is None for p in pred),
        "labels_scored": len(labels),
        "per_label": labels,
    }


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile, q in [0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(q / 100 * len(ordered) + 0.5) - 1))
    return ordered[k]


def confusion(gold: list[str], pred: list[str | None], labels: list[str]) -> list[list[int]]:
    """Counts, rows = gold label, columns = predicted label then INVALID, both in the order
    of `labels` (labels.json)."""
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * (len(labels) + 1) for _ in labels]
    for g, p in zip(gold, pred, strict=True):
        matrix[index[g]][len(labels) if p is None else index[p]] += 1
    return matrix


def top_confusions(gold: list[str], pred: list[str | None], k: int) -> list[dict]:
    """The k most frequent (gold, predicted) mistakes, invalid answers included."""
    pairs = Counter((g, INVALID if p is None else p) for g, p in zip(gold, pred) if g != p)
    support = Counter(gold)
    return [{"gold": g, "predicted": p, "count": c, "share_of_gold": c / support[g]}
            for (g, p), c in pairs.most_common(k)]


def _resampled(g: np.ndarray, p: np.ndarray, n_labels: int) -> dict[str, float]:
    """macro-F1, micro-F1, accuracy from integer-coded gold and predictions (-1 = invalid)."""
    n = len(g)
    hit = p == g
    valid = p >= 0
    tp = np.bincount(g[hit], minlength=n_labels)
    fn = np.bincount(g[~hit], minlength=n_labels)
    fp = np.bincount(p[~hit & valid], minlength=n_labels)
    present = (tp + fn + fp) > 0                      # gold or predicted in this resample
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros(n_labels), where=denom > 0)
    correct = int(hit.sum())
    return {"macro_f1": float(f1[present].mean()) if present.any() else 0.0,
            "micro_f1": micro_f1(correct, int(valid.sum()), n),
            "accuracy": correct / n}


def bootstrap_ci(gold: list[str], pred: list[str | None], n_resamples: int = 1000,
                 level: float = 0.95, seed: int = 42) -> dict[str, list[float]]:
    """Percentile bootstrap interval [low, high] for macro-F1, micro-F1 and accuracy."""
    if not gold:
        return {}
    names = sorted(set(gold) | {p for p in pred if p is not None})
    index = {label: i for i, label in enumerate(names)}
    g = np.array([index[x] for x in gold])
    p = np.array([-1 if x is None else index[x] for x in pred])
    rng = np.random.default_rng(seed)
    draws = [_resampled(g[idx], p[idx], len(names))
             for idx in rng.integers(0, len(g), size=(n_resamples, len(g)))]
    alpha = (1 - level) / 2
    return {m: [float(np.quantile([d[m] for d in draws], alpha)),
                float(np.quantile([d[m] for d in draws], 1 - alpha))]
            for m in ("macro_f1", "micro_f1", "accuracy")}
