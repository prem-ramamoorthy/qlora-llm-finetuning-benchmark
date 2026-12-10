"""Classification metrics for the shared prediction format.

Macro-F1 is averaged over every label that occurs in the gold labels or among the valid
predictions (sklearn's convention), so a type the model invents for a set where it never
occurs counts as an F1 of 0. An invalid prediction (None) is a miss for the gold label
and a false positive for nothing.
"""
from collections import Counter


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


def scores(gold: list[str], pred: list[str | None]) -> dict:
    labels = per_label(gold, pred)
    n = len(gold)
    return {
        "n": n,
        "accuracy": sum(g == p for g, p in zip(gold, pred)) / n if n else 0.0,
        "macro_f1": sum(v["f1"] for v in labels.values()) / len(labels) if labels else 0.0,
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
