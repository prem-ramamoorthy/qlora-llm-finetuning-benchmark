"""Metrics and prediction parsing behave as documented."""
import math

import pytest

from ledgar_ft.eval.metrics import percentile, scores
from ledgar_ft.eval.predict import Completion, extract_label, label_confidence, prediction

LABELS = ["Governing Laws", "Notices", "Waivers", "Waiver Of Jury Trials"]


def test_macro_f1_matches_sklearn_without_invalid():
    from sklearn.metrics import f1_score
    gold = ["Notices", "Notices", "Waivers", "Governing Laws", "Waivers"]
    pred = ["Notices", "Waivers", "Waivers", "Notices", "Governing Laws"]
    s = scores(gold, pred)
    assert s["macro_f1"] == pytest.approx(f1_score(gold, pred, average="macro"))
    assert s["accuracy"] == pytest.approx(2 / 5)


def test_invalid_is_a_miss_but_not_a_false_positive():
    s = scores(["Notices", "Waivers"], ["Notices", None])
    # Notices: tp 1 -> F1 1; Waivers: fn 1 -> F1 0
    assert s["macro_f1"] == pytest.approx(0.5)
    assert s["invalid"] == 1 and s["labels_scored"] == 2


def test_label_predicted_but_absent_from_gold_counts_as_zero():
    s = scores(["Notices", "Notices"], ["Notices", "Waivers"])
    # Notices: tp1 fn1 -> 2/3; Waivers: fp1 -> 0
    assert s["macro_f1"] == pytest.approx((2 / 3 + 0) / 2)


def test_percentile_nearest_rank():
    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile([5.0], 95) == 5.0
    assert percentile([], 50) is None


@pytest.mark.parametrize("text, label", [
    ("Notices", "Notices"),
    ("notices.", "Notices"),
    ('"Waivers"', "Waivers"),
    ('{"label": "Waiver Of Jury Trials"}', "Waiver Of Jury Trials"),
    ("The clause type is Notices", None),
    ('{"label": "Something Else"}', None),
])
def test_extract_label(text, label):
    assert extract_label(text, LABELS) == label


def test_confidence_skips_json_scaffolding():
    tokens = [('{"', -5.0), ("label", -5.0), ('":"', -5.0), ("Not", -0.1), ("ices", -0.2), ('"}', -5.0)]
    assert label_confidence(tokens, "Notices") == pytest.approx(math.exp(-0.3))
    assert label_confidence(None, "Notices") is None
    assert label_confidence(tokens, None) is None


def test_fallback_uses_constraint_only_for_invalid_free_answer():
    rec = {"id": "x", "label": "Notices"}
    free_ok = Completion("Notices", [("Not", -0.1), ("ices", 0.0)], 10, 2, latency_s=1.0)
    row = prediction(rec, LABELS, free_ok, None)
    assert row["predicted"] == "Notices" and row["unconstrained_valid"] and not row["constrained"]

    free_bad = Completion("It is about notices", None, 10, 5, latency_s=1.0)
    forced = Completion('"Notices"', [('"', -9.0), ("Not", -0.1), ("ices", 0.0), ('"', 0.0)],
                        10, 3, latency_s=2.0)
    row = prediction(rec, LABELS, free_bad, forced)
    assert row["predicted"] == "Notices" and row["unconstrained_valid"] is False
    assert row["constrained"] and row["latency_s"] == 3.0 and row["input_tokens"] == 20
    assert row["confidence"] == pytest.approx(math.exp(-0.1))


# ---------------------------------------------------------------- micro-F1, confusion, CI

from ledgar_ft.eval.metrics import INVALID, bootstrap_ci, confusion, top_confusions  # noqa: E402


def test_micro_f1_matches_sklearn_and_accuracy_without_invalid():
    from sklearn.metrics import f1_score
    gold = ["Notices", "Notices", "Waivers", "Governing Laws", "Waivers"]
    pred = ["Notices", "Waivers", "Waivers", "Notices", "Governing Laws"]
    s = scores(gold, pred)
    assert s["micro_f1"] == pytest.approx(f1_score(gold, pred, average="micro"))
    assert s["micro_f1"] == pytest.approx(s["accuracy"])


def test_invalid_lowers_micro_recall_not_precision():
    s = scores(["Notices", "Waivers", "Waivers", "Notices"], ["Notices", "Waivers", None, None])
    # precision 2/2, recall 2/4 -> F1 2/3
    assert s["micro_f1"] == pytest.approx(2 / 3)
    assert scores(["Notices"], [None])["micro_f1"] == 0.0


def test_confusion_rows_gold_columns_predicted_then_invalid():
    m = confusion(["Notices", "Notices", "Waivers"], ["Waivers", None, "Waivers"], LABELS)
    assert len(m) == len(LABELS) and len(m[0]) == len(LABELS) + 1
    notices, waivers = LABELS.index("Notices"), LABELS.index("Waivers")
    assert m[notices][waivers] == 1 and m[notices][len(LABELS)] == 1
    assert m[waivers][waivers] == 1 and sum(map(sum, m)) == 3


def test_top_confusions_counts_mistakes_only():
    top = top_confusions(["Notices"] * 3 + ["Waivers"], ["Waivers", "Waivers", None, "Waivers"], 5)
    assert top[0] == {"gold": "Notices", "predicted": "Waivers", "count": 2,
                      "share_of_gold": pytest.approx(2 / 3)}
    assert {"gold": "Notices", "predicted": INVALID, "count": 1,
            "share_of_gold": pytest.approx(1 / 3)} in top


def test_bootstrap_ci_brackets_the_score_and_is_reproducible():
    import random
    rng = random.Random(0)
    gold = [rng.choice(LABELS) for _ in range(400)]
    pred = [g if rng.random() < 0.7 else rng.choice(LABELS + [None]) for g in gold]
    ci = bootstrap_ci(gold, pred, n_resamples=500, seed=1)
    s = scores(gold, pred)
    for m in ("macro_f1", "micro_f1", "accuracy"):
        low, high = ci[m]
        assert low < s[m] < high and high - low < 0.2
    assert ci == bootstrap_ci(gold, pred, n_resamples=500, seed=1)


def test_bootstrap_ci_of_a_perfect_run_is_a_point():
    gold = ["Notices", "Waivers"] * 20
    assert bootstrap_ci(gold, gold, n_resamples=200)["macro_f1"] == [1.0, 1.0]
