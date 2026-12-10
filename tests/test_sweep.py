"""The sweep plan in configs/sweep.yaml and the helpers that run it."""
import pytest

from ledgar_ft.config import load_config
from ledgar_ft.train.sweep import (estimate_hours, next_trial, trial_name, trials,
                                   wandb_spec)

CFG = load_config("sweep")


def test_trials_stay_in_the_planned_grid_and_budget():
    ts = CFG["trials"]
    assert 8 <= len(ts) <= 10                                   # GPU budget: ~8-10 runs
    assert {t["learning_rate"] for t in ts} == {1e-4, 2e-4, 3e-4}
    assert {t["r"] for t in ts} == {8, 16, 32}
    assert {t["epochs"] for t in ts} == {1, 2, 3}
    assert len(trials(CFG)) == len(ts)                          # no duplicate trial
    assert CFG["train_examples"] == 2000


def test_wandb_spec_is_a_grid_over_every_trial_once():
    spec = wandb_spec(CFG)
    assert spec["method"] == "grid"
    assert spec["parameters"]["trial"]["values"] == [trial_name(t) for t in CFG["trials"]]
    assert spec["metric"] == {"name": "sweep/val_macro_f1", "goal": "maximize"}


def test_trial_name_is_readable():
    assert trial_name({"learning_rate": 2e-4, "r": 16, "epochs": 3}) == "lr2e-04_r16_ep3"


def test_next_trial_follows_the_grid_order():
    names = ["a", "b", "c"]
    assert next_trial(names, set()) == "a"
    assert next_trial(names, {"a", "c"}) == "b"
    assert next_trial(names, set(names)) is None


def test_estimate_scales_with_epochs():
    one = estimate_hours({"epochs": 1}, CFG, 40)
    three = estimate_hours({"epochs": 3}, CFG, 40)
    score = CFG["score_minutes"] / 60
    # 2,000 clauses / 16 per step = 125 steps per epoch
    assert one - score == pytest.approx(125 * 40 / 3600)
    assert three - score == pytest.approx(3 * (one - score))
