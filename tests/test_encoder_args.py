"""The encoder baseline's TrainingArguments build on the installed transformers
(group_by_length was renamed in transformers 5 and crashed the Kaggle run)."""
from ledgar_ft.baselines.encoder import length_grouping, training_args
from ledgar_ft.config import load_config


def test_training_args_build_on_this_transformers(tmp_path):
    args = training_args(load_config("encoder"), tmp_path, epochs=1, warmup_steps=0)
    assert args.load_best_model_at_end and args.metric_for_best_model == "macro_f1"
    grouping = length_grouping()
    assert grouping, "no length-grouping argument found in TrainingArguments"
    key, value = next(iter(grouping.items()))
    assert getattr(args, key) == value
