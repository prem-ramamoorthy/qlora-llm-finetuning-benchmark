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


def test_predict_keeps_clause_order_with_length_grouping(tmp_path):
    """trainer.predict must return rows in dataset order even with length grouping on,
    or predictions are written onto the wrong clauses. Tiny random BERT, no download."""
    import torch
    from transformers import BertConfig, BertForSequenceClassification, DataCollatorWithPadding
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models

    from ledgar_ft.baselines.encoder import OrderedEvalTrainer

    torch.manual_seed(0)
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"[PAD]": 0, "a": 1}, "[PAD]")),
                                  pad_token="[PAD]")
    model = BertForSequenceClassification(BertConfig(
        vocab_size=8, hidden_size=8, num_hidden_layers=1, num_attention_heads=1,
        intermediate_size=8, num_labels=5))
    # lengths that a length-grouped sampler would reorder; label = row index % 5
    rows = [{"input_ids": [1] * n, "attention_mask": [1] * n, "labels": i % 5}
            for i, n in enumerate([3, 40, 7, 25, 2, 33, 11, 5, 19, 1, 28, 9])]
    cfg = {**load_config("encoder"), "batch_size": 4}
    trainer = OrderedEvalTrainer(model=model, args=training_args(cfg, tmp_path, 1, 0),
                                 eval_dataset=rows, data_collator=DataCollatorWithPadding(tok))
    trainer.args.per_device_eval_batch_size = 4
    out = trainer.predict(rows)
    assert list(out.label_ids) == [r["labels"] for r in rows]
