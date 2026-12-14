"""Export: the Ollama template renders the training prompt, the Hub completion marker
decides what counts as a final adapter, the model card table."""
import json

import pytest

from ledgar_ft.eval import hf_predict
from ledgar_ft.eval.report import results_table
from ledgar_ft.export.modelfile import TEMPLATE, modelfile, render
from ledgar_ft.prompts import build_messages
from ledgar_ft.train.lora import DONE_FILE, training_done

LABELS = ["Governing Laws", "Notices", "Waivers"]


def test_modelfile_has_template_system_and_stops():
    text = modelfile("m-Q4_K_M.gguf", LABELS, 4096, 48)
    assert text.startswith("FROM ./m-Q4_K_M.gguf\n")
    assert f'TEMPLATE """{TEMPLATE}"""' in text
    assert "Clause types:\nGoverning Laws\nNotices\nWaivers" in text
    assert 'PARAMETER stop "<|im_end|>"' in text and "PARAMETER temperature 0" in text


def test_template_matches_the_qwen3_chat_template():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B-Base",
                                                         local_files_only=True)
    except Exception:
        pytest.skip("Qwen3 tokenizer not in the local cache")
    from ledgar_ft.train.tokenization import render_prompt
    messages = build_messages("This Agreement is governed by New York law.", LABELS)
    assert render(messages) == render_prompt(tok, messages)


def test_training_done_needs_marker_and_adapter(tmp_path):
    out = tmp_path / "lora"
    (out / "adapter").mkdir(parents=True)
    assert training_done(out, None) is None
    (out / DONE_FILE).write_text(json.dumps({"steps": 1250}))
    assert training_done(out, None) is None              # marker without the adapter
    (out / "adapter" / "adapter_config.json").write_text("{}")
    assert training_done(out, None) == {"steps": 1250}


@pytest.mark.parametrize("files, expected", [
    ({"adapter_config.json", DONE_FILE, "last-checkpoint/adapter_config.json"}, None),
    # root adapter without the marker = the latest checkpoint of an unfinished run
    ({"adapter_config.json", "last-checkpoint/adapter_config.json"}, "last-checkpoint"),
])
def test_hub_root_adapter_is_final_only_with_marker(tmp_path, monkeypatch, files, expected):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda repo: sorted(files))
    got = hf_predict.resolve_adapter(str(tmp_path / "lora" / "adapter"), None, hub_repo="u/r")
    assert got == ("u/r", expected)


def test_results_table_puts_finetuned_first():
    runs = [{"run": "ollama-qwen3-8b-val", "set": "val", "n": 1000, "macro_f1": 0.7,
             "micro_f1": 0.8, "accuracy": 0.8, "ci": {"macro_f1": [0.68, 0.72]}},
            {"run": "hf-qwen3-8b-base-lora-val", "set": "val", "n": 1000, "macro_f1": 0.8,
             "micro_f1": 0.85, "accuracy": None, "ci": {}}]
    rows = results_table(runs).splitlines()[2:]
    assert "**hf-qwen3-8b-base-lora-val**" in rows[0] and rows[0].endswith("| – |")
    assert "0.700 [0.680–0.720]" in rows[1]
