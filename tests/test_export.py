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


def test_publish_cards_only_needs_no_gguf_and_can_make_repos_public(monkeypatch, tmp_path):
    """--cards-only refreshes both cards and the results without a local GGUF; --public
    flips both repos. Nothing reaches the Hub: HfApi is a fake."""
    import huggingface_hub

    import ledgar_ft.hub
    import ledgar_ft.train.lora
    from ledgar_ft.export import publish

    calls = []

    class FakeApi:
        def file_exists(self, repo, path):
            return True

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, **kw):
            calls.append(("file", repo_id, path_in_repo))

        def upload_folder(self, folder_path, path_in_repo, repo_id, **kw):
            calls.append(("folder", repo_id, path_in_repo))

        def update_repo_settings(self, repo, private):
            calls.append(("private", repo, private))

    real_resolve = publish.resolve
    monkeypatch.setattr(publish, "resolve", lambda p: tmp_path / "card.md"
                        if "model_card" in str(p) else real_resolve(p))
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(ledgar_ft.hub, "ensure_writable", lambda repo: None)
    monkeypatch.setattr(ledgar_ft.train.lora, "hub_repo", lambda cfg: "u/ledgar-qwen3-8b-lora")
    monkeypatch.setenv("HF_TOKEN", "hf_fake")

    assert publish.main(["--repo", "u/gguf", "--cards-only", "--public"]) == 0
    assert ("file", "u/gguf", "README.md") in calls
    assert ("file", "u/ledgar-qwen3-8b-lora", "README.md") in calls
    assert not any(c[0] == "file" and c[2].endswith(".gguf") for c in calls)
    assert ("private", "u/gguf", False) in calls
    assert ("private", "u/ledgar-qwen3-8b-lora", False) in calls
    assert "u/ledgar-qwen3-8b-lora" in (tmp_path / "card.md").read_text()
