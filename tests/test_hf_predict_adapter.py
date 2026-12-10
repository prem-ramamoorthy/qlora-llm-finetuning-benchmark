"""hf_predict finds the adapter when outputs/lora/adapter is missing (a new Kaggle session)."""
import json

import pytest

from ledgar_ft.eval.hf_predict import is_local_path, resolve_adapter


def adapter_dir(path):
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
    return path


def test_hub_repo_id_passes_through():
    assert not is_local_path("someone/ledgar-qwen3-8b-lora")
    assert resolve_adapter("someone/repo", "last-checkpoint") == ("someone/repo", "last-checkpoint")


def test_local_adapter_is_used(tmp_path):
    a = adapter_dir(tmp_path / "lora" / "adapter")
    assert resolve_adapter(str(a), None) == (str(a), None)


def test_falls_back_to_newest_local_checkpoint(tmp_path):
    for step in (50, 100, 400):
        adapter_dir(tmp_path / "lora" / f"checkpoint-{step}")
    got, sub = resolve_adapter(str(tmp_path / "lora" / "adapter"), None, hub_repo="")
    assert got == str(tmp_path / "lora" / "checkpoint-400") and sub is None


def test_missing_everywhere_stops_with_a_clear_message(tmp_path):
    with pytest.raises(SystemExit) as e:
        resolve_adapter(str(tmp_path / "lora" / "adapter"), None, hub_repo="")
    assert "HF_TOKEN" in str(e.value)
