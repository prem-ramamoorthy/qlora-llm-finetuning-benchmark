"""Step 1d: turn processed rows into chat-format JSONL (system, user, assistant).

    python -m ledgar_ft.data.format

Each line: {"id", "label", "messages": [system, user, assistant]} built with
ledgar_ft.prompts. The ChatML rendering (Qwen3 chat template) and the answer-only loss
mask are applied at training time by ledgar_ft.train.tokenization, so this file stays
model-agnostic and readable.

Writes data/processed/{train,val,test,official_test}_chat.jsonl.
"""
from ledgar_ft.config import load_config, resolve
from ledgar_ft.io import read_jsonl, write_jsonl
from ledgar_ft.labels import load_labels
from ledgar_ft.prompts import build_messages


def to_chat(row: dict, labels: list[str]) -> dict:
    return {
        "id": row["id"],
        "label": row["label_name"],
        "messages": build_messages(row["text"], labels, answer=row["label_name"]),
    }


def main() -> None:
    cfg = load_config("data")
    processed = resolve(cfg["processed_dir"])
    labels = load_labels(processed / "labels.json")
    for name in ("train", "val", "test", "official_test"):
        rows = read_jsonl(processed / f"{name}.jsonl")
        n = write_jsonl((to_chat(r, labels) for r in rows), processed / f"{name}_chat.jsonl")
        print(f"{name}_chat.jsonl: {n:,} records")


if __name__ == "__main__":
    main()
