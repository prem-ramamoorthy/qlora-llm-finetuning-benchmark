"""Download the LEDGAR subset of LexGLUE into data/raw (already committed; only needed to
refresh it). Needs `pip install datasets`.

    python -m ledgar_ft.data.download

Writes data/raw/ledgar_{train,validation,test}.jsonl (one {"text", "label", "label_name"}
per line) and data/raw/labels.json (the 100 label names, index = label id).
"""
import json
import sys

from ledgar_ft.config import load_config, resolve


def main(argv: list[str] | None = None) -> int:
    from datasets import load_dataset

    raw = resolve(load_config("data")["raw_dir"])
    raw.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("coastalcph/lex_glue", "ledgar")
    names = ds["train"].features["label"].names
    (raw / "labels.json").write_text(json.dumps(names, indent=2, ensure_ascii=False),
                                     encoding="utf-8")
    for split, d in ds.items():
        with open(raw / f"ledgar_{split}.jsonl", "w", encoding="utf-8") as f:
            for row in d:
                row = dict(row)
                row["label_name"] = names[row["label"]]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{split}: {d.num_rows:,} rows")
    print(f"labels: {len(names)} -> {raw}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
