"""Download the LEDGAR subset of LexGLUE for offline use.

Writes:
  data/raw/ledgar_hf/                 (DatasetDict.save_to_disk)
  data/raw/ledgar_{split}.jsonl       one JSON object per row: {"text", "label", "label_name"}
  data/raw/labels.json                list of the 100 label names, index = label id
"""

import json
from pathlib import Path

from datasets import load_dataset

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("coastalcph/lex_glue", "ledgar")
    ds.save_to_disk(str(RAW_DIR / "ledgar_hf"))

    label_names = ds["train"].features["label"].names
    with open(RAW_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(label_names, f, indent=2, ensure_ascii=False)

    for split, d in ds.items():
        with open(RAW_DIR / f"ledgar_{split}.jsonl", "w", encoding="utf-8") as f:
            for row in d:
                row = dict(row)
                row["label_name"] = label_names[row["label"]]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"labels: {len(label_names)}")
    for split, d in ds.items():
        print(f"{split}: {d.num_rows:,} rows")


if __name__ == "__main__":
    main()
