"""Step 1c: sample the train / val / test sets from the cleaned splits.

    python -m ledgar_ft.data.split

train <- cleaned official train, val <- cleaned official validation,
test  <- cleaned official test. Each sample is stratified by label (proportional to the
cleaned split) with a floor of min_per_label so rare clause types are present; that
matters for macro-F1. The test set is fixed from here on.

Writes data/processed/{train,val,test}.jsonl, labels.json and split_stats.json.
"""
import json
import random
from collections import Counter, defaultdict

from ledgar_ft.config import load_config, resolve
from ledgar_ft.io import read_jsonl, write_jsonl

SOURCES = {"train": "train", "val": "validation", "test": "test"}


def allocate(counts: dict[str, int], n: int, min_per_label: int) -> dict[str, int]:
    """How many rows to take per label: a floor of min_per_label (or all, if fewer),
    the rest proportional to what is left, rounded by largest remainder."""
    total = sum(counts.values())
    if n >= total:
        return dict(counts)
    alloc = {label: min(c, min_per_label) for label, c in counts.items()}
    remaining = n - sum(alloc.values())
    if remaining < 0:
        raise ValueError(f"n={n} is smaller than the per-label floor ({sum(alloc.values())})")
    spare = {label: counts[label] - alloc[label] for label in counts}
    spare_total = sum(spare.values())
    quotas = {label: remaining * s / spare_total for label, s in spare.items()}
    for label, q in quotas.items():
        alloc[label] += int(q)
    leftover = n - sum(alloc.values())
    by_remainder = sorted(quotas, key=lambda lb: quotas[lb] - int(quotas[lb]), reverse=True)
    for label in by_remainder:
        if leftover == 0:
            break
        if alloc[label] < counts[label]:
            alloc[label] += 1
            leftover -= 1
    return alloc


def stratified_sample(rows: list[dict], n: int, min_per_label: int, seed: int) -> list[dict]:
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_label[row["label_name"]].append(row)
    alloc = allocate({lb: len(g) for lb, g in by_label.items()}, n, min_per_label)
    rng = random.Random(seed)
    sample = []
    for label in sorted(by_label):
        sample.extend(rng.sample(by_label[label], alloc[label]))
    rng.shuffle(sample)
    return sample


def main() -> None:
    cfg = load_config("data")
    interim, out = resolve(cfg["interim_dir"]), resolve(cfg["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    labels = json.loads((resolve(cfg["raw_dir"]) / cfg["labels_file"]).read_text())

    stats = {}
    for name, source in SOURCES.items():
        rows = read_jsonl(interim / f"{source}.jsonl")
        spec = cfg["sample"][name]
        sample = stratified_sample(rows, spec["n"], spec["min_per_label"], cfg["seed"])
        write_jsonl(sample, out / f"{name}.jsonl")
        counts = Counter(r["label_name"] for r in sample)
        stats[name] = {
            "source": source, "pool": len(rows), "sampled": len(sample),
            "labels_present": len(counts),
            "labels_missing": sorted(set(labels) - set(counts)),
            "min_per_label": min(counts.values()), "max_per_label": max(counts.values()),
            "per_label": dict(sorted(counts.items())),
        }
        print(f"{name}: {len(sample):,} of {len(rows):,} | labels {len(counts)}/{len(labels)}"
              f" | per label {min(counts.values())}-{max(counts.values())}")

    (out / "labels.json").write_text(json.dumps(labels, indent=2))
    (out / "split_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
