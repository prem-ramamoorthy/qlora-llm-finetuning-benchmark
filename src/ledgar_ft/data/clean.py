"""Step 1b: remove exact duplicates, near-duplicates and train/eval leakage.

    python -m ledgar_ft.data.clean

For each official split (train, validation, test), in this order:
  1. exact duplicates: same hash of the normalized text. If the copies all carry the same
     label, the first is kept; if they disagree, the whole group is dropped (we can't tell
     which label is right) and logged to label_conflicts.jsonl.
  2. near-duplicates: MinHash LSH over word 5-grams; a clause whose estimated Jaccard with
     an already-kept clause is >= threshold is dropped (one kept per group). Removed
     near-duplicates whose label differs from the kept one are logged for label review.
  3. leakage (validation and test only): drop clauses that exactly or nearly match any
     clause of the raw train split.
  4. val/test overlap: drop validation clauses that exactly or nearly match a cleaned
     test clause. Test is the frozen benchmark, so the copy is removed from validation.

Raw rows need "text" and an integer "label"; "label_name" is filled from labels.json when
missing (the Hugging Face export has no label_name). Malformed rows stop the run with
the file and line number, so a new data drop can't slip through half-broken.

Writes to data/interim/:
  {train,validation,test}.jsonl   cleaned rows (id, text, label, label_name)
  dedup_stats.json                how many clauses each step removed, per split
  label_conflicts.jsonl           label disagreements found along the way
  label_review.csv                N random cleaned train clauses per label, to read by hand
"""
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict

from datasketch import LeanMinHash, MinHash, MinHashLSH

from ledgar_ft.config import load_config, resolve
from ledgar_ft.io import read_jsonl, write_jsonl

CANDIDATE_MARGIN = 0.1
_DIGITS = re.compile(r"\d+")
_PUNCT = re.compile(r"[^\w\s]")


def normalize(text: str) -> str:
    """Canonical form for matching only (the stored text is untouched): Unicode NFKC,
    lowercase, numbers and punctuation removed, whitespace collapsed. Section numbers,
    dates and amounts differ between otherwise identical boilerplate clauses."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _DIGITS.sub(" ", text)
    text = _PUNCT.sub(" ", text)
    return " ".join(text.split())


def text_hash(norm: str) -> str:
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def shingles(norm: str, k: int) -> set[bytes]:
    words = norm.split()
    if len(words) < k:
        return {norm.encode("utf-8")}
    return {" ".join(words[i : i + k]).encode("utf-8") for i in range(len(words) - k + 1)}


def minhashes(norms: list[str], k: int, num_perm: int) -> list[LeanMinHash]:
    sets = [shingles(n, k) for n in norms]
    return [LeanMinHash(m) for m in MinHash.bulk(sets, num_perm=num_perm)]


def candidate_lsh(threshold: float, num_perm: int) -> MinHashLSH:
    """LSH index used only to find candidates; every candidate is then checked with the
    MinHash Jaccard estimate against `threshold`. LSH banding misses a good share of pairs
    just above its own threshold, so the index is built CANDIDATE_MARGIN lower."""
    return MinHashLSH(threshold=max(0.5, threshold - CANDIDATE_MARGIN), num_perm=num_perm)


def drop_exact_duplicates(rows: list[dict], conflicts: list[dict], split: str):
    """Returns (kept_rows, n_duplicates_removed, n_conflict_rows_removed)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["hash"]].append(row)

    kept, dup_removed, conflict_removed = [], 0, 0
    seen = set()
    for row in rows:  # keep file order
        h = row["hash"]
        if h in seen:
            continue
        seen.add(h)
        group = groups[h]
        labels = {r["label_name"] for r in group}
        if len(labels) > 1:
            conflict_removed += len(group)
            conflicts.append({
                "split": split, "kind": "exact_duplicate_label_conflict",
                "ids": [r["id"] for r in group], "labels": sorted(labels),
                "text": group[0]["text"],
            })
            continue
        kept.append(row)
        dup_removed += len(group) - 1
    return kept, dup_removed, conflict_removed


def drop_near_duplicates(rows: list[dict], mhs: list[LeanMinHash], threshold: float,
                         num_perm: int, conflicts: list[dict], split: str):
    """Greedy, in file order: keep a clause unless it near-matches one already kept.
    Returns (kept_rows, kept_minhashes, n_removed, n_label_disagreements)."""
    lsh = candidate_lsh(threshold, num_perm)
    kept, kept_mhs, by_key = [], [], {}
    removed = disagreements = 0
    for row, mh in zip(rows, mhs):
        match = None
        for key in lsh.query(mh):
            if by_key[key][1].jaccard(mh) >= threshold:  # verify the LSH candidate
                match = by_key[key][0]
                break
        if match is None:
            lsh.insert(row["id"], mh)
            by_key[row["id"]] = (row, mh)
            kept.append(row)
            kept_mhs.append(mh)
            continue
        removed += 1
        if match["label_name"] != row["label_name"]:
            disagreements += 1
            conflicts.append({
                "split": split, "kind": "near_duplicate_label_disagreement",
                "kept_id": match["id"], "kept_label": match["label_name"],
                "removed_id": row["id"], "removed_label": row["label_name"],
                "kept_text": match["text"], "removed_text": row["text"],
            })
    return kept, kept_mhs, removed, disagreements


def drop_leakage(rows: list[dict], mhs: list[LeanMinHash], train_hashes: set[str],
                 train_lsh: MinHashLSH, train_mhs: dict[str, LeanMinHash], threshold: float):
    """Returns (kept_rows, kept_minhashes, n_exact_removed, n_near_removed)."""
    if len(rows) != len(mhs):
        raise ValueError(f"{len(rows)} rows but {len(mhs)} minhashes")
    kept, kept_mhs, exact, near = [], [], 0, 0
    for row, mh in zip(rows, mhs):
        if row["hash"] in train_hashes:
            exact += 1
        elif any(train_mhs[k].jaccard(mh) >= threshold for k in train_lsh.query(mh)):
            near += 1
        else:
            kept.append(row)
            kept_mhs.append(mh)
    return kept, kept_mhs, exact, near


def check_raw_row(row: dict, labels: list[str], where: str) -> None:
    """Fail fast on a malformed raw row; fill label_name if it is missing."""
    text, label = row.get("text"), row.get("label")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{where}: 'text' missing or empty")
    if isinstance(label, bool) or not isinstance(label, int) or not 0 <= label < len(labels):
        raise ValueError(f"{where}: 'label' must be an int in [0, {len(labels)}), got {label!r}")
    name = row.setdefault("label_name", labels[label])
    if name != labels[label]:
        raise ValueError(f"{where}: label {label} is {labels[label]!r} in labels.json "
                         f"but the row says {name!r}")


def write_label_review(rows: list[dict], per_label: int, seed: int, path) -> None:
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_label[row["label_name"]].append(row)
    rng = random.Random(seed)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label_name", "id", "text", "label_ok (y/n)", "note"])
        for label in sorted(by_label):
            group = by_label[label]
            for row in rng.sample(group, min(per_label, len(group))):
                writer.writerow([label, row["id"], row["text"], "", ""])


def main() -> None:
    cfg = load_config("data")
    raw_dir, out_dir = resolve(cfg["raw_dir"]), resolve(cfg["interim_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    nd = cfg["near_dup"]
    k, num_perm, threshold = nd["shingle_size"], nd["num_perm"], nd["threshold"]

    labels = json.loads((raw_dir / cfg["labels_file"]).read_text())
    stats: dict[str, dict] = {}
    conflicts: list[dict] = []

    # Load all splits; attach a stable id and the normalized-text hash.
    data = {}
    for split, filename in cfg["splits"].items():
        rows = read_jsonl(raw_dir / filename)
        if not rows:
            raise ValueError(f"{raw_dir / filename} is empty")
        for i, row in enumerate(rows):
            check_raw_row(row, labels, f"{filename} line {i + 1}")
            row["id"] = f"{split}-{i:05d}"
            row["norm"] = normalize(row["text"])
            row["hash"] = text_hash(row["norm"])
        data[split] = rows

    # Leakage index over the *raw* train split, so a val/test clause is caught even if
    # its train twin was itself removed as a near-duplicate.
    raw_train = data["train"]
    print(f"MinHash over raw train ({len(raw_train):,} clauses)...")
    raw_train_mhs = minhashes([r["norm"] for r in raw_train], k, num_perm)
    train_hashes = {r["hash"] for r in raw_train}
    train_lsh = candidate_lsh(threshold, num_perm)
    train_mh_by_id = {}
    with train_lsh.insertion_session() as session:
        for row, mh in zip(raw_train, raw_train_mhs):
            session.insert(row["id"], mh)
            train_mh_by_id[row["id"]] = mh

    cleaned, cleaned_mhs = {}, {}
    for split, rows in data.items():
        s = {"raw": len(rows)}
        rows, s["exact_duplicates_removed"], s["exact_label_conflicts_removed"] = (
            drop_exact_duplicates(rows, conflicts, split))

        if split == "train":
            pos = {r["id"]: i for i, r in enumerate(raw_train)}
            mhs = [raw_train_mhs[pos[r["id"]]] for r in rows]
        else:
            mhs = minhashes([r["norm"] for r in rows], k, num_perm)
        rows, mhs, s["near_duplicates_removed"], s["near_dup_label_disagreements"] = (
            drop_near_duplicates(rows, mhs, threshold, num_perm, conflicts, split))

        if split != "train":
            rows, mhs, s["leakage_exact_removed"], s["leakage_near_removed"] = drop_leakage(
                rows, mhs, train_hashes, train_lsh, train_mh_by_id, threshold)

        stats[split] = s
        cleaned[split], cleaned_mhs[split] = rows, mhs

    # Validation vs test: model selection on val must not see test clauses.
    if "validation" in cleaned and "test" in cleaned:
        test_lsh = candidate_lsh(threshold, num_perm)
        test_mh_by_id = {}
        with test_lsh.insertion_session() as session:
            for row, mh in zip(cleaned["test"], cleaned_mhs["test"]):
                session.insert(row["id"], mh)
                test_mh_by_id[row["id"]] = mh
        s = stats["validation"]
        (cleaned["validation"], cleaned_mhs["validation"], s["test_overlap_exact_removed"],
         s["test_overlap_near_removed"]) = drop_leakage(
            cleaned["validation"], cleaned_mhs["validation"],
            {r["hash"] for r in cleaned["test"]}, test_lsh, test_mh_by_id, threshold)

    for split, rows in cleaned.items():
        s = stats[split]
        s["kept"] = len(rows)
        s["removed_total"] = s["raw"] - s["kept"]
        s["labels_present"] = len({r["label_name"] for r in rows})
        write_jsonl(
            ({key: r[key] for key in ("id", "text", "label", "label_name")} for r in rows),
            out_dir / f"{split}.jsonl")

    stats["_settings"] = {"normalize": "NFKC, lowercase, drop digits and punctuation, "
                          "collapse whitespace", "shingle_size": k, "num_perm": num_perm,
                          "jaccard_threshold": threshold}
    (out_dir / "dedup_stats.json").write_text(json.dumps(stats, indent=2))
    write_jsonl(conflicts, out_dir / "label_conflicts.jsonl")
    write_label_review(cleaned["train"], cfg["label_review_per_label"], cfg["seed"],
                       out_dir / "label_review.csv")
    print_stats(stats)


def print_stats(stats: dict) -> None:
    keys = ["raw", "exact_duplicates_removed", "exact_label_conflicts_removed",
            "near_duplicates_removed", "leakage_exact_removed", "leakage_near_removed",
            "test_overlap_exact_removed", "test_overlap_near_removed", "kept",
            "near_dup_label_disagreements", "labels_present"]
    splits = [s for s in stats if not s.startswith("_")]
    print(f"\n| step | {' | '.join(splits)} |")
    print(f"|---|{'---:|' * len(splits)}")
    for key in keys:
        print(f"| {key} | " + " | ".join(f"{stats[s].get(key, '-'):,}"
                                        if isinstance(stats[s].get(key), int) else "-"
                                        for s in splits) + " |")


if __name__ == "__main__":
    main()
