"""Day 3 label review: pick the clauses worth a human look, then apply the decisions.

    python -m ledgar_ft.data.review            # write the review sheet (after the pipeline)
    python -m ledgar_ft.data.review --status   # how far the review is, and any bad rows

The sheet (data/review/label_review.csv, committed) lists ~300-400 clauses from the
processed train/val/test sets, chosen where label errors hurt most:
  - rare: the clause types with the fewest cleaned train clauses (each one weighs 1/100
    of macro-F1 however few clauses it has); test and val clauses first.
  - confused: clauses that a TF-IDF + linear SVM classifier puts in another type, for the
    type pairs it mixes up most (out-of-fold predictions on train, a train-fit model on
    val/test). Its guess is in `suggestion`; it is a hint, not the answer.

Reviewers fill three columns per row:
  decision   keep | fix | drop   (blank = not reviewed yet)
  new_label  for fix: the correct clause type, spelled as in labels.json
  note       why (required for fix and drop: it is the change log)

split.py applies the decisions after sampling, so the samples don't shift: fix relabels
the clause, drop removes it. Every applied change is written to
data/processed/label_changes.jsonl. The official LexGLUE test file is never changed.
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict

from ledgar_ft.config import load_config, resolve
from ledgar_ft.io import read_jsonl

SETS = ("test", "val", "train")          # order = priority when filling a quota
COLUMNS = ["n", "id", "set", "label", "suggestion", "why", "text",
           "decision", "new_label", "note"]
DECISIONS = {"", "keep", "fix", "drop"}


# ---------------------------------------------------------------- reading decisions

def read_sheet(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_decisions(sheet: list[dict], labels: list[str]) -> list[str]:
    """Problems that would make applying the sheet ambiguous; empty if none."""
    problems, seen = [], set()
    for r in sheet:
        where = f"row {r.get('n')} ({r.get('id')})"
        decision = (r.get("decision") or "").strip().lower()
        new_label, note = (r.get("new_label") or "").strip(), (r.get("note") or "").strip()
        if r["id"] in seen:
            problems.append(f"{where}: id listed twice")
        seen.add(r["id"])
        if decision not in DECISIONS:
            problems.append(f"{where}: decision {decision!r} is not keep, fix or drop")
        if decision == "fix":
            if new_label not in labels:
                problems.append(f"{where}: new_label {new_label!r} is not in labels.json")
            elif new_label == r["label"]:
                problems.append(f"{where}: fix to the same label {new_label!r}")
        elif new_label:
            problems.append(f"{where}: new_label given but decision is {decision or 'blank'!r}")
        if decision in ("fix", "drop") and not note:
            problems.append(f"{where}: {decision} needs a note (it is the change log)")
    return problems


def decisions(cfg: dict, labels: list[str]) -> dict[str, dict]:
    """id -> {decision, new_label, note, label} for reviewed fix/drop rows. Raises on a
    malformed sheet; no sheet means no changes."""
    path = resolve(cfg["review"]["sheet"])
    if not path.exists():
        return {}
    sheet = read_sheet(path)
    problems = check_decisions(sheet, labels)
    if problems:
        raise ValueError(f"{path}: fix these rows first:\n  " + "\n  ".join(problems))
    return {r["id"]: {"decision": r["decision"].strip().lower(),
                      "new_label": r["new_label"].strip() or None,
                      "note": r["note"].strip(), "label": r["label"]}
            for r in sheet if r["decision"].strip().lower() in ("fix", "drop")}


def apply_decisions(rows: list[dict], name: str, changes: dict[str, dict],
                    labels: list[str], log: list[dict]) -> list[dict]:
    """Relabel or drop the rows of one set; append what was done to log."""
    out = []
    for row in rows:
        change = changes.get(row["id"])
        if change is None:
            out.append(row)
            continue
        if change["label"] != row["label_name"]:
            raise ValueError(f"{row['id']}: the sheet says {change['label']!r} but the data "
                             f"says {row['label_name']!r}; was the sheet made from other data?")
        log.append({"id": row["id"], "set": name, "decision": change["decision"],
                    "old_label": row["label_name"], "new_label": change["new_label"],
                    "note": change["note"]})
        if change["decision"] == "fix":
            out.append({**row, "label": labels.index(change["new_label"]),
                        "label_name": change["new_label"]})
    return out


# ---------------------------------------------------------------- choosing clauses

def confusions(rows: dict[str, list[dict]], seed: int) -> dict[str, str]:
    """id -> label a TF-IDF + linear SVM predicts. Train: 5-fold out-of-fold; val and
    test: a model fit on all of train."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC

    def model():
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                             LinearSVC(C=0.5, random_state=seed))

    train = rows["train"]
    x, y = [r["text"] for r in train], [r["label_name"] for r in train]
    pred = dict(zip((r["id"] for r in train), cross_val_predict(model(), x, y, cv=5)))
    fitted = model().fit(x, y)
    for name in ("val", "test"):
        pred.update(zip((r["id"] for r in rows[name]),
                        fitted.predict([r["text"] for r in rows[name]])))
    return pred


def select(rows: dict[str, list[dict]], pool_counts: Counter, pred: dict[str, str],
           rcfg: dict) -> list[dict]:
    picked: dict[str, dict] = {}

    def take(candidates: list[tuple[str, dict]], k: int, why: str) -> None:
        for name, r in candidates[:k]:
            entry = picked.setdefault(r["id"], {"set": name, "row": r, "why": []})
            entry["why"].append(why)

    by_label = defaultdict(list)
    for name in SETS:
        for r in rows[name]:
            by_label[r["label_name"]].append((name, r))
    rare = sorted(pool_counts, key=lambda lb: (pool_counts[lb], lb))[: rcfg["rare_labels"]]
    for label in rare:
        take(by_label[label], rcfg["per_rare_label"],
             f"rare ({pool_counts[label]} cleaned train clauses)")

    pairs, wrong = Counter(), defaultdict(list)
    for name in SETS:
        for r in rows[name]:
            p = pred[r["id"]]
            if p != r["label_name"]:
                key = tuple(sorted((r["label_name"], p)))
                pairs[key] += 1
                wrong[key].append((name, r))
    for (a, b), n in pairs.most_common(rcfg["confused_pairs"]):
        take(wrong[(a, b)], rcfg["per_pair"], f"confused: {a} <-> {b} ({n} mix-ups)")

    order = {name: i for i, name in enumerate(SETS)}
    entries = sorted(picked.values(), key=lambda e: (order[e["set"]], e["row"]["label_name"],
                                                     e["row"]["id"]))
    return [{"n": i, "id": e["row"]["id"], "set": e["set"], "label": e["row"]["label_name"],
             "suggestion": pred[e["row"]["id"]] if pred[e["row"]["id"]] != e["row"]["label_name"]
             else "", "why": "; ".join(e["why"]), "text": e["row"]["text"],
             "decision": "", "new_label": "", "note": ""}
            for i, e in enumerate(entries, 1)]


def status(cfg: dict, labels: list[str]) -> int:
    path = resolve(cfg["review"]["sheet"])
    sheet = read_sheet(path)
    counts = Counter((r.get("decision") or "").strip().lower() or "not reviewed" for r in sheet)
    print(f"{path}: {len(sheet)} rows | " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    problems = check_decisions(sheet, labels)
    for p in problems:
        print(f"  {p}")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--status", action="store_true", help="summarise the filled-in sheet")
    ap.add_argument("--force", action="store_true",
                    help="overwrite a sheet that already has decisions")
    args = ap.parse_args(argv)
    cfg = load_config("data")
    processed = resolve(cfg["processed_dir"])
    labels = json.loads((processed / "labels.json").read_text())
    if args.status:
        return status(cfg, labels)

    path = resolve(cfg["review"]["sheet"])
    if path.exists() and any((r.get("decision") or "").strip() for r in read_sheet(path)):
        if not args.force:
            sys.exit(f"{path} already has decisions; --force overwrites them")
    rows = {name: read_jsonl(processed / f"{name}.jsonl") for name in SETS}
    applied = processed / "label_changes.jsonl"
    if applied.exists() and applied.stat().st_size and not args.force:
        sys.exit(f"{applied} is not empty: the processed data already has review "
                 "decisions applied, so a new selection would pick from changed data")
    pool = Counter(r["label_name"] for r in read_jsonl(resolve(cfg["interim_dir"]) / "train.jsonl"))
    print("training the TF-IDF classifier (5-fold on train)...")
    pred = confusions(rows, cfg["seed"])
    for name in SETS:
        acc = sum(pred[r["id"]] == r["label_name"] for r in rows[name]) / len(rows[name])
        print(f"  {name}: TF-IDF agrees with the label on {acc:.1%}")
    sheet = select(rows, pool, pred, cfg["review"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(sheet)
    by_set = Counter(r["set"] for r in sheet)
    print(f"wrote {path}: {len(sheet)} clauses ({', '.join(f'{k} {v}' for k, v in by_set.items())}), "
          f"{sum(1 for r in sheet if r['suggestion'])} with a different TF-IDF guess")
    return 0


if __name__ == "__main__":
    sys.exit(main())
