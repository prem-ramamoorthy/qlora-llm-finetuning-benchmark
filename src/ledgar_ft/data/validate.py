"""Step 1e: check the processed data before anything trains or evaluates on it.

    python -m ledgar_ft.data.validate [--tokenizer auto|on|off]

Runs on data/processed/ after format. Exit code 1 if any ERROR is found, so the pipeline
(and the Kaggle bootstrap) stops instead of training on broken data.

ERROR (would corrupt training or the benchmark):
  - a row or chat record with missing fields, an unknown label, or label id != label name
  - duplicate ids; chat file out of step with its rows file
  - chat record that differs from what prompts.py builds (roles, system, user, answer)
  - Qwen control text in a clause (<|im_end|>, <think>, ...), which breaks the template
  - exact duplicates within a set, or the same clause in two sets
  - near-duplicates (Jaccard >= near_dup.threshold) within a set or across sets
  - processed labels.json differs from data/raw
  - tokenizer (when run): template mismatch, answer cut, or a row over max_seq_length
  - official_test (the LexGLUE test split, kept as published): missing, wrong row count,
    or the same row/chat errors as above. It is exempt from the duplicate and coverage
    checks: it overlaps our test set and train by design.
WARNING (reported; the run goes on):
  - near-duplicates across sets between validate.review_threshold and near_dup.threshold
  - label missing from a set, or under its min_per_label floor; set smaller than asked
  - control/format characters, U+FFFD or mojibake, very short clauses
  - too many rows truncated to max_seq_length; tokenizer checks skipped

Writes data/processed/data_report.json (counts, examples, length stats, and the
near-duplicate pairs whose labels disagree, for label review).
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from datasketch import LeanMinHash, MinHash, MinHashLSH

from ledgar_ft.config import load_config, resolve
from ledgar_ft.data.clean import normalize, shingles, text_hash
from ledgar_ft.io import read_jsonl
from ledgar_ft.prompts import system_prompt, user_prompt

SETS = ("train", "val", "test")
CONTROL_TEXT = re.compile(r"<\|[a-z_]+\|>|</?think>|</?tool_call>|</?tool_response>")
MOJIBAKE = re.compile(r"Ã.|â€")
MAX_EXAMPLES = 5
REPORT_NAME = "data_report.json"


class Report:
    def __init__(self):
        self.errors: dict[str, dict] = {}
        self.warnings: dict[str, dict] = {}
        self.stats: dict = {}

    def _add(self, bucket: dict, check: str, example) -> None:
        entry = bucket.setdefault(check, {"count": 0, "examples": []})
        entry["count"] += 1
        if len(entry["examples"]) < MAX_EXAMPLES:
            entry["examples"].append(example)

    def error(self, check: str, example) -> None:
        self._add(self.errors, check, example)

    def warn(self, check: str, example) -> None:
        self._add(self.warnings, check, example)

    def to_dict(self) -> dict:
        return {"status": "failed" if self.errors else "ok", "errors": self.errors,
                "warnings": self.warnings, "stats": self.stats}


# ---------------------------------------------------------------- rows and chat records

def check_rows(name: str, rows: list[dict], labels: list[str], min_words: int, rep: Report):
    ids = Counter(r.get("id") for r in rows)
    for i, n in ids.items():
        if n > 1:
            rep.error("duplicate_id", f"{name}:{i}")
    for r in rows:
        where = f"{name}:{r.get('id')}"
        text, label, label_name = r.get("text"), r.get("label"), r.get("label_name")
        if not isinstance(r.get("id"), str):
            rep.error("missing_id", where)
        if not isinstance(text, str) or not text.strip():
            rep.error("empty_text", where)
            continue
        if not isinstance(label, int) or not 0 <= label < len(labels):
            rep.error("bad_label_id", f"{where}: {label!r}")
        elif labels[label] != label_name:
            rep.error("label_id_name_mismatch", f"{where}: {label} vs {label_name!r}")
        if m := CONTROL_TEXT.search(text):
            rep.error("control_text_in_clause", f"{where}: {m.group()}")
        if "�" in text or MOJIBAKE.search(text):
            rep.warn("broken_encoding", where)
        odd = sorted({f"U+{ord(c):04X}" for c in text
                      if unicodedata.category(c) in ("Cc", "Cf") and c not in "\n\t"})
        if odd:
            rep.warn("control_or_format_chars", f"{where}: {odd}")
        if len(text.split()) < min_words:
            rep.warn("very_short_clause", f"{where}: {text[:80]!r}")


def check_chat(name: str, rows: list[dict], chat: list[dict], labels: list[str],
               rep: Report) -> None:
    if [c.get("id") for c in chat] != [r.get("id") for r in rows]:
        rep.error("chat_out_of_step_with_rows", f"{name}: {len(chat)} chat vs {len(rows)} rows")
        return
    expected_system = system_prompt(labels)
    for r, c in zip(rows, chat):
        where = f"{name}_chat:{c['id']}"
        msgs = c.get("messages") or []
        if [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
            rep.error("chat_roles", where)
            continue
        if msgs[0]["content"] != expected_system:
            rep.error("system_prompt_differs_from_prompts_py", where)
        if msgs[1]["content"] != user_prompt(r.get("text") or ""):
            rep.error("user_prompt_differs_from_prompts_py", where)
        if msgs[2]["content"] != r.get("label_name") or c.get("label") != r.get("label_name"):
            rep.error("answer_differs_from_label", where)


def check_coverage(name: str, rows: list[dict], labels: list[str], spec: dict,
                   rep: Report) -> None:
    counts = Counter(r.get("label_name") for r in rows)
    if len(rows) < spec["n"]:
        rep.warn("set_smaller_than_requested", f"{name}: {len(rows)} < {spec['n']}")
    for label in labels:
        if counts[label] == 0:
            rep.warn("label_missing_from_set", f"{name}: {label}")
        elif counts[label] < spec["min_per_label"]:
            rep.warn("label_below_floor",
                     f"{name}: {label} has {counts[label]} < {spec['min_per_label']}")
    rep.stats.setdefault("sets", {})[name] = {
        "rows": len(rows), "labels_present": len(counts),
        "min_per_label": min(counts.values(), default=0),
        "max_per_label": max(counts.values(), default=0)}


# ---------------------------------------------------------------- duplicates

def check_duplicates(rows: dict[str, list[dict]], cfg: dict, rep: Report) -> None:
    nd, review = cfg["near_dup"], cfg["validate"]["review_threshold"]
    k, num_perm, hard = nd["shingle_size"], nd["num_perm"], nd["threshold"]

    # exact, on the same normalized text clean.py uses
    where_seen: dict[str, str] = {}
    hashes: dict[int, str] = {}  # id(row) -> hash, so exact pairs aren't reported twice
    for name in SETS:
        for r in rows[name]:
            h = hashes[id(r)] = text_hash(normalize(r["text"]))
            if h in where_seen:
                other = where_seen[h]
                check = ("exact_duplicate_within_set" if other.split(":")[0] == name
                         else "exact_duplicate_across_sets")
                rep.error(check, f"{other} == {name}:{r['id']}")
            else:
                where_seen[h] = f"{name}:{r['id']}"

    # near, MinHash LSH at the lower (review) threshold, every candidate verified
    keys, mhs, lsh = [], [], MinHashLSH(threshold=review, num_perm=num_perm)
    for name in SETS:
        norms = [normalize(r["text"]) for r in rows[name]]
        for r, m in zip(rows[name],
                        MinHash.bulk([shingles(n, k) for n in norms], num_perm=num_perm)):
            lean = LeanMinHash(m)
            lsh.insert(len(keys), lean)
            keys.append((name, r))
            mhs.append(lean)
    pair_counts, disagreements = Counter(), []
    for i, mh in enumerate(mhs):
        for j in lsh.query(mh):
            if j <= i:
                continue
            (a, ra), (b, rb) = keys[i], keys[j]
            jac = mhs[j].jaccard(mh)
            if jac < review or hashes[id(ra)] == hashes[id(rb)]:
                continue
            scope = f"{a} (within)" if a == b else f"{a}&{b}"
            pair = f"{a}:{ra['id']} ~ {b}:{rb['id']} (J={jac:.3f})"
            if jac >= hard:
                rep.error("near_duplicate_within_set" if a == b
                          else "near_duplicate_across_sets", pair)
            elif a != b:
                rep.warn(f"similar_clause_across_sets (J {review}-{hard})", pair)
            pair_counts[scope] += 1
            if ra["label_name"] != rb["label_name"]:
                disagreements.append({"a": f"{a}:{ra['id']}", "a_label": ra["label_name"],
                                      "b": f"{b}:{rb['id']}", "b_label": rb["label_name"],
                                      "jaccard": round(jac, 3), "text": ra["text"][:200]})
    rep.stats["similar_pairs_at_or_above_review_threshold"] = dict(pair_counts)
    rep.stats["similar_pairs_with_different_labels"] = disagreements


# ---------------------------------------------------------------- tokenizer

def check_tokens(chat: dict[str, list[dict]], labels: list[str], model: str,
                 max_len: int, max_truncated_frac: float, rep: Report) -> None:
    from transformers import AutoTokenizer

    from ledgar_ft.train.tokenization import IM_END, check_template, encode

    tok = AutoTokenizer.from_pretrained(model)
    first = next(iter(chat.values()))[0]["messages"]
    try:
        check_template(tok, first)
    except AssertionError as e:
        rep.error("chat_template_mismatch", str(e)[:300])
        return
    # every label must tokenize the same way alone (training) and after the prompt (inference)
    for label in labels:
        msgs = first[:2] + [{"role": "assistant", "content": label}]
        ids = encode(tok, msgs, 10**6)["input_ids"]
        joint = tok(tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False),
                    add_special_tokens=False)["input_ids"]
        if joint[:len(ids)] != ids:
            rep.error("label_tokenizes_differently_in_context", label)

    stats = {}
    for name, records in chat.items():
        lengths, truncated = [], 0
        for c in records:
            full = encode(tok, c["messages"], 10**6)
            lengths.append(len(full["input_ids"]))
            e = full if len(full["input_ids"]) <= max_len else encode(tok, c["messages"], max_len)
            truncated += e["truncated"]
            answer = tok.decode([t for t, lab in zip(e["input_ids"], e["labels"]) if lab != -100])
            if len(e["input_ids"]) > max_len:
                rep.error("row_longer_than_max_seq_length", f"{name}:{c['id']}")
            if answer != c["label"] + IM_END:
                rep.error("answer_tokens_wrong", f"{name}:{c['id']}: {answer!r}")
        lengths.sort()
        frac = truncated / len(records)
        stats[name] = {"median": lengths[len(lengths) // 2],
                       "p99": lengths[min(len(lengths) - 1, int(0.99 * len(lengths)))],
                       "max": lengths[-1], "truncated": truncated,
                       "truncated_frac": round(frac, 4)}
        if frac > max_truncated_frac:
            rep.warn("many_rows_truncated", f"{name}: {frac:.1%} > {max_truncated_frac:.0%}")
    rep.stats["tokens"] = {"tokenizer": model, "max_seq_length": max_len, **stats}


# ---------------------------------------------------------------- main

def validate(tokenizer_mode: str = "auto") -> Report:
    cfg = load_config("data")
    processed = resolve(cfg["processed_dir"])
    vcfg = cfg["validate"]
    rep = Report()

    raw_labels = json.loads((resolve(cfg["raw_dir"]) / cfg["labels_file"]).read_text())
    labels = json.loads((processed / "labels.json").read_text())
    if labels != raw_labels:
        rep.error("labels_json_differs_from_raw", str(processed / "labels.json"))
    if len(set(labels)) != len(labels):
        rep.error("duplicate_label_names", [lb for lb, n in Counter(labels).items() if n > 1])

    rows = {s: read_jsonl(processed / f"{s}.jsonl") for s in SETS}
    chat = {s: read_jsonl(processed / f"{s}_chat.jsonl") for s in SETS}
    for name in SETS:
        if not rows[name]:
            rep.error("empty_set", name)
            continue
        check_rows(name, rows[name], labels, vcfg["min_words"], rep)
        check_chat(name, rows[name], chat[name], labels, rep)
        check_coverage(name, rows[name], labels, cfg["sample"][name], rep)
    official = processed / "official_test.jsonl"
    if not official.exists():
        rep.error("official_test_missing", str(official))
    else:
        o_rows = read_jsonl(official)
        n_raw = sum(1 for line in open(resolve(cfg["raw_dir"]) / cfg["official_test"],
                                       encoding="utf-8") if line.strip())
        if len(o_rows) != n_raw:
            rep.error("official_test_row_count", f"{len(o_rows)} rows, raw split has {n_raw}")
        check_rows("official_test", o_rows, labels, vcfg["min_words"], rep)
        check_chat("official_test", o_rows, read_jsonl(processed / "official_test_chat.jsonl"),
                   labels, rep)
        rep.stats.setdefault("sets", {})["official_test"] = {
            "rows": len(o_rows), "labels_present": len({r["label_name"] for r in o_rows}),
            "min_per_label": min(Counter(r["label_name"] for r in o_rows).values()),
            "max_per_label": max(Counter(r["label_name"] for r in o_rows).values())}
    if rep.errors:  # structure is broken; the deeper checks would only add noise
        return rep

    check_duplicates(rows, cfg, rep)

    if tokenizer_mode != "off":
        try:
            import transformers  # noqa: F401
        except ImportError:
            if tokenizer_mode == "on":
                rep.error("tokenizer_checks_unavailable", "transformers is not installed")
            else:
                rep.warn("tokenizer_checks_skipped",
                         "transformers not installed (pip install -e '.[train]' to run them)")
            return rep
        max_len = load_config("train")["max_seq_length"]
        check_tokens(chat, labels, vcfg["tokenizer"], max_len, vcfg["max_truncated_frac"], rep)
    return rep


def print_report(rep: Report) -> None:
    for title, bucket in (("ERRORS", rep.errors), ("WARNINGS", rep.warnings)):
        print(f"\n{title}: {sum(e['count'] for e in bucket.values()) if bucket else 'none'}")
        for check, entry in sorted(bucket.items()):
            print(f"  {check}: {entry['count']}")
            for ex in entry["examples"][:3]:
                print(f"      {ex}")
    for name, s in rep.stats.get("sets", {}).items():
        print(f"{name}: {s['rows']:,} rows, {s['labels_present']} labels, "
              f"{s['min_per_label']}-{s['max_per_label']} per label")
    if "tokens" in rep.stats:
        t = rep.stats["tokens"]
        for name in SETS:
            s = t[name]
            print(f"{name} tokens: median {s['median']}, p99 {s['p99']}, max {s['max']}, "
                  f"truncated to {t['max_seq_length']}: {s['truncated']}")
    n_dis = len(rep.stats.get("similar_pairs_with_different_labels", []))
    if n_dis:
        print(f"similar clauses with different labels: {n_dis} (listed in data_report.json)")
    print(f"\nvalidate: {'FAILED' if rep.errors else 'OK'}")


def report_problem(processed_dir, data_files=()) -> str | None:
    """Why the data in processed_dir must not be trained on, or None if it passed
    validation. data_files changed after the report was written make it stale."""
    path = Path(processed_dir) / REPORT_NAME
    if not path.exists():
        return f"{path} not found: run `python -m ledgar_ft.data.pipeline` first"
    report = json.loads(path.read_text())
    if report.get("status") != "ok":
        failed = ", ".join(sorted(report.get("errors", {}))) or "unknown"
        return f"{path}: validation failed ({failed}); fix the data and rerun the pipeline"
    stale = [Path(f).name for f in data_files if Path(f).stat().st_mtime > path.stat().st_mtime]
    if stale:
        return (f"{', '.join(stale)} changed after {REPORT_NAME} was written: "
                "rerun `python -m ledgar_ft.data.pipeline`")
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", choices=["auto", "on", "off"], default="auto",
                    help="token-level checks: auto = run if transformers is installed")
    args = ap.parse_args(argv)
    rep = validate(args.tokenizer)
    out = resolve(load_config("data")["processed_dir"]) / REPORT_NAME
    out.write_text(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    print_report(rep)
    print(f"report: {out}")
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
