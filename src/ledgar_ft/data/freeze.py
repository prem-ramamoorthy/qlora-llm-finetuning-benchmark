"""Freeze the splits: record what the data files are, so they can't change unnoticed.

    python -m ledgar_ft.data.freeze                 # after the label review: write data/frozen.json
    python -m ledgar_ft.data.freeze --sign "Name"   # each person signs off (P1 and P2)
    python -m ledgar_ft.data.freeze --check         # exit 1 if the data differs (pipeline runs it)

data/frozen.json (committed) holds the SHA-256 and row count of every split file
(train, val, test, official_test, labels.json) and the sign-offs. data/raw is committed
and the pipeline is deterministic, so anyone rebuilding gets byte-identical files; if they
don't (a code or review change), the pipeline stops instead of silently training or
scoring on different data. To change frozen data on purpose: rebuild, then
`--force` (which clears the sign-offs, so both people sign again).
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone

from ledgar_ft.config import load_config, resolve

FILES = ["train.jsonl", "val.jsonl", "test.jsonl", "official_test.jsonl", "labels.json"]


def fingerprint() -> dict[str, dict]:
    processed = resolve(load_config("data")["processed_dir"])
    out = {}
    for name in FILES:
        data = (processed / name).read_bytes()
        out[name] = {"sha256": hashlib.sha256(data).hexdigest(),
                     "rows": data.count(b"\n") if name.endswith(".jsonl") else None}
    return out


def manifest_path():
    return resolve(load_config("data")["frozen_manifest"])


def check() -> list[str]:
    """Files that differ from the manifest; empty if they match or nothing is frozen."""
    path = manifest_path()
    if not path.exists():
        return []
    frozen = json.loads(path.read_text())["files"]
    now = fingerprint()
    return [f"{name}: frozen {frozen[name]['rows']} rows {frozen[name]['sha256'][:12]}, "
            f"now {now[name]['rows']} rows {now[name]['sha256'][:12]}"
            for name in FILES if frozen.get(name) != now[name]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--sign", metavar="NAME")
    ap.add_argument("--force", action="store_true", help="re-freeze changed data")
    args = ap.parse_args(argv)
    path = manifest_path()

    if args.check:
        if not path.exists():
            print(f"freeze: {path.name} not written yet, nothing to check")
            return 0
        diffs = check()
        for d in diffs:
            print(f"  {d}")
        print("freeze: data matches data/frozen.json" if not diffs else
              "freeze: FAILED, the data differs from the frozen splits (see above)")
        return 1 if diffs else 0

    if args.sign:
        manifest = json.loads(path.read_text())
        processed = resolve(load_config("data")["processed_dir"])
        if all((processed / name).exists() for name in FILES):
            if check():
                sys.exit("the data differs from the frozen splits; not signing")
        else:
            print("data/processed is not built here, so the files can't be compared; "
                  "signing the manifest as committed")
        manifest["signed_off_by"].append(
            {"name": args.sign, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"signed: {', '.join(s['name'] for s in manifest['signed_off_by'])}")
        return 0

    if path.exists() and not args.force:
        diffs = check()
        sys.exit("already frozen and the data matches" if not diffs else
                 "already frozen and the data differs; --force re-freezes (clears sign-offs)")
    report = resolve(load_config("data")["processed_dir"]) / "data_report.json"
    if json.loads(report.read_text()).get("status") != "ok":
        sys.exit("validation did not pass (data_report.json); not freezing")
    manifest = {"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "files": fingerprint(), "signed_off_by": []}
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    for name, f in manifest["files"].items():
        print(f"  {name:22} {f['rows'] or '':>6} {f['sha256'][:16]}")
    print(f"wrote {path}; now each person runs --sign NAME and commits it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
