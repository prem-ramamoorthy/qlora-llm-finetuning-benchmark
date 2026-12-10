"""Step 1, end to end: clean -> split -> format -> validate -> freeze check.

    python -m ledgar_ft.data.pipeline [--tokenizer auto|on|off]

Rebuilds data/interim/ and data/processed/ from data/raw/ and stops with exit code 1 if
validation finds an error, or if data/frozen.json exists and the rebuilt splits differ
from it. Run this whenever the raw data changes; nothing needs to be checked by hand.
"""
import argparse
import sys
import time

from ledgar_ft.data import clean, format as fmt, freeze, split, validate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", choices=["auto", "on", "off"], default="auto",
                    help="token-level checks in validate (auto = if transformers is installed)")
    args = ap.parse_args(argv)
    for name, step in (("clean", clean.main), ("split", split.main), ("format", fmt.main)):
        t = time.time()
        print(f"\n=== {name}", flush=True)
        step()
        print(f"--- {name} done in {time.time() - t:.0f}s", flush=True)
    print("\n=== validate", flush=True)
    if validate.main(["--tokenizer", args.tokenizer]):
        return 1
    print("\n=== freeze check", flush=True)
    return freeze.main(["--check"])


if __name__ == "__main__":
    sys.exit(main())
