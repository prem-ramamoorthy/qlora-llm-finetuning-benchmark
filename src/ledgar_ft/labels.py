"""The LEDGAR label set (100 clause types), index = integer label in the raw data."""
import json
from pathlib import Path

from ledgar_ft.config import resolve


def load_labels(path: str | Path = "data/processed/labels.json") -> list[str]:
    return json.loads(resolve(path).read_text())
