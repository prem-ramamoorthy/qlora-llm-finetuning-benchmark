"""Paths and YAML config loading. Paths in configs are relative to the repo root."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(name: str) -> dict:
    """load_config("data") reads configs/data.yaml."""
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())


def resolve(path: str | Path) -> Path:
    """Absolute paths pass through; relative ones are taken from the repo root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
