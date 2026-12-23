"""Configuration local to the RGB experiments."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load_config():
    with (ROOT / "config/config.yaml").open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)
