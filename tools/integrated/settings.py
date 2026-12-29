"""config.yaml을 읽는다."""
from pathlib import Path

import yaml

C = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text(encoding="utf-8"))
