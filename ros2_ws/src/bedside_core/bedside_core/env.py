"""저장소의 .env(KEY=VALUE)를 환경변수로 읽는다. 이미 있는 값은 두고, 값은 출력하지 않는다."""
import os
from pathlib import Path


def load_env(path) -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and value and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))
