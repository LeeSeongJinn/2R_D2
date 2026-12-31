"""vision/models/<이름>_v<번호> 폴더가 없으면 MLflow에서 그 버전을 받는다. 로봇을 움직이지 않는다.

버전은 부르는 쪽 설정의 폴더 이름에 적힌 것만 받는다. "최신" 버전은 받지 않는다.
mlflow는 venvs/mlflow에만 있어 그 파이썬을 따로 돌린다. 서버 주소: MLFLOW_TRACKING_URI (없으면 DB PC).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER = "http://192.168.1.5:5500"      # tools/model_register.py와 같다


def download(root: Path, name: str, version: str, dest: Path) -> None:
    python = root / "venvs/mlflow/bin/python"
    if not python.exists():
        raise RuntimeError(f"{python}이 없어요 (venvs/mlflow.requirements.txt로 만들어 주세요)")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.setdefault("MLFLOW_TRACKING_URI", SERVER)
    env.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "20")
    env.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    r = subprocess.run([str(python), "-m", "mlflow", "artifacts", "download", "-u", f"models:/{name}/{version}", "-d", str(dest)],
                       env=env, capture_output=True, text=True, timeout=600)
    if r.returncode:
        raise RuntimeError((r.stderr.strip().splitlines() or ["알 수 없는 오류"])[-1])


def ensure(folder: Path, root: Path = ROOT, get=download) -> bool:
    """folder에 info.json(물건 인식)이나 config.json(SmolVLA)이 있으면(또는 받아서 생기면) True. vision/models/<이름>_v<번호>가 아니면 받지 않는다."""
    folder, root = Path(folder), Path(root)
    whole = lambda d: any((d / f).is_file() for f in ("info.json", "config.json"))  # noqa: E731
    if whole(folder):
        return True
    m = re.fullmatch(r"(.+)_v(\d+)", folder.name)
    if not m or folder.parent != root / "vision/models" or folder.exists():
        return False
    name, version = m.groups()
    folder.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".get_", dir=folder.parent))     # 다 받은 뒤에 이름을 바꾼다
    try:
        print(f"MLflow에서 받는 중: {name} v{version} → {folder}", flush=True)
        get(root, name, version, tmp)
        if not whole(tmp):
            raise RuntimeError("받은 것에 info.json이나 config.json이 없어요")
        tmp.chmod(0o755)
        tmp.rename(folder)
        return True
    except Exception as e:
        print(f"MLflow에서 받지 못함: {name} v{version}: {e}", flush=True)
        return whole(folder)                        # 다른 프로그램이 먼저 받았으면 True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
