"""콘센트 꽂기 시뮬 (tools/rl/plug). venvs/sim이 있을 때만. 로봇과 카메라를 쓰지 않는다."""
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / "venvs/sim/bin/python"


@pytest.mark.skipif(not PY.exists(), reason="venvs/sim이 없음")
def test_the_plug_world_pushes_back_and_the_robot_code_finds_the_hole():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"OMP_NUM_THREADS": "1"}
    r = subprocess.run([PY, ROOT / "tools/rl/plug/check.py"], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stdout + r.stderr[-1500:]
