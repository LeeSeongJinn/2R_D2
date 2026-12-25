"""물리 시뮬(tools/sim)로 실제 집기 코드를 한 번씩 태운다. venvs/sim이 없으면 건너뛴다. 로봇 없음.

물건마다 여러 자리를 보는 것은 tools/sim/run.py로 한다 (수십 분). 여기서는 고친 것이 되돌아가지 않는지만 본다.
"""
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / "venvs/sim/bin/python"
pytestmark = pytest.mark.skipif(not PY.exists(), reason="venvs/sim이 없음 (venvs/sim.requirements.txt)")


def trial(tmp_path, *args) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"OMP_NUM_THREADS": "1"}
    out = tmp_path / "r.jsonl"
    r = subprocess.run([PY, ROOT / "tools/sim/run.py", "--n", "1", "--workers", "1", "--out", out, *args], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stderr[-1500:]
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.mark.parametrize("args", [
    ("--thing", "bottle", "--seed", "12", "--set", "spike=0", "advance=1.6", "mass=2.0", "pad=0.45", "mu=0.4"),      # side.back이 0이면 마디가 34N으로 밀고 미끄러졌다
    ("--thing", "cup", "--seed", "200", "--kind", "near", "--set", "spike=5"),                                       # 옆의 병을 컵으로 셌다
    ("--thing", "charger", "--seed", "0", "--set", "spike=0"),
    ("--thing", "airpods", "--seed", "0", "--set", "spike=0"),
], ids=["bottle_heavy", "cup_beside_bottle", "charger", "airpods"])
def test_picks_and_hands_over_cleanly(args, tmp_path):
    r = trial(tmp_path, *args)
    assert r["ok"], (r["result"], r["text"], r["bad"])


def test_a_wall_beside_the_charger_is_never_touched(tmp_path):
    """충전기 왼쪽 12cm의 벽: 카메라가 119N으로 부딪히던 자리."""
    r = trial(tmp_path, "--thing", "charger", "--seed", "1", "--kind", "wall", "--set", "spike=0")
    assert not [v for v in r["touch"] if v[1].startswith("벽")] and not r["bad"], (r["text"], r["touch"])
