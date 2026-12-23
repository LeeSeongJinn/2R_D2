"""patches/core_run_flags.patch 적용 뒤: python -m leash_arm.run --selftest / --replay."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_run_selftest_flag():
    r = subprocess.run([sys.executable, "-m", "leash_arm.run", "--selftest", "--mock"], cwd=ROOT,
                       capture_output=True, text=True, timeout=120)
    assert "자가 점검" in r.stdout and "판정:" in r.stdout and r.returncode in (0, 1, 2)


def test_run_replay_flag_empty_file(tmp_path):
    src = tmp_path / "episodes.jsonl"
    src.write_text("", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "leash_arm.run", "--replay", str(src)], cwd=ROOT,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "재생할 기록이 없습니다" in r.stdout
