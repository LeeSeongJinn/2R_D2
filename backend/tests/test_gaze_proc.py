import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.gaze_proc import GazeProcess  # noqa: E402

ECHO = """
import json, os, sys
print(json.dumps({"type": "gaze", "face": True, "blink": False, "x": 0.5, "y": 0.5, "t": os.getpid()}), flush=True)
for line in sys.stdin:
    c = json.loads(line)
    print(json.dumps({"type": "reply", "id": c["id"], "ok": True, "cmd": c["cmd"]}), flush=True)
"""
DIES = """
import json, os
print(json.dumps({"type": "gaze", "face": True, "blink": False, "x": 0.5, "y": 0.5, "t": os.getpid()}), flush=True)
"""
SILENT = "import time; time.sleep(30)"


def wait(f, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        v = f()
        if v:
            return v
        time.sleep(0.01)
    return None


def proc(tmp_path, body, restart_s=0.1):
    script = tmp_path / "child.py"
    script.write_text(body)
    p = GazeProcess([sys.executable, str(script)], {}, restart_s)
    p.start()
    return p


def test_reads_latest_gaze_and_reply(tmp_path):
    p = proc(tmp_path, ECHO)
    try:
        assert wait(p.latest)["x"] == 0.5
        assert p.request("start") == {"type": "reply", "id": 1, "ok": True, "cmd": "start"}
    finally:
        p.close()


def test_restarts_dead_child(tmp_path):
    p = proc(tmp_path, DIES)
    try:
        seen = set()
        assert wait(lambda: seen.add((p.latest() or {}).get("t")) or len(seen - {None}) >= 2)
    finally:
        p.close()


def test_can_be_turned_on_again_after_off(tmp_path):
    """모드를 끄면 웹캠도 끈다. 바로 다시 켜도 자식은 하나만 돈다."""
    p = proc(tmp_path, ECHO)
    try:
        first = wait(p.latest)["t"]
        p.close()
        assert p.latest() is None and p.request("status")["ok"] is False
        p.start()
        p.start()
        second = wait(p.latest)["t"]
        assert second != first
        time.sleep(0.4)                        # restart_s(0.1)가 지나도 예전 스레드가 하나 더 띄우지 않는다
        assert p.latest()["t"] == second
    finally:
        p.close()


def test_request_to_dead_child_fails_fast(tmp_path):
    p = proc(tmp_path, "pass", restart_s=30)
    try:
        time.sleep(0.5)
        t = time.time()
        assert p.request("status", timeout=5)["ok"] is False
        assert time.time() - t < 1
    finally:
        p.close()


def test_request_times_out_on_silent_child(tmp_path):
    p = proc(tmp_path, SILENT)
    try:
        assert p.request("status", timeout=0.3)["ok"] is False
    finally:
        p.close()
