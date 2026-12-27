import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.gaze_child import Worker  # noqa: E402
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


class Obs:
    def __init__(self, face=True, blink=False, feat=(1, 2)):
        self.face, self.blink, self.feat = face, blink, None if blink or not face else feat


class Calib:
    at = ""

    def __init__(self):
        self.added = []

    def predict(self, feat):
        return (0.25, 0.75)

    def add(self, xy, feats):
        self.added.append((xy, list(feats)))
        return len(feats)


def test_worker_collects_frames_until_the_deadline():
    calib = Calib()
    w = Worker(calib)
    assert w.command({"id": 7, "cmd": "collect", "x": 0.1, "y": 0.9, "ms": 1000}, 10.0) is None
    w.frame(Obs(), 10.1)
    w.frame(Obs(blink=True), 10.2)          # 눈 감은 프레임은 모으지 않는다
    assert w.due(10.9) is None
    assert w.due(11.0) == {"type": "reply", "id": 7, "ok": True, "n": 1}
    assert calib.added == [((0.1, 0.9), [(1, 2)])]
    assert w.due(11.1) is None


def test_worker_treats_frames_right_after_a_blink_as_blink():
    w = Worker(Calib())
    assert w.frame(Obs(blink=True), 1.0)["x"] is None
    assert w.frame(Obs(), 1.1)["blink"] is True
    out = w.frame(Obs(), 1.3)
    assert (out["blink"], out["x"], out["y"]) == (False, 0.25, 0.75)


def test_worker_reports_no_face():
    out = Worker(Calib()).frame(Obs(face=False), 1.0)
    assert (out["face"], out["x"]) == (False, None)


def test_worker_gives_a_preview_only_while_the_camera_is_alive():
    w = Worker(Calib(), encode=lambda frame: f"jpg:{frame}")
    ask = {"id": 3, "cmd": "frame"}
    assert w.command(ask, 10.0)["ok"] is False
    w.image = ("f1", 10.0)
    assert w.command(ask, 10.5) == {"type": "reply", "id": 3, "ok": True, "jpeg": "jpg:f1"}
    assert w.command(ask, 12.0)["ok"] is False          # 끊긴 뒤의 옛 화면은 주지 않는다


def test_off_stops_the_child_and_on_starts_one_without_waiting(tmp_path):
    p = proc(tmp_path, ECHO, restart_s=30)
    try:
        first = wait(p.latest)["t"]
        p.set_enabled(False)
        assert wait(lambda: p.proc is None) and p.latest() is None
        time.sleep(0.2)
        assert p.proc is None
        p.set_enabled(True)
        assert wait(p.latest)["t"] != first
    finally:
        p.close()


def test_off_before_the_child_is_up_leaves_none(tmp_path):
    p = proc(tmp_path, SILENT)
    try:
        p.set_enabled(False)
        time.sleep(3.0)                 # 그 사이에 떴어도 2초 안에 내린다 (표준입력을 안 읽는 자식)
        assert p.proc is None
    finally:
        p.close()
