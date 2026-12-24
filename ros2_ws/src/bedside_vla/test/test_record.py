"""시연 녹화 (record.py). handover/tests/test_wrist.py에서 옮김. 카메라와 로봇은 가짜다."""
import json
import time

import cv2
import numpy as np

from bedside_vla.record import Recorder, check_episode, sync_rows, usable


class FakeStream:
    """관절 1번 = 시각 x 10도/s. 그림과 로봇 값의 시각이 맞는지 값만 보고 알 수 있다."""

    def between(self, t0, t1):
        return ([(t, [10 * t] * 6) for t in np.arange(t0 - 0.05, t1 + 0.05, 0.01)],
                [(t, {"force": [t] * 6, "joint_torque": [1.0] * 6, "ext_torque": [0.0] * 6}) for t in np.arange(t0 - 0.05, t1 + 0.05, 0.033)])


def recorder(root, fail=False):
    def read():
        time.sleep(0.005)
        if fail:
            raise RuntimeError("카메라 빠짐")
        return np.zeros((48, 84, 3), np.uint8), np.full((48, 84), 612.4, np.float32), time.monotonic() - 0.002
    return Recorder(root, read, 100, stream=FakeStream(), fk=lambda q: [q[0], 0, 0, 0, 180, 0], info={"camera_clock": "capture"})


def one(rec, result="success"):
    rec.begin(task="pick up the bottle", object="bottle")
    rec.event("open_done", width=100.0)
    time.sleep(0.2)
    rec.event("close")
    rec.width(80.0)
    rec.event("close_done", width=60.0)
    time.sleep(0.2)
    rec.end(result)
    return rec.last


def test_every_photo_gets_the_robot_values_of_that_moment(tmp_path):
    rec = recorder(tmp_path)
    d = one(rec)
    m, rows = json.loads((d / "meta.json").read_text()), [json.loads(x) for x in (d / "synced.jsonl").read_text().splitlines()]
    assert check_episode(d) == [] and usable(tmp_path) == [d] and m["task"] == "pick up the bottle"
    assert len(rows) == m["frames"] == m["depth"] and {r["grip_cmd"] for r in rows} == {"open", "close"}
    assert all(abs(r["joint"][0] - 10 * r["t"]) < 1e-2 and abs(r["force"][0] - r["t"]) < 2e-3 for r in rows)
    dep = cv2.imread(str(d / "depth/000000.png"), -1)
    assert dep.dtype == np.uint16 and (dep == 612).all()
    assert rec.mark("fail") and usable(tmp_path) == [] and json.loads((d / "meta.json").read_text())["labeled_by"] == "human"


def test_only_successful_recordings_are_used(tmp_path):
    one(recorder(tmp_path), "test")
    bad = one(recorder(tmp_path / "b", fail=True))
    assert usable(tmp_path) == [] and "카메라 빠짐" in json.loads((bad / "meta.json").read_text())["error"] and check_episode(bad)


def test_missing_robot_values_are_left_empty_not_invented():
    joints = [(t, [t] * 6) for t in (0.0, 0.01, 0.02, 0.50, 0.51)]              # 0.02~0.50이 빔
    forces = [(t, {"force": [0.0] * 6, "joint_torque": [0.0] * 6, "ext_torque": [0.0] * 6}) for t in np.arange(0, 0.6, 0.03)]
    ev = [{"t": 0.0, "name": "open_done", "width": 100.0}, {"t": 0.2, "name": "close"}, {"t": 0.4, "name": "close_done", "width": 0.0}]
    a, b, c = sync_rows([{"i": 0, "t": 0.015}, {"i": 1, "t": 0.3}, {"i": 2, "t": 0.505}], joints, forces, ev, lambda q: q)
    assert a["joint"][0] == 0.015 and a["width"] == 100.0 and a["grip_cmd"] == "open"
    assert b["joint"] is None and b["tcp"] is None and b["width"] == 50.0 and b["grip_cmd"] == "close" and c["joint"][0] == 0.505
