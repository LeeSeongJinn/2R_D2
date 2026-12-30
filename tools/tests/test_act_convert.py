"""ACT 변환: 멈춘 구간 줄이기와 답 만들기 (LeRobot 없이 도는 부분)."""
import importlib.util
import json
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location("act_convert", Path(__file__).resolve().parents[1] / "act/convert.py")
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)
C = {"idle_deg": 0.05, "idle_width_mm": 0.3, "idle_keep": 1, "width_max_mm": 100}


def _rows(j1, width, cmd):
    return [{"i": i, "joint": [a, 0, 0, 0, 0, 0], "width": w, "grip_cmd": g} for i, (a, w, g) in enumerate(zip(j1, width, cmd))]


def test_idle_frames_are_cut_but_gripper_closing_is_kept():
    r = _rows([0, 0, 0, 0, 1, 2, 2, 2, 2, 3], [100, 100, 100, 100, 100, 100, 100, 50, 1, 1], ["open"] * 6 + ["close"] * 4)
    assert [x["i"] for x in m.moving_rows(r, C)] == [0, 3, 4, 5, 6, 7, 8, 9]


def test_action_is_the_next_pose_and_gripper_command():
    s, a = m.vectors(_rows([0, 1, 2], [120, 100, 1], ["open", "close", "close"]), C)
    assert a[:, 0].tolist() == [1, 2, 2] and a[:, 6].tolist() == [0, 0, 0]
    assert np.allclose(s[:, 6], [1.0, 1.0, 0.01])


def _episode(root, name, result="success", close=True):
    d = root / name
    for sub in ("frames", "depth"):
        (d / sub).mkdir(parents=True)
    n, six = 25, [0.0] * 6
    for i in range(n):
        (d / "frames" / f"{i:06d}.jpg").touch()
        (d / "depth" / f"{i:06d}.png").touch()
    rows = [{"i": i, "t": i / 10, "joint": six, "tcp": six, "force": six, "joint_torque": six, "ext_torque": six, "width": 1.0} for i in range(n)]
    lines = {"frames": rows, "states": rows, "synced": rows, "events": [{"t": 1.0, "name": "close_done"}] if close else []}
    for k, v in lines.items():
        (d / f"{k}.jsonl").write_text("\n".join(json.dumps(x) for x in v), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"result": result, "camera_clock": "capture"}), encoding="utf-8")
    return d


def test_only_successful_and_complete_recordings_are_used(tmp_path):
    good = _episode(tmp_path, "a")
    _episode(tmp_path, "b", result="fail")
    _episode(tmp_path, "c", close=False)
    (_episode(tmp_path, "d") / "frames" / "000003.jpg").unlink()
    assert m.usable(tmp_path) == [good]


def test_settings_paths_start_at_the_repository_root():
    c = m.settings()
    assert (m.ROOT / "tools/act/convert.py").is_file() and all(c[k].startswith("ros2_ws/src/bedside_robot/handover/data/") for k in ("raw", "out", "runs"))


def test_training_never_moves_the_picture():
    """그림을 밀거나 돌리면 답(손끝 움직임)과 어긋난다."""
    t = m.settings()["train"]["image_transforms"]
    assert t and {v["type"] for v in t.values()} <= {"ColorJitter", "SharpnessJitter"}


def test_pouring_is_split_into_steps_without_gaps():
    """집기, 옮기기, 기울이기, 세우기로 나뉘고, 뒤의 셋을 이으면 전의 붓기 하나와 같다 (2026-12-30 사용자: 더 세분화)."""
    q6 = [0.0] * 6 + [30.0, 60.0, 60.0, 30.0] + [0.0] * 4
    rows = [{"t": float(i), "joint": [0, 0, 0, 0, 0, q]} for i, q in enumerate(q6)]
    got = m.parts(rows, [{"name": n, "t": t} for n, t in (("lift_done", 2.0), ("pour_tilt", 5.0), ("pour_upright", 8.0))])
    assert [[r["t"] for r in got[k]] for k in ("grasp", "carry", "tilt", "upright")] == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10]]
    assert got["carry"] + got["tilt"] + got["upright"] == got["pour"]
