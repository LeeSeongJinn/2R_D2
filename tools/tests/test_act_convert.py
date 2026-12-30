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


def _row(t, z, q6=0.0):
    return {"t": float(t), "tcp": [500.0, 0.0, z, 0, 0, 0], "joint": [0, 0, 0, 0, 0, q6]}


PICK = [_row(0, 500), _row(1, 400), _row(2, 380), _row(3, 340), _row(4, 200), _row(5, 90), _row(6, 90), _row(7, 200)]
SEEN = [{"name": n, "t": t} for n, t in (("close", 5.0), ("close_done", 6.0), ("lift_done", 7.0))]


def test_picking_is_split_into_steps():
    """가까이 가기, 다가가 닫기, 들어 올리기 (2026-12-30 사용자: 더 세분화). close는 조금 먼저 시작한다."""
    got = m.parts(PICK, SEEN)
    assert [[r["t"] for r in got[k]] for k in ("reach", "close", "lift", "grasp")] == [[0, 1, 2, 3], [2, 3, 4, 5, 6], [7], list(range(8))]
    assert m.parts(PICK, SEEN, over=0.03)["close"][0]["t"] == 2                                # 290mm는 275 + 30 안이다
    assert "carry" not in got


def test_pouring_is_split_into_steps_without_gaps():
    """옮기기, 기울이기, 세우기. 셋을 이으면 전의 붓기 하나와 같다."""
    rows = PICK + [_row(8 + i, 200, q) for i, q in enumerate((0.0, 0.0, 30.0, 60.0, 60.0, 30.0, 0.0, 0.0))]
    got = m.parts(rows, SEEN + [{"name": "pour_tilt", "t": 9.0}, {"name": "pour_upright", "t": 12.0}])
    assert [[r["t"] for r in got[k]] for k in ("carry", "tilt", "upright")] == [[8, 9], [10, 11, 12], [13, 14]]
    assert got["carry"] + got["tilt"] + got["upright"] == got["pour"] and [r["t"] for r in got["reach"]] == [0, 1, 2, 3]


def test_the_near_distance_is_where_the_robot_changes_the_words():
    import inspect

    import yaml
    side = yaml.safe_load((Path(__file__).resolve().parents[2] / "ros2_ws/src/bedside_robot/config/side.yaml").read_text(encoding="utf-8"))
    assert inspect.signature(m.parts).parameters["near"].default == side["side"]["look"]


def test_a_tissue_is_split_where_the_robot_changes_the_words():
    from bedside_robot.act_run import ABOVE
    rows = [_row(i, z) for i, z in enumerate((498, 420, 385, 350, 345, 200, 150, 150, 260, 375))]
    got = m.parts(rows, [{"name": n, "t": t} for n, t in (("open_done", 0.0), ("close", 6.0), ("close_done", 7.0))])
    assert [[r["t"] for r in got[k]] for k in ("reach", "close", "lift")] == [[0, 1, 2, 3], [2, 3, 4, 5, 6, 7], [8, 9]]
    import inspect
    assert inspect.signature(m.parts).parameters["above"].default == ABOVE
