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


def test_arm_lengths_are_recovered_from_recorded_poses(tmp_path):
    s = importlib.util.spec_from_file_location("act_tip", Path(__file__).resolve().parents[1] / "act/tip_error.py")
    tip = importlib.util.module_from_spec(s)
    s.loader.exec_module(tip)
    true, q = np.arange(21) * 10.0, np.random.default_rng(0).uniform(-90, 90, (400, 6))
    (tmp_path / "a").mkdir()
    (tmp_path / "a/synced.jsonl").write_text("\n".join(json.dumps({"joint": x.tolist(), "tcp": [*(tip.turns(x) @ true), 0, 0, 0]}) for x in q))
    v, worst = tip.fit_links(tmp_path, ["a"])
    assert worst < 1e-6 and np.allclose(tip.turns([10, 20, 30, 40, 50, 60]) @ v, tip.turns([10, 20, 30, 40, 50, 60]) @ true)


def test_view_moves_do_not_depend_on_where_the_arm_is_turned():
    """1번 관절만 다른 두 길은 손끝에서 보면 같은 움직임이다. 이어 붙이면 원래 자리로 돌아온다."""
    import cv2
    q = np.radians(np.linspace([0, 5, 70, 0, 105, 90], [8, 15, 75, 2, 95, 80], 20))
    a, b = m.moves(q), m.moves(q + [0.7, 0, 0, 0, 0, 0])
    assert np.allclose(a, b, atol=1e-6)
    p, r = m._frame(q[0])
    for d in a[:-1]:
        p, r = p + r @ d[:3], r @ cv2.Rodrigues(np.float64(d[3:]))[0]
    end = m._frame(q[-1])
    assert np.allclose(p, end[0], atol=1e-5) and np.allclose(r, end[1], atol=1e-5)
    s, act = m.view_vectors([{"joint": np.degrees(x), "grip_cmd": g} for x, g in zip(q, ["open"] * 10 + ["close"] * 10)])
    assert s.shape == (20, 2) and act.shape == (20, 7) and act[8:10, 6].tolist() == [1, 0]


def test_training_never_moves_the_picture():
    """그림을 밀거나 돌리면 답(손끝 움직임)과 어긋난다."""
    t = m.settings()["train"]["image_transforms"]
    assert t and {v["type"] for v in t.values()} <= {"ColorJitter", "SharpnessJitter"}
