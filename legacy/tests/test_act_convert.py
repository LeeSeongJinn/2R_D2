"""ACT 변환: 멈춘 구간 줄이기와 답 만들기 (LeRobot 없이 도는 부분)."""
import importlib.util
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location("act_convert", Path(__file__).resolve().parents[1] / "tools/act/convert.py")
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
