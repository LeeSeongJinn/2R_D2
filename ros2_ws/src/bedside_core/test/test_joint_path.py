import copy
import math
from pathlib import Path

import numpy as np
import pytest

from bedside_core.config import config_path, load_config
from bedside_core.safety import joint_path as jp

CFG = load_config(config_path(Path(__file__).resolve().parents[4], "act.yaml"))
C, HOME = CFG["limits"], CFG["start_joints"]
DOWN = np.radians([0, 2.83, 68.06, 0, 109.11, 90])         # 똑바로 아래를 보는 자세


def test_pose_matches_the_recorded_home():
    p, tilt = jp.pose(HOME, C["links"])
    assert np.allclose(p, [0.02775, -0.09045, 0.49796], atol=0.001) and math.degrees(tilt) == pytest.approx(39.05, abs=0.2)


def test_small_moves_from_home_and_over_the_table_pass():
    assert jp.check(HOME, [np.add(HOME, 0.02)], C) == ""
    assert jp.check(DOWN, [DOWN + [0.05, 0, 0, 0, 0, 0]], C) == ""


@pytest.mark.parametrize("points,word", [
    ([[math.nan] * 6], "숫자"), ([[0.0] * 5], "모양"), ([], "모양"), (["a"], "읽을"), ([np.add(HOME, 0.4)], "첫 움직임"),
    ([np.add(HOME, 0.02), np.add(HOME, 0.6)], "튀어요"), ([np.add(HOME, [0, 0, 0, 0, 0, 0.3 * k]) for k in range(1, 8)], "6번 관절")])
def test_broken_answers_are_refused(points, word):
    assert word in jp.check(HOME, points, C)


def test_low_tilt_low_height_and_forbidden_box_are_refused():
    tilted = DOWN + [0, 0, 0, 0, math.radians(9), 0]
    assert "기울어요" in jp.check(DOWN, [tilted], C)
    q, down = DOWN.copy(), []
    while jp.pose(q, C["links"])[0][2] > 0.12:                # 손목을 세운 채 바닥으로
        q = q + np.radians([0, 1, 0, 0, -1, 0])
        down.append(q)
    assert "허용 범위" in jp.check(DOWN, down, C)
    c = copy.deepcopy(C)
    p = jp.pose(DOWN, C["links"])[0]
    c["forbidden_boxes"] = [{"min": (p - 0.01).tolist(), "max": (p + 0.01).tolist()}]
    assert "금지 구역" in jp.check(DOWN, [DOWN + 0.001], c)


def test_a_bad_middle_is_found_even_if_both_ends_are_fine():
    c, a, b = copy.deepcopy(C), DOWN - [0.08, 0, 0, 0, 0, 0], DOWN + [0.08, 0, 0, 0, 0, 0]
    m = jp.pose(DOWN, C["links"])[0]
    c["forbidden_boxes"] = [{"min": (m - 0.006).tolist(), "max": (m + 0.006).tolist()}]
    assert jp.check(a, [a], c) == jp.check(b, [b], c) == "" and "금지" in jp.check(a, [a + 0.0, b], c)


def test_duration_keeps_both_speed_limits():
    s, pts = CFG["speed"], [np.add(HOME, 0.1)]
    t, q = jp.duration(HOME, pts, C, s), jp.split(HOME, pts, C["check_step"])
    tips = np.array([jp.pose(x, C["links"])[0] for x in q])
    assert 0.1 / t <= s["joint"] and np.linalg.norm(np.diff(tips, axis=0), axis=1).sum() / t <= s["tip"]
    assert jp.duration(HOME, [HOME], C, s) == s["min_s"]
