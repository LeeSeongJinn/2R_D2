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


def test_duration_holds_the_tip_back_even_if_time_goes_by_joint_turn():
    """2026-12-25 물리 시뮬: 손목만 도는 앞부분 뒤에 손끝이 멀리 가는 길에서, 관절이 도는 만큼 시간을 쓰는 로봇은 101mm/s가 나와 헛멈춤했다."""
    s = CFG["speed"]
    spin = [np.array(HOME) + [0, 0, 0, 0, 0, 0.1 * k] for k in range(1, 6)]
    pts = [*spin, *jp.line(spin[-1], jp.pose(spin[-1], C["links"])[0] + [0, 0, 0.12], C["links"])]
    t, q = jp.duration(HOME, pts, C, s), jp.split(HOME, pts, C["check_step"])
    dl = np.linalg.norm(np.diff([jp.pose(x, C["links"])[0] for x in q], axis=0), axis=1)
    dq = np.abs(np.diff(q, axis=0)).max(1)
    fastest = (dl / dq).max() * dq.sum()                                  # 1초에 간다면 가장 빠른 순간의 손끝 속도
    old = jp.duration(HOME, pts, C, {k: v for k, v in s.items() if k != "uneven"})
    assert fastest / t <= s["tip_max"] * s["uneven"] * 1.001 and t >= old


def test_line_goes_straight_and_keeps_direction():
    q = DOWN + np.radians([10, 12, 0, 0, -12, 5])
    p, r = jp.frame(q, C["links"])
    up = jp.line(q, [p[0], p[1], 0.375], C["links"])
    ps = [jp.frame(x, C["links"]) for x in up]
    assert ps[-1][0][2] == pytest.approx(0.375, abs=1e-4) and all(np.linalg.norm(a[:2] - p[:2]) < 1e-3 and np.abs(b - r).max() < 1e-3 for a, b in ps)
    assert np.all(np.diff([a[2] for a, _ in ps]) > 0) and jp.line(q, [p[0], p[1], 1.5], C["links"]) is None


def test_line_can_turn_the_wrist_on_the_way_without_tilting():
    q = DOWN + np.radians([10, 12, 0, 0, -12, 5])
    p, r = jp.frame(q, C["links"])
    out = [jp.frame(x, C["links"]) for x in jp.line(q, p + [0.0, 0.05, 0.0], C["links"], turn=0.5)]
    turned = out[-1][1] @ r.T
    assert np.arctan2(turned[1, 0], turned[0, 0]) == pytest.approx(0.5, abs=1e-3)
    assert all(np.abs(b[:, 2] - r[:, 2]).max() < 1e-3 for _, b in out) and np.allclose(out[-1][0], p + [0.0, 0.05, 0.0], atol=1e-4)


def test_low_segments_use_the_slow_speed():
    sp = {"joint": 9.0, "tip": 0.1, "min_s": 0.0, "margin": 1.0, "low": {"below": 0.24, "tip": 0.05}}
    p = jp.frame(DOWN, C["links"])[0]
    line = lambda a, z: jp.line(a, [p[0], p[1], z], C["links"])  # noqa: E731
    top = line(DOWN, 0.40)[-1]
    mid, low = line(top, 0.30), line(top, 0.20)
    assert jp.duration(top, mid, C, sp) == pytest.approx(1.0, rel=0.03) and jp.duration(top, low, C, sp) == pytest.approx(4.0, rel=0.03)


def test_even_spreads_uneven_points_without_changing_the_end():
    """2026-12-24 실물: 점 간격이 들쭉날쭉한 길에서 손끝이 튀었다."""
    from pathlib import Path

    import numpy as np

    from bedside_core.config import config_path, load_config
    from bedside_core.safety import joint_path as jp
    cfg = load_config(config_path(Path(__file__).resolve().parents[4], "act.yaml"))
    c = cfg["limits"]
    now = np.radians([21.1, 24.4, 32.6, -0.2, 123.0, 171.5])
    p = jp.pose(now, c["links"])[0]
    line = np.array(jp.line(now, p + [-0.08, 0, 0.02], c["links"]))
    at = lambda x: np.array([np.interp(x * (len(line) - 1), range(len(line)), line[:, k]) for k in range(6)])        # noqa: E731
    pts = [at(x) for x in (0.01, 0.02, 0.03, 0.04, 0.05, 0.9, 1.0)]

    def worst(points):
        tips = np.array([jp.pose(q, c["links"])[0] for q in [now, *points]])
        s = np.linalg.norm(np.diff(tips, axis=0), axis=1)
        return s.max() / s.mean()
    out = jp.even(now, pts, c, cfg["speed"])
    assert worst(pts) > 3 and worst(out) < 1.5
    assert np.allclose(out[-1], pts[-1]) and not jp.check(now, out, c)
    assert jp.duration(now, out, c, cfg["speed"]) <= jp.duration(now, pts, c, cfg["speed"]) * 1.01


def test_bones_end_at_the_tip():
    b = jp.bones(DOWN, C["links"])
    assert b.shape == (6, 3) and np.allclose(b[-1], jp.pose(DOWN, C["links"])[0]) and 0.40 < np.linalg.norm(b[1] - b[0]) < 0.42


@pytest.mark.parametrize("part", [1, 2, 3])
def test_the_whole_arm_keeps_out_of_a_zone(part):
    """손끝은 멀어도 팔꿈치나 손목이 링거 줄에 닿으면 거부하고 무엇인지 알려 준다."""
    c, q = copy.deepcopy(C), DOWN + 0.02
    p = jp.bones(q, C["links"])[part] + [0, 0.05, 0]
    c["forbidden_boxes"] = [{"name": "링거 줄", "min": (p - 0.01).tolist(), "max": (p + 0.01).tolist()}]
    assert "링거 줄" in jp.check(DOWN, [q], c)
    c["arm_radius"] = 0.01
    assert part == 3 or jp.check(DOWN, [q], c) == ""


def test_elbow_above_the_table():
    c, q = copy.deepcopy(C), np.radians([0, 88, 60, 0, 30, 0])
    c["joint_min"], c["joint_max"], c["first_jump"], c["low"]["min"], c["low"]["max"], c["low"]["tilt"] = [-7] * 6, [7] * 6, 7, [-2] * 3, [2, 2, 1.0], 7
    assert "팔꿈치" in jp.check(q, [q], c)


def test_every_joint_is_held_to_both_ends_of_its_range():
    for k in range(6):
        for end, sign in (("joint_max", 1), ("joint_min", -1)):
            c, q = copy.deepcopy(C), DOWN.copy()
            c[end] = list(c[end])
            c[end][k] = q[k] - sign * 0.001
            assert f"{k + 1}번 관절" in jp.check(q, [q], c)


def test_every_side_of_the_zone_is_held():
    p = jp.pose(DOWN, C["links"])[0]
    for k in range(3):
        for end, sign in (("max", 1), ("min", -1)):
            c = copy.deepcopy(C)
            for zone in ("low", "high"):
                c[zone][end] = list(c[zone][end])
                if (k, end) != (2, "max") or zone == "high":           # low의 위 끝은 두 구역의 경계다
                    c[zone][end][k] = p[k] - sign * 0.001
            if (k, end) == (2, "max"):
                c["low"]["max"][2] = p[2] - 0.01
            assert "허용 범위" in jp.check(DOWN, [DOWN], c), (k, end)


@pytest.mark.parametrize("now,word", [([math.nan] * 6, "숫자"), ([0.0] * 5, "모양"), (None, "모양")])
def test_a_broken_present_pose_is_refused(now, word):
    assert word in jp.check(now, [HOME], C)
    assert "모양" in jp.check(HOME, np.zeros((0, 6)), C)


def test_few_points_only_when_asked_and_only_high():
    """휴지 녹화: 높은 곳은 적은 점으로, 한 칸은 step 안으로. 낮은 곳과 다른 프로그램은 그대로."""
    speed, few = CFG["speed"], {"least": 3, "step": math.radians(15)}
    asked = {**speed, "few": few, "low": {**speed["low"], "few": None}}
    high = [np.asarray(HOME) + np.array([0, 0.9, 0, 0, 0, -0.2]) * k / 20 for k in range(1, 21)]
    many, out = jp.even(HOME, high, C, speed), jp.even(HOME, high, C, asked)
    assert 3 <= len(out) < len(many) / 3 and np.allclose(out[-1], high[-1])
    assert np.abs(np.diff([HOME, *out], axis=0)).max() <= few["step"] + 1e-9
    assert jp.duration(HOME, out, C, asked) == pytest.approx(jp.duration(HOME, many, C, speed), rel=0.05)      # 보내는 시간은 그대로다
    p = jp.pose(DOWN, C["links"])[0]
    low = jp.line(DOWN, [p[0], p[1], 0.16], C["links"])
    assert np.allclose(jp.even(DOWN, low, C, asked), jp.even(DOWN, low, C, speed))
