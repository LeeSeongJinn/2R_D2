"""휴지 상자 밀기의 길 (bedside_robot/push.py)."""
import copy
from pathlib import Path

import numpy as np
import pytest

from bedside_core.config import config_path, load_config
from bedside_core.safety import joint_path
from bedside_core.safety.body import Post
from bedside_robot import push, top_pick
from bedside_robot.side_pick import NoWay, Spot

ROOT = Path(__file__).resolve().parents[4]
CFG = top_pick.setup(*(load_config(config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")), "tissue_box", moves=False)
BOX = CFG["things"]["tissue_box"]
C, LINKS, TO = push.slow(CFG, BOX), CFG["limits"]["links"], BOX["push"]["to"]


def spot(x=0.45, y=0.06, yaw=0.2):
    return Spot(x, y, 0.060, yaw, 0.113, -0.005)


def tips(points):
    return np.array([joint_path.frame(q, LINKS)[0] for q in points])


def into(p, s):
    """상자 옆면에서 바깥쪽으로 떨어진 거리. 음수면 상자 안."""
    c, n = np.cos(s.yaw), np.sin(s.yaw)
    q = np.abs(np.array([[c, n], [-n, c]]) @ (np.asarray(p)[:2] - [s.x, s.y]))
    return float((q - [BOX["half"], BOX["half2"]]).max())


def test_the_box_is_too_wide_to_grasp_and_moves_only_when_approved():
    assert 2 * BOX["half"] > CFG["gripper"]["open_min"]
    act, side, top = (load_config(config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml"))
    top_pick.setup(act, side, top, "tissue_box", moves=True)             # 사용자 승인 2026-12-27
    top["things"]["tissue_box"]["approved"] = False
    with pytest.raises(Exception, match="approved"):
        top_pick.setup(act, side, top, "tissue_box", moves=True)


def test_off_is_the_distance_to_the_zone():
    z = [[0.3, 0.5], [-0.2, -0.1]]
    assert push.off((0.4, -0.15), z) == 0 and push.off((0.4, 0.0), z) == pytest.approx(0.1) and push.off((0.53, -0.06), z) == pytest.approx(0.05)


@pytest.mark.parametrize("yaw", (0.0, 0.3, 0.7, 1.2))
def test_ways_only_go_along_the_faces_and_always_get_closer(yaw):
    s = spot(yaw=yaw)
    got = push.ways(s, TO, BOX, (0.37, 0.55))
    assert got
    for left, d, far, _ in got:
        turn = (np.arctan2(d[1], d[0]) - yaw) % (np.pi / 2)
        assert min(turn, np.pi / 2 - turn) < 1e-9
        assert left < push.off((s.x, s.y), TO) and BOX["push"]["least"] <= far <= BOX["push"]["most"]


def test_no_push_when_it_is_already_there():
    s = spot(0.45, -0.20)
    assert push.ways(s, TO, BOX) == []
    with pytest.raises(NoWay):
        push.route(s, TO, BOX, C, 3)[0]


@pytest.mark.parametrize("x, y, yaw", ((0.45, 0.06, 0.2), (0.42, 0.15, 1.0), (0.50, 0.0, 0.7), (0.40, -0.02, 1.4)))
def test_the_hand_goes_behind_the_box_and_touches_only_to_push(x, y, yaw):
    s = spot(x, y, yaw)
    p = push.route(s, TO, BOX, C, 3)[0]
    for leg in ("far", "near"):
        t = tips(p.legs[leg])
        assert all(into(q, s) > 0.02 for q in t if q[2] < s.top + 0.02), leg
    d = np.array(p.end) - [x, y]
    d /= np.linalg.norm(d)
    line = tips(p.legs["push"])
    assert np.abs((line[:, :2] - line[0, :2]) @ [-d[1], d[0]]).max() < 0.002                       # 똑바로 민다
    assert np.ptp(line[:, 2]) < 0.002 and line[0, 2] == pytest.approx(0.060, abs=0.001)            # 높이는 그대로
    assert into(line[0], s) == pytest.approx(BOX["push"]["finger"], abs=0.002)
    assert (np.array(p.front[:2]) - p.end) @ d == pytest.approx(BOX["half"], abs=0.001)
    for n in push.LEGS:
        assert joint_path.check(p.legs[n][0], p.legs[n][1:], C["limits"]) == ""


def test_pushing_is_slow_and_the_limits_stay_the_same():
    assert C["speed"]["low"]["tip"] <= BOX["push"]["tip"]
    assert C["limits"] == CFG["limits"]


def test_it_does_not_push_into_something_in_the_way():
    s, free = spot(0.45, 0.06, 0.0), push.route(spot(0.45, 0.06, 0.0), TO, BOX, C, 3)[0]
    c = copy.deepcopy(C)
    d = np.array(free.end) - [s.x, s.y]
    at = np.array(free.end) + d / np.linalg.norm(d) * 0.05
    c["others"] = [Post("컵", *at.tolist(), 0.04, 0.0, 0.10, round=True)]
    try:
        p = push.route(s, TO, BOX, c, 3)[0]
    except NoWay:
        return
    assert np.linalg.norm(np.array(p.end) - free.end) > 0.02


def test_it_does_not_start_when_the_whole_way_is_not_possible():
    s = spot(0.42, 0.14, 1.0)
    assert len(push.route(s, TO, BOX, C, 4)) > 1
    with pytest.raises(NoWay):
        push.route(s, TO, BOX, C, 1)
