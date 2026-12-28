"""병을 컵에 붓는 길과 순서 (pour.py). 로봇을 움직이지 않는다."""
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from bedside_core.safety import joint_path
from bedside_robot import pour
from bedside_robot import side_pick as sp
from bedside_robot.act_mock import MockJointArm

R = Path(__file__).resolve().parents[1]
CFG = sp.merge(*(yaml.safe_load((R / "config" / f).read_text(encoding="utf-8")) for f in ("act.yaml", "side.yaml")))
CFG["speed"]["tip_max"] = CFG["speed"]["low"]["tip_max"] = 1e9          # 가짜 팔은 시험 시간을 줄이려고 빠르게 움직인다
CFG["loop"]["settle_s"] = 0.0
BOTTLE, CUP, LINKS, HOME = CFG["things"]["bottle"], CFG["things"]["cup"], CFG["limits"]["links"], np.array(CFG["start_joints"])
P = CFG["side"]["pour"]


def bottle(x=0.6, y=0.0, yaw=0.3):
    return sp.Spot(x, y, -0.005 + BOTTLE["height"] / 2, yaw, -0.005 + BOTTLE["height"])


def cup(x=0.6, y=0.2):
    return sp.Spot(x, y, -0.005 + CUP["height"] / 2, 0.0, -0.005 + CUP["height"])


def scene(b, c, others=True):
    post = pour.cup_of(c, CUP)
    cfg = {**CFG, "others": [post] if others else []}
    p = sp.plan(b, BOTTLE, cfg)
    return cfg, post, p, sp.held_by(p, b, BOTTLE, LINKS), pour.mouth_in_hand(b, p.legs["up"][0], LINKS)


@pytest.fixture(scope="module")
def way():
    b, c = bottle(), cup()
    cfg, post, p, held, mouth = scene(b, c)
    return b, c, cfg, post, p, held, mouth, pour.plan(p.legs["up"][-1], held, mouth, post, cfg)


def test_the_bottle_leans_as_far_as_set_with_its_mouth_over_the_cup(way):
    b, c, cfg, post, p, held, (top, axis), w = way
    assert math.degrees(pour.lean(w.tilt[0], axis, LINKS)) < 1.0                            # 옮기는 동안은 세운 채
    assert math.degrees(pour.lean(w.tilt[-1], axis, LINKS)) == pytest.approx(math.degrees(P["angle"]), abs=0.5)
    pt, rt = joint_path.frame(w.tilt[-1], LINKS)
    m = pt + rt @ top
    p0, r0 = joint_path.frame(w.tilt[0], LINKS)
    way = (m - (p0 + r0 @ top))[:2]
    way /= np.linalg.norm(way)
    assert np.allclose(m[:2], np.array([c.x, c.y]) - P["pull"] * way, atol=1e-3)             # 병 윗면 가운데가 컵 가운데에서 기우는 반대쪽으로 pull 당긴 곳 위
    assert float((held @ rt.T + pt)[:, 2].min()) == pytest.approx(c.top + P["above"], abs=1e-3)      # 가장 낮은 곳이 테두리 2cm 위
    assert abs(math.degrees(w.turn6)) > math.degrees(P["angle"])                             # 손이 아래를 보므로 6번 관절은 더 돈다


def test_the_mouth_is_pulled_back_from_the_cup_centre_against_the_lean():
    """실물에서 입구가 기우는 쪽으로 깊이 넘어갔다 (2026-12-28 사용자). pull만큼 손 쪽으로 당기고, 0이면 컵 가운데 위."""
    b, c = bottle(), cup()
    cfg, post, p, held, mouth = scene(b, c)
    now = p.legs["up"][-1]
    near = pour.plan(now, held, mouth, post, cfg)
    flat = pour.plan(now, held, mouth, post, {**cfg, "side": {**cfg["side"], "pour": {**P, "pull": 0.0}}})
    hand = joint_path.frame(near.tilt[-1], LINKS)[0]
    assert np.hypot(flat.mouth[0] - c.x, flat.mouth[1] - c.y) < 1e-3
    assert np.hypot(near.mouth[0] - c.x, near.mouth[1] - c.y) == pytest.approx(P["pull"], abs=1e-3)
    assert np.hypot(*(near.mouth - hand)[:2]) < np.hypot(*(flat.mouth - hand)[:2])            # 손 쪽으로 가까워졌다


def test_tilting_turns_only_the_last_joint_and_keeps_the_hand_in_place(way):
    w = way[-1]
    q = np.array(w.tilt)
    assert np.allclose(q[:, :5], q[0, :5]) and np.degrees(np.abs(np.diff(q[:, 5])).max()) <= math.degrees(P["step"]) + 1e-6
    tips = np.array([joint_path.frame(x, LINKS)[0] for x in q])
    assert np.abs(tips - tips[0]).max() < 0.003                                              # 손끝은 제자리 (6번 축과 손끝의 몇 mm 어긋남만)


def test_every_point_stays_inside_the_limits_and_away_from_the_cup(way):
    b, c, cfg, post, p, held, mouth, w = way
    path = w.there()
    assert joint_path.check(path[0], path[1:], CFG["limits"]) == ""
    assert sp.guard(path[0], path[1:], cfg, None, held) == ""
    assert np.allclose(path[0], p.legs["up"][-1])


def test_the_cup_is_avoided_even_when_the_camera_did_not_list_it():
    b, c = bottle(), cup()
    cfg, post, p, held, mouth = scene(b, c, others=False)
    w = pour.plan(p.legs["up"][-1], held, mouth, post, cfg)
    assert sp.guard(w.there()[0], w.there()[1:], {**cfg, "others": [post]}, None, held) == ""


def test_no_way_when_the_bottle_would_pass_too_close_to_the_cup():
    """병을 컵 바로 앞에 두면 옮기는 길에서 병이 컵 옆을 1.3cm로 지나간다 (space 1.5cm). 출발하지 않는다 (계산 2026-12-27)."""
    b, c = bottle(0.7, 0.0), cup(0.58, 0.0)
    cfg, post, p, held, mouth = scene(b, c)
    with pytest.raises(sp.NoWay):
        pour.plan(p.legs["up"][-1], held, mouth, post, cfg)


def test_no_way_when_it_cannot_lean_that_far():
    b, c = bottle(), cup()
    cfg, post, p, held, mouth = scene(b, c)
    deep = sp.merge(cfg, {"side": {**cfg["side"], "pour": {**P, "angle": math.radians(179.5), "sides": [1]}}})
    with pytest.raises(sp.NoWay):
        pour.plan(p.legs["up"][-1], held, mouth, post, deep)


class Rec:
    def __init__(self):
        self.names = []

    def event(self, name, **kw):
        self.names.append(name)


class Arm(MockJointArm):
    def __init__(self):
        super().__init__(HOME, held_width=0.06, fast=30.0)


def runner(way, watch=lambda: ""):
    b, c, cfg, *_ = way
    rec, arm = Rec(), Arm()
    run = sp.SideRun(cfg, arm, sp.plan(b, BOTTLE, cfg), b, BOTTLE, watch, rec=rec)
    return run, arm, rec


def test_picks_pours_and_puts_the_bottle_back(way):
    b, c = way[0], way[1]
    run, arm, rec = runner(way)
    assert run.pick() == ""
    pouring = pour.for_episode(run, b, c, CUP, rec)
    tilted = []
    real = arm.start_path
    arm.start_path = lambda points, s: (tilted.append(np.asarray(points[-1], float)), real(points, s))
    assert pouring.pour() == ""
    assert rec.names == ["close", "close_done", "lift_done", "pour_tilt", "pour_upright", "pour_done"]
    assert any(np.allclose(q, pouring.p.tilt[-1], atol=1e-6) for q in tilted)                # 기울인 자세까지 갔다
    assert np.abs(arm.joints() - run.p.legs["up"][-1]).max() < 0.01                          # 들어 올린 자리로 돌아왔다
    assert run.leave() == "" and np.abs(arm.joints() - HOME).max() < 0.01 and arm.width() == 0.1


def test_pours_only_after_lifting(way):
    b, c = way[0], way[1]
    run, arm, rec = runner(way)
    pouring = pour.Pouring(run, way[-1], 0.0, rec)
    assert "들어 올린 뒤" in pouring.pour() and arm.log == []


def test_a_stop_while_tilted_stands_still_then_goes_back_along_the_pour(way):
    b, c = way[0], way[1]
    stop = {"why": ""}
    run, arm, rec = runner(way, lambda: stop["why"])
    assert run.pick() == ""
    pouring = pour.for_episode(run, b, c, CUP, rec)
    real = rec.event
    rec.event = lambda name, **kw: (real(name, **kw), name == "pour_upright" and stop.update(why="멈춰"))
    assert "멈춰" in pouring.pour()
    held_at = arm.joints()
    assert math.degrees(pour.lean(held_at, pouring_axis(b, run), LINKS)) > 90               # 기울인 채 섰다
    stop["why"] = ""
    assert pouring.back() == "" and np.abs(arm.joints() - run.p.legs["up"][-1]).max() < 0.01
    assert run.leave() == "" and np.abs(arm.joints() - HOME).max() < 0.01


def pouring_axis(b, run):
    return pour.mouth_in_hand(b, run.p.legs["up"][0], LINKS)[1]


def test_back_refuses_when_the_arm_is_not_on_the_pour_path(way):
    b, c = way[0], way[1]
    run, arm, rec = runner(way)
    assert run.pick() == ""
    pouring = pour.for_episode(run, b, c, CUP, rec)
    arm.q = arm.q + np.radians([0, 0, 0, 0, 20, 0])
    assert "벗어나" in pouring.back()
