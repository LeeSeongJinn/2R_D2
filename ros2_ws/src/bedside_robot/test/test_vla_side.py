"""모델이 데려가고 재어서 잡기 (vla_side.py). 모델은 가짜, 로봇을 움직이지 않는다."""
import math

import numpy as np
import pytest

from bedside_core.safety import joint_path
from bedside_robot import side_pick as sp
from bedside_robot.vla_side import VlaSideRun, approach
from test_side_pick import BOTTLE, CFG, HOME, LINKS, Arm, Rec, middle, spot


class Model:
    """규칙으로 만든 길을 0.1초 간격으로 답하는 가짜 모델. off: 길에서 벗어나는 만큼 (rad), bend(답, 물은 횟수): 답을 망가뜨린다."""

    def __init__(self, plan, off=0.0, bend=None):
        whole = [q for n in ("far", "front", "near") for q in plan.legs[n]]
        self.q = np.array(joint_path.even(whole[0], whole[1:], CFG["limits"], {**CFG["speed"], "low": {**CFG["speed"]["low"]}}, most=400))
        self.off, self.bend, self.n, self.asked = off, bend, 0, []

    def ask(self, img, now, width):
        self.n += 1
        self.asked.append(np.array(now))
        i = int(np.abs(self.q - now).max(1).argmin())
        rows = np.minimum(np.arange(i + 1, i + 51), len(self.q) - 1)
        path, grip = self.q[rows] + self.off, np.where(rows < len(self.q) - 1, 1.0, 0.0)
        return self.bend(path, grip, self.n) if self.bend else (path, grip)


@pytest.fixture(scope="module")
def way():
    s = spot()
    return s, sp.plan(s, BOTTLE, CFG)


def run_of(way, arm=None, watch=lambda: "", aim=None, **model):
    import copy
    import time
    s, p = way
    arm, rec, m = arm or Arm(), Rec(), Model(p, **model)
    run = VlaSideRun(CFG, arm, lambda: (np.zeros((480, 848, 3), np.uint8), time.monotonic()), m, copy.deepcopy(p), s, BOTTLE,
                     watch=watch, rec=rec, aim=aim or (lambda q: s))
    return run, arm, rec, m


@pytest.mark.parametrize("off", [0.0, math.radians(1.5)])
def test_model_brings_the_arm_and_the_measurement_does_the_rest(way, off):
    run, arm, rec, m = run_of(way, off=off)
    assert run.pick() == "" and rec.names == ["model_done", "look", "close", "close_done", "lift_done"]
    assert np.allclose(middle(run.p, way[0], run.r.closed_at), [way[0].x, way[0].y, way[0].z], atol=2e-3)           # 모델이 조금 빗나가도 잰 자리에서 닫는다
    end = joint_path.pose(run.p.legs["far"][-1], LINKS)[0]
    away = np.linalg.norm(end - [way[0].x, way[0].y, way[0].z])
    assert end[2] >= CFG["side"]["split_z"] and CFG["side"]["look"] <= away < CFG["side"]["look"] + 0.06      # 다시 재기로 정한 거리
    assert run.leave() == "" and np.abs(arm.joints() - HOME).max() < 0.01 and len(arm.opened) == 1


def test_follows_a_bottle_that_moved_while_the_model_was_going(way):
    s = way[0]
    moved = sp.Spot(s.x - 0.02, s.y - 0.03, s.z, s.yaw + 0.2, s.top)
    run, *_ = run_of(way, aim=lambda q: moved)
    assert run.pick() == "" and np.allclose(middle(run.p, moved, run.r.closed_at), [moved.x, moved.y, moved.z], atol=2e-3)


def still(path, grip, n):
    return np.repeat(path[:1] * 0 + HOME, 50, 0), grip * 0 + 1


def shut(path, grip, n):
    return path, grip * 0


@pytest.mark.parametrize("bend,why", [(still, "움직이지 않으려"), (shut, "먼 곳에서 닫으려")])
def test_a_model_that_does_nothing_useful_is_a_miss(way, bend, why):
    run, arm, rec, _ = run_of(way, bend=bend)
    assert why in run.pick() and isinstance(run.why, sp.Miss) and "close" not in rec.names
    assert run.leave() == "" and np.abs(arm.joints() - HOME).max() < 0.01


def nan(path, grip, n):
    return np.full_like(path, np.nan), grip


def jump(path, grip, n):
    return path + np.radians([60, 0, 0, 0, 0, 0]), grip


def swing_away(path, grip, n):
    q = np.repeat(HOME[None], 50, 0)
    q[:, 0] += np.linspace(0, 1.2, 50)                          # 왼쪽으로 크게: 관절 범위 밖
    return q, grip


@pytest.mark.parametrize("bend", [nan, jump, swing_away])
def test_unsafe_answers_never_reach_the_arm(way, bend):
    run, arm, rec, _ = run_of(way, bend=bend)
    assert run.pick() != "" and arm.log == [] and "close" not in rec.names and np.allclose(arm.joints(), HOME)


def test_a_dive_is_cut_before_it_gets_low(way):
    """모델이 홈에서 곧장 낮은 곳으로 가라고 해도 split_z 위에서 끊는다. 거기서 못 재면 온 길로 돌아온다."""
    low = way[1].legs["near"][0]
    dive = HOME + (low - HOME) * np.arange(1, 51)[:, None] / 50
    assert joint_path.pose(dive[-1], LINKS)[0][2] < 0.2

    def lost(q):
        raise RuntimeError("병이 안 보여요")
    run, arm, _, _ = run_of(way, bend=lambda p, g, n: (dive, g * 0 + 1), aim=lost)
    assert "안 보여요" in run.pick() and isinstance(run.why, sp.Miss)
    assert joint_path.pose(arm.joints(), LINKS)[0][2] >= CFG["side"]["split_z"]
    assert run.leave() == "" and np.abs(arm.joints() - HOME).max() < 0.01


def test_stopping_halts_and_the_way_back_is_the_way_it_came(way):
    seen, said = [], []

    def watch():
        seen.append(1)
        if not said and np.abs(arm.joints() - HOME).max() > 0.2:
            said.append(1)
            return "사람이 멈춤"
        return ""
    arm = Arm(fast=6.0)
    run, *_ = run_of(way, arm=arm, watch=watch)
    assert run.pick() == "사람이 멈춤" and arm.stops >= 1 and run.leg == "far" and np.abs(arm.joints() - HOME).max() > 0.1
    assert run.leave() == "" and np.abs(arm.joints() - HOME).max() < 0.01 and arm.opened == []


def test_a_late_model_stops_the_arm(way):
    from bedside_vla.client import PolicyError

    def late(p, g, n):
        if n == 2:
            raise PolicyError("모델의 답이 늦습니다")
        return p, g
    run, arm, rec, _ = run_of(way, bend=late)
    assert run.pick() == "모델의 답이 늦습니다" and arm.stops >= 1 and "close" not in rec.names


def test_approach_keeps_everything_when_still_far(way):
    q = np.array([HOME + (way[1].legs["far"][3] - HOME) * i / 50 for i in range(1, 51)])
    pts, there = approach(q, np.ones(50), HOME, way[0], CFG)
    assert not there and len(pts) > 1 and np.allclose(pts[-1], q[CFG["loop"]["far_steps"] - 1])


def test_a_wild_answer_is_not_taken_as_having_arrived(way):
    """첫 점부터 물건 옆이라고 답하면 도착이 아니라 튄 답이다 (2026-12-24 배운 것 없는 모델의 채점에서 발견)."""
    s, p = way
    grasp = np.repeat(p.legs["near"][-1][None], 50, 0)
    points, there = approach(grasp, np.ones(50), HOME, s, CFG)
    assert not there and "첫 움직임" in joint_path.check(HOME, points, CFG["limits"])
    run, arm, rec, _ = run_of(way, bend=lambda path, grip, n: (grasp, np.ones(50)))
    assert "첫 움직임" in run.pick() and rec.names == [] and np.abs(arm.joints() - HOME).max() < 1e-6
