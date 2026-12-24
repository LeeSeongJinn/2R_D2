"""학습한 모델 실행: 모델이나 장비가 이상할 때 멈추는지. 가짜 팔만 쓴다."""
import copy
import time
from pathlib import Path

import numpy as np
import pytest

from bedside_core.config import config_path, load_config
from bedside_core.safety import joint_path as jp
from bedside_robot.act_mock import MockJointArm
from bedside_robot.act_run import ActRun, choose

CFG = load_config(config_path(Path(__file__).resolve().parents[4], "act.yaml"))
CFG["loop"].update(settle_s=0.0, poll_s=0.001, start_wait_s=0.02, frame_age_s=0.05)
CFG["speed"]["tip_max"] = 1e9          # 가짜 팔은 시험 시간을 줄이려고 빨리 움직인다
HOME, LINKS = np.array(CFG["start_joints"]), CFG["limits"]["links"]
TOP = np.radians([0, 2.83, 68.06, 0, 109.11, 90])


def _straight(z):
    """똑바로 아래를 본 채 손끝 높이가 z인 자세."""
    q = TOP.copy()
    step = np.radians([0, 0.25, 0, 0, -0.25, 0]) * (1 if jp.pose(q, LINKS)[0][2] > z else -1)
    while (jp.pose(q, LINKS)[0][2] - z) * step[1] > 0:
        q = q + step
    return q


LOW, HIGH = _straight(0.150), _straight(0.385)


class Policy:
    """높은 곳에서 세우고 → 내려가 닫고 → 올린다. 0.1초에 최대 2도씩 50장."""
    def __init__(self, arm):
        self.arm, self.asked, self.bad, self.over = arm, 0, None, False

    def ask(self, img, q, width):
        self.asked += 1
        shut = width < 0.05
        self.over = self.over or np.abs(q - HIGH).max() < 0.01
        goal = LOW if self.over and not shut else HIGH
        n = np.arange(1, 51)[:, None]
        path = q + (goal - q) * np.minimum(1.0, 0.035 * n / max(np.abs(goal - q).max(), 1e-9))
        grip = np.zeros(50) if shut else np.where(np.abs(path - LOW).max(1) < 0.001, 0.0, 1.0)
        return self.bad(path, grip) if self.bad else (path, grip)


@pytest.fixture
def rig():
    arm = MockJointArm(HOME, fast=2000.0)
    p = Policy(arm)
    return arm, p, ActRun(copy.deepcopy(CFG), arm, lambda: (np.zeros((2, 2, 3), np.uint8), time.monotonic()), p)


def test_whole_pick_closes_low_and_ends_high(rig):
    arm, p, run = rig
    r = run.run()
    assert r.ok, r.reason
    assert r.closed_at[2] == pytest.approx(0.150, abs=0.003) and jp.pose(arm.joints(), LINKS)[0][2] >= CFG["done_z"] and arm.stops == 0


@pytest.mark.parametrize("bad,word", [
    (lambda p, g: (p * np.nan, g), "숫자"), (lambda p, g: (p + 1.0, g), "첫 움직임"), (lambda p, g: (p[:, :5], g), ""),
    (lambda p, g: (p, g * 0), "닫으려"), (lambda p, g: (p * 0 + HOME, g), "움직이지 않으려")])
def test_bad_answers_stop_before_moving(rig, bad, word):
    arm, p, run = rig
    p.bad = bad
    r = run.run()
    assert not r.ok and word in r.reason and arm.stops == 1 and arm.width() == 0.1
    assert all(np.abs(b[1][-1] - HOME).max() < 0.6 for b in arm.log)


def test_policy_death_mid_run_stops(rig):
    arm, p, run = rig
    def die(path, grip):
        if p.asked > 2:
            raise ConnectionError("끊김")
        return path, grip
    p.bad = die
    r = run.run()
    assert not r.ok and "끊김" in r.reason and arm.stops == 1 and len(arm.log) == 2


@pytest.mark.parametrize("kind", ["push", "stop", "nan"])
def test_contact_and_stop_command_halt_in_the_middle_of_a_segment(rig, kind):
    arm, p, run = rig
    arm.fast, start = 1.0, arm.start_path
    def start_path(points, seconds):
        start(points, seconds)
        if kind == "push":
            arm.push = np.array([0, 0, 16.0])
        elif kind == "nan":
            arm.push = np.array([0, 0, np.nan])
        else:
            run.watch = lambda: "음성 정지"
    arm.start_path = start_path
    r = run.run()
    assert not r.ok and ("음성 정지" if kind == "stop" else "닿은") in r.reason and arm.stops == 1 and np.abs(arm.joints() - HOME).max() < 0.05


def test_slowly_growing_force_is_not_forgotten_between_segments(rig):
    arm, p, run = rig
    start = arm.start_path
    def start_path(points, seconds):
        arm.push = arm.push + [0, 0, 4.0]          # 구간마다 4N씩: 한 구간 기준으로는 안 걸린다
        start(points, seconds)
    arm.start_path, arm.fast = start_path, 5000.0
    arm.moving, real = (lambda n=[0]: (n.__setitem__(0, n[0] + 1), real())[1] or n[0] % 3 == 1), arm.moving
    r = run.run()
    assert not r.ok and "닿은" in r.reason


def test_empty_grip_not_open_not_home_and_old_photos(rig):
    arm, p, run = rig
    arm.held = 0.0007
    assert run.run().reason == "빈손이에요"
    for change, word in ((lambda a: setattr(a, "w", 0.02), "열려"), (lambda a: setattr(a, "q", HOME + 0.1), "홈")):
        a = MockJointArm(HOME)
        change(a)
        assert word in ActRun(copy.deepcopy(CFG), a, None, p).run().reason and a.log == []
    a = MockJointArm(HOME)
    assert "카메라" in ActRun(copy.deepcopy(CFG), a, lambda: (None, time.monotonic() - 1), p).run().reason and a.log == []


def test_gripper_flicker_after_closing_is_ignored_and_dropping_is_failure(rig):
    arm, p, run = rig
    p.bad = lambda path, grip: (path, grip * 0 + 1) if arm.width() < 0.05 else (path, grip)
    assert run.run().ok
    arm.q, arm.w, p.over = HOME.copy(), 0.1, False
    r2 = ActRun(copy.deepcopy(CFG), arm, run.camera, p)
    close = arm.close_gripper
    arm.close_gripper = lambda: (close(), setattr(p, "bad", lambda a, b: (setattr(arm, "w", 0.0007), (a, b))[1]))
    assert r2.run().reason == "올리다가 놓쳤어요"


def test_choose_stops_at_the_first_close():
    path, grip = np.cumsum(np.full((50, 6), 0.01), 0), np.ones(50)
    pts, shut = choose(path, grip, np.zeros(6), False, CFG["loop"])
    assert not shut and np.allclose([p[0] for p in pts], [0.05, 0.10, 0.15])
    grip[7:] = 0
    pts, shut = choose(path, grip, np.zeros(6), False, CFG["loop"])
    assert shut and np.allclose(pts[-1][0], 0.08)
    assert choose(path, grip, np.zeros(6), True, CFG["loop"])[1] is False


def test_too_fast_is_stopped(rig):
    arm, p, run = rig
    run.c["speed"]["tip_max"], arm.fast = 0.06, 8.0
    r = run.run()
    assert not r.ok and "빨리" in r.reason and arm.stops == 1


def test_person_can_refuse_each_segment(rig):
    arm, p, run = rig
    asked = []
    run.before = lambda text: asked.append(text) or ("그만" if len(asked) == 3 else "")
    r = run.run()
    assert r.reason == "그만" and len(arm.log) == 2 and len(asked) == 3


def test_unconfirmed_stop_is_reported_loudly(rig):
    arm, p, run = rig
    p.bad, arm.stop = lambda a, b: (a + 1.0, b), lambda: (_ for _ in ()).throw(RuntimeError("모름"))
    assert "비상정지" in run.run().reason
