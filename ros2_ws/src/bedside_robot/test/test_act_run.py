"""학습한 모델 실행: 모델이나 장비가 이상할 때 멈추는지. 가짜 팔만 쓴다."""
import copy
import re
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from bedside_core.config import config_path, load_config
from bedside_core.safety import joint_path as jp
from bedside_robot.act_mock import MockJointArm
from bedside_robot.act_run import ActRun, Halt, choose, plan
from bedside_robot.tissue import Grasp, NoTissue

CFG = load_config(config_path(Path(__file__).resolve().parents[4], "act.yaml"))
SHORT = {**CFG["loop"], "use_steps": 15}
CFG["loop"].update(settle_s=0.0, poll_s=0.001, start_wait_s=0.02, frame_age_s=0.05)
CFG["speed"]["tip_max"] = CFG["speed"]["low"]["tip_max"] = 1e9          # 가짜 팔은 시험 시간을 줄이려고 빨리 움직인다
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
            arm.push = np.array([0, 0, CFG["force"]["travel"] + 1])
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
        arm.push = arm.push + [0, 0, 7.0]          # 구간마다 7N씩: 한 구간 기준으로는 안 걸린다
        start(points, seconds)
    arm.start_path, arm.fast = start_path, 5000.0
    run.c["force"]["total"] = 25.0                 # 다섯 구간이면 넘는 값으로 시험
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
    pts, shut = choose(path, grip, np.zeros(6), False, SHORT)
    assert not shut and np.allclose([p[0] for p in pts], [0.05, 0.10, 0.15])
    grip[7:] = 0
    pts, shut = choose(path, grip, np.zeros(6), False, SHORT)
    assert shut and np.allclose(pts[-1][0], 0.08)
    assert choose(path, grip, np.zeros(6), True, SHORT)[1] is False


def test_too_fast_is_stopped(rig):
    arm, p, run = rig
    run.c["speed"]["tip_max"], arm.fast = 0.15, 8.0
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


def test_going_down_away_from_the_box_is_stopped(rig):
    """2026-12-24 실물: 갑에서 15cm 옆으로 내려가 닫았는데 폭 검사는 통과했다."""
    arm, p, run = rig
    seen = []
    run.box = lambda q: seen.append(1) or None
    r = run.run()
    assert "보이지" in r.reason and not r.closed_at and jp.pose(arm.q, LINKS)[0][2] >= CFG["gate"]["below"]


@pytest.mark.parametrize("off,ok", [(0.0, True), (0.019, True), (0.09, False), (float("nan"), False)])
def test_box_position_only_decides_whether_to_stop(rig, off, ok):
    arm, p, run = rig
    twin = MockJointArm(HOME, fast=2000.0)
    end = ActRun(copy.deepcopy(run.c), twin, run.camera, Policy(twin)).run().closed_at
    run.box = lambda q: lambda xy: off + np.linalg.norm(xy - np.array(end[:2]))
    r = run.run()
    assert r.ok == ok and (ok or ("벗어난" in r.reason and not r.closed_at))


def test_every_segment_leaves_its_force_and_speed(rig):
    arm, p, run = rig
    r = run.run()
    assert r.ok and len(r.trace) == len(arm.log) and all(set(t) == {"to", "s", "push", "total", "tip", "limit", "path", "speeds", "forces"} for t in r.trace)
    assert all(np.allclose(t["path"][1:], np.degrees(sent), atol=0.01) for t, (_, sent, *_) in zip(r.trace, arm.log))      # 실제로 보낸 길이 남는다


def test_force_limit_is_low_only_near_the_tissue(rig):
    arm, p, run = rig
    r = run.run()
    below, lim = CFG["speed"]["low"]["below"], [(t["to"][2], t["limit"][0]) for t in r.trace]
    down = [f for (z, f), prev in zip(lim[1:], lim) if z < below and z < prev[0] - 0.005]
    assert down and set(down) == {CFG["force"]["down"]} and all(f == CFG["force"]["travel"] for z, f in lim if z > below + 0.05)


def test_it_always_looks_again_above_the_box_before_going_down():
    """모델이 높은 곳에서 닫는 데까지 한 번에 답해도, 갑 위에서 멈춘다. 가까이서는 닫는 데까지 한 번에 간다."""
    t = np.linspace(0, 1, 50)[:, None]
    path, grip = HIGH + (LOW - HIGH) * np.minimum(1, t * 1.5), np.where(t[:, 0] < 0.7, 1.0, 0.0)
    z = lambda q: jp.pose(q, LINKS)[0][2]  # noqa: E731
    pts, shut = plan(path, grip, HIGH, False, CFG)
    assert not shut and CFG["gate"]["below"] < min(z(q) for q in pts) < CFG["loop"]["look_z"]
    near = _straight(0.27)
    pts, shut = plan(near + (LOW - near) * np.minimum(1, t * 2), np.where(t[:, 0] < 0.5, 1.0, 0.0), near, False, CFG)
    assert shut and z(pts[-1]) == pytest.approx(0.150, abs=0.003)
    bad = path.copy()
    bad[3] = np.nan
    assert not np.isfinite(plan(bad, grip, HIGH, False, CFG)[0]).all() or jp.check(HIGH, plan(bad, grip, HIGH, False, CFG)[0], CFG["limits"]) == ""


def _grasp(dx=0.0, dy=0.0, turn=0.0):
    p = jp.pose(HIGH, LINKS)[0] + [0.05, 0, 0]
    return Grasp(p[0] + dx, p[1] + dy, 0.150, turn % np.pi, 0.165, 0.118)


@pytest.mark.parametrize("dx,dy,turn", [(0, 0, 0), (0.03, -0.02, 0.6), (-0.05, 0.05, 2.5)])
def test_it_closes_where_the_tissue_was_measured(rig, dx, dy, turn):
    """2026-12-24 실물: 모델만으로는 티슈에서 3cm 옆을 집었다."""
    arm, p, run = rig
    g, seen = _grasp(dx, dy, turn), []
    run.aim = lambda q: seen.append(jp.pose(q, LINKS)) or g
    r = run.run()
    assert r.ok, r.reason
    assert np.allclose(r.closed_at, [g.x, g.y, g.z], atol=0.002)
    assert all(CFG["aim"]["z"][0] <= z[2] <= CFG["aim"]["z"][1] and t <= CFG["aim"]["tilt"] for z, t in seen)
    axis = jp.frame(arm.joints(), LINKS)[1][:, 0]
    off = (np.arctan2(axis[1], axis[0]) - g.angle + np.pi / 2) % np.pi - np.pi / 2
    assert abs(off) < 0.02 and jp.pose(arm.joints(), LINKS)[0][2] >= CFG["done_z"]


def test_far_tissue_is_lifted_by_rule_without_asking_the_model(rig):
    """2026-12-24 실물 (551, 141): 똑바로 못 올리는 자리에서 모델이 올리다가 250mm/s로 튀어 멈췄다."""
    arm, p, run = rig
    near = np.array(jp.line(HIGH, [0.47, 0.12, 0.36], LINKS)[-1])
    p.ask = lambda img, q, width: (setattr(p, "asked", p.asked + 1), (q + (near - q) * np.linspace(0.02, 1, 50)[:, None], np.ones(50)))[1]
    run.aim = lambda q: Grasp(0.551, 0.1415, 0.154, 1.0038, 0.1779, 0.119)
    closed, shut = [], arm.close_gripper
    arm.close_gripper = lambda: (closed.append(p.asked), shut())
    r = run.run()
    assert r.ok, r.reason
    assert closed == [p.asked]                                   # 닫은 뒤로는 모델에 묻지 않았다
    tips = [jp.pose(q, LINKS)[0] for q in arm.log[-2][1]]
    assert max(np.linalg.norm(t[:2] - [0.551, 0.1415]) for t in tips) < 0.003 and tips[-1][2] >= CFG["home"]["clear_z"] - 0.001


def test_no_tissue_or_too_far_never_goes_down(rig):
    arm, p, run = rig
    def none(q):
        raise NoTissue("티슈가 갑 위로 20mm만 나와 있어요")
    run.aim = none
    r = run.run()
    assert "20mm" in r.reason and not r.closed_at and min(t["to"][2] for t in r.trace) >= CFG["aim"]["turn_z"] - 0.012
    arm.q, run2 = HOME.copy(), ActRun(copy.deepcopy(CFG), arm, run.camera, Policy(arm))
    run2.aim = lambda q: _grasp(0.3)
    r = run2.run()
    assert "떨어져" in r.reason and not r.closed_at


def test_measured_spot_outside_the_box_is_refused(rig):
    arm, p, run = rig
    run.aim, run.box = lambda q: _grasp(0.05), lambda q: lambda xy: 0.05
    r = run.run()
    assert "갑 밖으로" in r.reason and not r.closed_at


@pytest.mark.parametrize("when,word", [("moving", "숫자"), ("arrived", "도착하지")])
def test_joint_values_that_are_not_numbers_stop_instead_of_passing(rig, when, word):
    """NaN은 어떤 비교도 거짓이라, '크면 멈춤'으로 쓰면 그대로 지나간다."""
    arm, p, run = rig
    arm.fast, start, joints = 1.0 if when == "moving" else arm.fast, arm.start_path, arm.joints

    def go(points, seconds):
        start(points, seconds)
        if when == "moving":
            arm.joints_at = lambda: (time.monotonic(), np.full(6, np.nan))
        else:
            arm.joints = lambda: joints() * np.nan
    arm.start_path = go
    r = run.run()
    assert not r.ok and word in r.reason and arm.stops == 1 and len(arm.log) == 1


def test_a_bad_path_is_never_sent_even_if_the_caller_forgot_to_check(rig):
    arm, p, run = rig
    run.end, run.force0 = time.monotonic() + 9, arm.force()
    with pytest.raises(Halt, match="배운 범위"):
        run._move(HOME, [HOME + 0.5])
    assert arm.log == []


@pytest.mark.parametrize("change,word", [
    (lambda c: c["loop"].update(max_s=0.0), "너무 오래"), (lambda c: c["loop"].update(max_segments=2), "정한 횟수")])
def test_running_out_of_time_or_turns_is_a_failure(rig, change, word):
    arm, p, run = rig
    change(run.c)
    r = run.run()
    assert not r.ok and word in r.reason and arm.stops == 1


def test_a_stop_that_comes_while_asking_is_seen_before_anything_moves_or_closes(rig):
    """사진을 기다릴 때, 구간을 보내기 직전, 그리퍼를 닫기 직전에 온 정지."""
    arm, p, run = rig
    run.watch = lambda: "정지"
    assert run.run().reason == "정지" and p.asked == 0 and arm.log == []                  # 사진도 보내지 않는다

    a, said = MockJointArm(HOME, fast=2000.0), []
    run = ActRun(copy.deepcopy(CFG), a, lambda: (np.zeros((2, 2, 3), np.uint8), time.monotonic()), Policy(a), lambda: "정지" if said else "", before=lambda t: said.append(t) or "")
    assert run.run().reason == "정지" and a.log == []                                     # 물어본 사이에 왔다

    a = MockJointArm(LOW)
    run = ActRun(copy.deepcopy(CFG), a, None, None, lambda: "정지")
    run.end = time.monotonic() + 9
    with pytest.raises(Halt, match="정지"):
        run._close()
    assert a.width() == 0.1


def _mover(q=HIGH, **arm_kw):
    arm = MockJointArm(q, **{"fast": 2000.0, **arm_kw})
    run = ActRun(copy.deepcopy(CFG), arm, None, None)
    run.end, run.force0 = time.monotonic() + 9, arm.force()
    return arm, run


def test_an_arm_that_starts_late_is_waited_for_and_watched():
    """진짜 로봇은 명령을 받고 조금 뒤에 움직인다. 그동안 끝난 것으로 보면 감시 없이 움직이게 된다."""
    arm, run = _mover(fast=3.0)
    run.c["loop"]["start_wait_s"] = 0.3
    start, real, at = arm.start_path, arm.moving, []

    def late(points, seconds):
        at.append(time.monotonic())
        threading.Timer(0.1, lambda: start(points, seconds)).start()
    arm.start_path, arm.moving = late, lambda: real()
    goal = HIGH + [0.1, 0, 0, 0, 0, 0]
    run._move(HIGH, [goal])
    assert np.abs(arm.joints() - goal).max() < 0.01 and time.monotonic() - at[0] > 0.1

    arm.start_path = lambda points, seconds: None                                          # 끝내 움직이지 않는 로봇
    with pytest.raises(Halt, match="도착하지 못하고"):
        run._move(goal, [HIGH])


def test_a_move_that_never_ends_and_joints_that_stop_coming_halt():
    arm, run = _mover(fast=0.001)
    with pytest.raises(Halt, match="끝나지 않아요"):
        run._move(HIGH, [HIGH + [0.02, 0, 0, 0, 0, 0]])
    arm, run = _mover(fast=0.05)
    run.c["loop"]["joints_late_s"] = 0.2
    old = time.monotonic()
    arm.joints_at = lambda: (old, HIGH)
    with pytest.raises(Halt, match="관절값이 오지"):
        run._move(HIGH, [HIGH + [0.1, 0, 0, 0, 0, 0]])


def test_pushing_down_onto_the_box_stops_at_the_low_limit():
    """낮은 곳으로 내려갈 때는 total(40N)이 아니라 down(8N)에서 선다."""
    arm, run = _mover(_straight(0.20), fast=0.5)
    start = arm.start_path
    arm.start_path = lambda points, seconds: (start(points, seconds), setattr(arm, "push", np.array([0, 0, CFG["force"]["down"] + 1])))
    with pytest.raises(Halt, match="닿은"):
        run._move(arm.joints(), [_straight(0.19)])


@pytest.mark.parametrize("q,box,ok", [
    (LOW, None, True), (HIGH, None, False), (LOW + [0, 0, 0, 0, np.radians(7), 0], None, False), (LOW, 0.0, True), (LOW, 0.03, False)])
def test_it_closes_only_low_upright_and_over_the_box(q, box, ok):
    arm, run = _mover(q)
    if box is not None:
        run.box, run.outside = lambda q: None, lambda xy: box
    if ok:
        run._close()
    else:
        with pytest.raises(Halt):
            run._close()
    assert arm.grips == (["close"] if ok else [])


def test_a_path_made_by_rule_is_checked_and_asked_like_the_models():
    for points, before, word in ((None, "", "갈 수 없는"), ([HIGH + 0.5], "", "첫 움직임|범위"), ([HIGH + 0.01], "그만", "그만")):
        arm, run = _mover()
        run.before = lambda text, w=before: w
        with pytest.raises(Halt, match=word):
            run._go(points, "옮기기")
        assert arm.log == []


def test_it_measures_only_from_the_right_height_and_upright():
    for q in (_straight(0.31), HIGH + [0, 0, 0, 0, np.radians(14), 0]):
        arm, run = _mover(q)
        run.aim = lambda q: pytest.fail("이 자세에서는 재면 안 된다")
        z = jp.pose(q, LINKS)[0][2]
        if z < CFG["aim"]["turn_z"] + 0.01:
            with pytest.raises(Halt, match="바로 서지"):
                run._try_aim(q)
        else:
            assert run._try_aim(q) is False and "바로 서지" in run.unseen


@pytest.mark.parametrize("box,word", [(lambda q: None, "보이지 않아요"), (lambda q: lambda xy: 0.05, "갑 밖으로")])
def test_the_measured_spot_is_compared_with_the_box_before_going_there(box, word):
    arm, run = _mover()
    run.aim, run.box = lambda q: _grasp(), box
    with pytest.raises(Halt, match=word):
        run._try_aim(HIGH)
    assert arm.log == []


def test_no_way_up_after_closing_holds_still(monkeypatch):
    import bedside_robot.act_run as ar
    arm, run = _mover()
    run.aim = lambda q: _grasp()
    monkeypatch.setattr(ar, "rise", lambda now, cfg: None)
    with pytest.raises(Halt, match="위로 올릴 길"):
        run._try_aim(HIGH)
    assert arm.grips == ["close"]


def test_ctrl_c_stops_the_arm_and_is_not_swallowed(rig):
    arm, p, run = rig
    p.bad = lambda a, b: (_ for _ in ()).throw(KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        run.run()
    assert arm.stops == 1


CUP = np.radians([10.5, 13.1, 54.1, 0, 112.1, 107.1])            # 2026-12-29 실물에서 모델이 멈춘 자세: 휴지 갑이 아니라 컵 위 (428, 87, 342)mm


def _lost(rig, box, home=True, near=0.12):
    """모델은 늘 컵 위로만 가고, 갑은 box에 있어 near보다 가까이 서야 보인다."""
    arm, p, run = rig
    p.ask = lambda img, q, width: (setattr(p, "asked", p.asked + 1), (q + (CUP - q) * np.linspace(0.02, 1, 50)[:, None], np.ones(50)))[1]
    looks = []

    def aim(q):
        looks.append(jp.pose(q, LINKS)[0])
        if np.hypot(*(looks[-1][:2] - box)) > near:
            raise NoTissue("갑 전체가 안 보여요")
        return Grasp(*box, 0.150, 0.5, 0.165, 0.118)

    def find(q):
        find.center = np.array(box)
        return (lambda xy: float(np.hypot(*(np.asarray(xy) - box)) > 0.08)) if home or len(looks) else None
    find.center = None
    run.aim, run.box = aim, find
    return arm, run, looks


@pytest.mark.parametrize("box", [(0.58, -0.009), (0.50, -0.15), (0.35, -0.10), (0.43, 0.087)])
def test_when_the_model_goes_over_something_else_it_goes_where_the_box_was_seen_from_home(rig, box):
    arm, run, looks = _lost(rig, box)
    r = run.run()
    assert r.ok, r.reason
    assert np.allclose(r.closed_at[:2], box, atol=0.002)
    down = [t["to"] for t in r.trace if t["to"][2] < CFG["aim"]["turn_z"] - 0.012]
    assert all(np.hypot(t[0] - box[0], t[1] - box[1]) < 0.12 for t in down)      # 컵 위에서는 내려가지 않는다


@pytest.mark.parametrize("box,home,near", [((0.58, -0.009), False, 0.12), ((0.58, -0.009), True, 0.0), ((0.72, 0.0), True, 0.12)])
def test_box_not_seen_from_home_or_still_hidden_or_too_far_stops_without_going_down(rig, box, home, near):
    """홈에서 못 쟀거나, 가 봐도 안 보이거나, 팔이 안 닿으면 전처럼 그 자리에 선다. 두 번 찾아다니지 않는다."""
    arm, run, looks = _lost(rig, box, home, near)
    r = run.run()
    assert not r.ok and not r.closed_at and min(t["to"][2] for t in r.trace) >= CFG["aim"]["turn_z"] - 0.012 and r.segments < 8


def test_a_stop_on_the_way_to_the_seen_box_stops_there(rig):
    arm, run, looks = _lost(rig, (0.58, -0.009))
    going = run._to_seen
    run._to_seen = lambda: (setattr(run, "watch", lambda: "사람이 멈춤"), going())[1]
    r = run.run()
    assert not r.ok and "사람이 멈춤" in r.reason and not r.closed_at


def test_tissue_leaning_out_of_reach_says_how_far_to_pull_the_box():
    """실물 2026-12-29: 갑은 앞 59cm인데 휴지가 뒤로 누워 끝이 66cm. "갈 수 없는 자리예요"만 나왔다."""
    from bedside_robot.act_run import over, too_far
    now, g = np.radians([-8.5, 34.1, 22.0, 0, 123.9, 97.0]), Grasp(0.658, -0.099, 0.1535, 2.83, 0.169, 0.118)
    assert over(now, g, CFG) is None
    said = too_far(now, g, CFG)
    by = int(re.search(r"로봇 쪽으로 (\d+)cm", said)[1]) / 100
    k = 1 - by / np.hypot(g.x, g.y)
    assert "66cm" in said and 0.05 < by < 0.12 and over(now, Grasp(g.x * k, g.y * k, *[getattr(g, n) for n in ("z", "angle", "peak", "top")]), CFG)
