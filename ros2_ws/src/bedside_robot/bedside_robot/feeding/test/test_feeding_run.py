"""먹여주기 전체 순서. 가짜 팔만 쓴다."""
import copy
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bedside_robot.act_mock import MockJointArm
from bedside_robot.feeding import path
from bedside_robot.feeding.run import Feeder

ROOT = Path(__file__).resolve().parents[6]
C = path.settings(ROOT)
C["loop"].update(poll_s=0.002, start_wait_s=0.02)
C["find"].update(wait_s=0.0, tell_s=0.0)
for s in (C["speed"], C["speed"]["low"]):
    s["tip_max"] = 1e9                                   # 가짜 팔은 빨리 움직인다
MOUTH = SimpleNamespace(point=np.array([1.155, 0.00, 0.60]), facing=np.array([-1.0, 0.0, 0.0]))       # 책상 앞 끝 너머 정면 (feeding.yaml seat)
HEAD = [list(MOUTH.point + [0.05, -0.08, 0.05])]


class Hold:
    """done: 기다리기 시작한 뒤 이만큼 지나면 '다 됐어'(그만 먹을래). near(): 물러나면 안 되는 이유."""

    def __init__(self, done=9.0, near=lambda: ""):
        self.done, self.near, self.end = done, near, float("inf")

    def begin(self, feeding=False, settle=0.0):
        assert feeding and settle > 0
        self.end = time.monotonic() + self.done

    def finished(self):
        return time.monotonic() > self.end

    def __call__(self):
        return self.near()


def setup(width=0.015, measure=lambda: MOUTH, heads=None, mock=True, bite=lambda t: t > 0.02, find=None, **kw):
    """bite: 기다린 지 t초에 물고 당겼는지. 기본은 곧 문다. find: 찾은 과자 (x, y, 방향)."""
    c = copy.deepcopy(C)
    c.update(kw)
    arm = MockJointArm(c["start_joints"], held_width=width, fast=600.0)
    return Feeder(arm, c, measure, heads, mock, bite, find), arm


def run(f, watch=lambda: "", hold=None):
    told, states = [], []
    return (*f.run(watch, told.append, states.append, hold or Hold()), told, states)


def home(f, arm):
    return np.abs(arm.joints() - f.c["start_joints"]).max() < 0.02 and arm.width() > 0.09


def test_whole_job_hands_the_snack_and_goes_home():
    f, arm = setup()
    res, msg, told, states = run(f)
    assert (res, states) == ("handed", ["handover", "returning"]), msg
    assert arm.grips == ["close", "open"] and home(f, arm) and not f.done and f.served


def test_home_only_at_the_start_and_the_end():
    """홈을 오가지 않는다 (2026-12-28 사용자). 과자를 먼저 쥐고, 들고 올라와 얼굴을 잰다."""
    seen, legs = [], []
    f, arm = setup(measure=lambda: (seen.append(arm.joints().copy()), MOUTH)[1])
    go = f._go
    f._go = lambda name, *a, **k: (legs.append(name), go(name, *a, **k))
    assert run(f)[0] == "handed"
    order = [n for i, n in enumerate(legs) if i == 0 or legs[i - 1] != n]       # 입 쪽 길은 guard.step마다 끊어 간다
    assert order[:5] == ["above", "down", "up", "carry", "near"]
    assert "home" not in legs[:-1]
    assert path.joint_path.frame(seen[0], C["limits"]["links"])[0][2] > 0.5              # 처음 재는 곳은 과자를 들고 올라온 자리


def test_opens_only_at_the_mouth_after_a_bite():
    f, arm = setup()
    at, opened = [], arm.open_gripper
    arm.open_gripper = lambda: (at.append(path.joint_path.frame(arm.joints(), C["limits"]["links"])[0]), opened())
    assert run(f)[0] == "handed"
    assert len(at) == 1 and np.linalg.norm(at[0] - C["grip_at"]) > 0.3          # 그릇이 아니라 입 앞에서 연다


def test_no_bite_puts_the_snack_back_on_the_plate():
    f, arm = setup(wait_s=0.1, bite=lambda t: False)
    at, opened = [], arm.open_gripper
    arm.open_gripper = lambda: (at.append(path.joint_path.frame(arm.joints(), C["limits"]["links"])[0]), opened())
    res, msg, *_ = run(f)
    assert res == "missed" and "도로" in msg and home(f, arm) and arm.grips == ["close", "open"]
    assert np.linalg.norm(at[0] - C["grip_at"]) < 0.005                           # 쥐었던 자리에서만 연다


def test_saying_done_puts_the_snack_back():
    f, arm = setup(bite=lambda t: False)
    res, msg, *_ = run(f, hold=Hold(0.05))
    assert res == "missed" and home(f, arm) and not f.served


def test_bite_from_the_force_sensor():
    """bite가 없으면 사람 쪽으로 당긴 힘을 본다 (feeding.yaml pull)."""
    f, arm = setup(bite=None)
    hold = Hold()
    begin = hold.begin

    def pulled(**kw):
        begin(**kw)
        toward = path.joint_path.frame(arm.joints(), C["limits"]["links"])[1][:, 2]
        threading.Timer(0.05, lambda: setattr(arm, "push", toward * C["pull"]["n"] * 1.5 * C["pull"]["sign"])).start()
    hold.begin = pulled
    res, msg, *_ = run(f, hold=hold)
    assert res == "handed", msg


def test_waits_for_people_to_leave_after_letting_go():
    f, arm = setup()
    t, near = time.monotonic(), []
    res = run(f, hold=Hold(9.0, lambda: near.append(1) or ("가까워요" if len(near) < 5 else "")))
    assert res[0] == "handed" and len(near) == 5 and time.monotonic() - t < 15       # clear_s(60초)를 다 기다리지 않는다


def test_stays_put_when_people_never_leave():
    f, arm = setup(clear_s=0.05)
    res, msg, *_ = run(f, hold=Hold(9.0, lambda: "손이 가까이 있어요"))
    assert res == "gone" and "물러나지 않고" in msg and arm.grips == ["close", "open"]
    assert f.recover(lambda text: True, lambda: "") and home(f, arm)


@pytest.mark.parametrize("kw, word", [({"mock": False, "approved": False}, "승인"), ({"mock": False, "approved": True}, "찾을 카메라")])
def test_real_arm_needs_approval_and_guard(kw, word):
    f, arm = setup(**kw)
    res, msg, *_ = run(f)
    assert res == "refused" and word in msg and not arm.log and not arm.grips


def test_no_command_when_not_home_or_stopped():
    f, arm = setup()
    assert run(f, watch=lambda: "정지")[0] == "refused" and not arm.log
    arm.q = arm.q + 0.2
    assert run(f)[0] == "refused" and not arm.log


@pytest.mark.parametrize("measure", ["안 보임", "먼 자리"])
def test_puts_the_snack_back_and_comes_home_when_it_cannot_measure(measure):
    def look():
        if measure == "안 보임":
            raise path.NoWay("얼굴이 안 보여요")
        return SimpleNamespace(point=MOUTH.point + [0.4, 0, 0], facing=MOUTH.facing)
    f, arm = setup(measure=look)
    res, msg, *_ = run(f)
    assert res == "missed" and home(f, arm) and arm.grips == ["close", "open"]
    far = max(path.joint_path.frame(q, C["limits"]["links"])[0][0] for _, pts, _ in arm.log for q in pts)
    assert far < 0.60                                         # 사람 쪽으로는 가지 않는다


def test_no_snack_on_the_plate():
    f, arm = setup(width=0.001)
    res, msg, *_ = run(f)
    assert res == "missed" and "제자리에 없어요" in msg and home(f, arm)


def test_something_bigger_than_the_snack():
    f, arm = setup(width=0.080)
    res, msg, *_ = run(f)
    assert res == "halted" and arm.grips == ["close", "open"]


def moving_heads(f_arm, when):
    """when(팔)이 참이 된 뒤로 머리가 8cm 옮겨 있다."""
    return lambda: [list(np.array(HEAD[0]) + ([0, 0, 0.08] if when() else [0, 0, 0]))]


def test_two_cameras_that_disagree_put_the_snack_back():
    f, arm = setup(heads=lambda: [list(np.array(HEAD[0]) + [0, 0.6, 0])])
    res, msg, *_ = run(f)
    assert res == "missed" and "머리" in msg and home(f, arm) and arm.grips == ["close", "open"]


def test_head_moved_on_the_way_stops_there():
    said = []
    f, arm = setup(heads=lambda: moving_heads(None, lambda: "과자를 드릴게요" in said and time.monotonic() > box["t"])())
    box = {"t": 0.0}

    def say(text):
        said.append(text)
        if text == "과자를 드릴게요":
            arm.fast = 40.0
            box["t"] = time.monotonic() + 0.05
    res, msg = f.run(lambda: "", say, lambda s: None, Hold())
    assert res == "halted" and "머리" in msg and arm.stops and arm.grips == ["close"]
    before = len(arm.log)
    assert not f.recover(lambda text: False, lambda: "") and len(arm.log) == before      # 사람이 아니라고 하면 움직이지 않는다
    arm.fast = 600.0
    assert f.recover(lambda text: True, lambda: "") and home(f, arm)


@pytest.mark.parametrize("n", range(1, 11))
def test_stop_at_any_moment_then_recover(n):
    """n번째 이동 중에 정지: 그 자리에 서고, 사람이 확인하면 온 길로 돌아온다. 들고 있던 과자는 그릇에 도로 꽂는다."""
    f, arm = setup()
    go = arm.start_path

    def slow(points, seconds):
        arm.fast = 40.0 if len(arm.log) == n - 1 else 600.0
        go(points, seconds)
    arm.start_path, t = slow, {}

    def watch():
        if len(arm.log) == n:
            t.setdefault("at", time.monotonic())
        return "중지" if "at" in t and time.monotonic() - t["at"] > 0.01 else ""
    res, msg, *_ = run(f, watch)
    assert res in ("halted", "gone") and msg == "중지" and arm.stops
    assert (res == "gone") == f.served
    arm.start_path, arm.fast = go, 600.0
    assert f.recover(lambda text: True, lambda: "") and home(f, arm)
    assert arm.grips in ([], ["close", "open"])


def test_dropped_snack_stops():
    f, arm = setup()
    go = arm.start_path
    arm.start_path = lambda p, s: (go(p, s), setattr(arm, "w", 0.001) if len(arm.log) == 6 else None)
    res, msg, *_ = run(f)
    assert res == "halted" and "놓친" in msg


def test_touching_something_stops():
    f, arm = setup()
    go = arm.start_path
    arm.start_path = lambda p, s: (go(p, s), setattr(arm, "push", np.array([0, 15.0, 0])) if len(arm.log) == 6 else None)
    res, msg, *_ = run(f)
    assert res == "halted" and "닿은" in msg


def test_moved_by_hand_after_a_stop():
    f, arm = setup(clear_s=0.02)
    run(f, hold=Hold(9.0, lambda: "가까워요"))
    arm.q, n = arm.q + 0.2, len(arm.log)
    assert not f.recover(lambda text: True, lambda: "") and len(arm.log) == n


def watching(change):
    """든 채로 두 번째 잰 뒤부터 change(잰 횟수)로 입을 바꿔 주는 measure."""
    n = [0]

    def measure():
        n[0] += 1
        return change(n[0]) if n[0] > 2 else MOUTH
    return measure


@pytest.mark.parametrize("why, change", [
    ("움직이셨어요", lambda n: SimpleNamespace(point=MOUTH.point + [0, 0.08, 0], facing=MOUTH.facing)),
    ("너무 가까워요", lambda n: SimpleNamespace(point=MOUTH.point - [0.045, 0, 0], facing=MOUTH.facing)),     # 5cm 안쪽으로 다가와 서는 자리에서 13.5cm
    ("안 보여요", lambda n: (_ for _ in ()).throw(path.NoWay("얼굴을 못 찾았어요"))),
])
def test_wrist_camera_backs_off_and_puts_the_snack_back(why, change):
    """입 쪽으로 가는 중 손목 카메라로 다시 잰 입이 움직였거나 너무 가깝거나 안 보이면 물러나 과자를 접시에 도로 세운다 (2026-12-28)."""
    f, arm = setup(measure=watching(change))
    res, msg, *_ = run(f)
    assert res == "missed" and why in msg and home(f, arm) and arm.grips == ["close", "open"] and not f.served


def test_wrist_camera_measures_on_the_way():
    seen = []
    f, arm = setup(measure=lambda: (seen.append(1), MOUTH)[1])
    assert run(f)[0] == "handed"
    assert len(seen) >= 4                          # 들기 전, 든 뒤, 가는 중 두 번 넘게


def test_found_snack_is_used():
    found = (C["plate"]["at"][0] + 0.01, C["plate"]["at"][1] + 0.01, 5.0)
    f, arm = setup(find=lambda: found)
    at, closed = [], arm.close_gripper
    arm.close_gripper = lambda: (at.append(path.joint_path.frame(arm.joints(), C["limits"]["links"])[0]), closed())
    assert run(f)[0] == "handed"
    assert np.linalg.norm(at[0][:2] - found[:2]) < 0.003


@pytest.mark.parametrize("yaw", [-60.0, 40.0])
def test_a_snack_turned_either_way_is_gripped_along_it(yaw):
    """그리퍼는 앞뒤가 같다. -60도로 선 과자는 반 바퀴 돌린 120도로 쥔다 (그대로는 6번 관절 범위 밖)."""
    f, arm = setup(find=lambda: (*C["plate"]["at"], yaw))
    at, closed = [], arm.close_gripper
    arm.close_gripper = lambda: (at.append(path.joint_path.frame(arm.joints(), C["limits"]["links"])[1]), closed())
    assert run(f)[0] == "handed"
    x = at[0][:, 0]                                          # 그리퍼가 닫히는 방향은 과자의 얇은 쪽 (긴 쪽에 직각)
    assert abs(abs(x @ [math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0])) < 0.05


def test_a_snack_no_way_round_is_refused():
    f, arm = setup(find=lambda: (*C["plate"]["at"], -20.0))
    res, msg, *_ = run(f)
    assert res == "refused" and "돌려 세워" in msg and not arm.log


def test_snack_off_the_plate_is_refused():
    f, arm = setup(find=lambda: (C["plate"]["at"][0] + 0.2, 0.0, None))
    res, msg, *_ = run(f)
    assert res == "refused" and "접시" in msg and not arm.log


SPOT = (0.45, -0.03, -2.0, {"at": [0.45, -0.03], "radius": 0.09, "top": 0.0})


def test_scan_looks_from_above_then_does_the_same_job():
    """2026-12-28 사용자: 과자 위로 가서 재고, 홈에 들르지 않고 바로 얼굴을 보러 간다."""
    at, legs = [], []
    f, arm = setup(find=lambda: (at.append(arm.joints().copy()), SPOT)[1])
    f.scan, go = True, f._go
    f._go = lambda name, *a, **k: (legs.append(name), go(name, *a, **k))
    res, msg, _, _ = run(f)
    assert res == "handed", msg
    assert np.allclose(at[0], f.way()[-1], atol=0.01) and legs[:4] == ["scan", "above", "down", "up"] and home(f, arm)
    q = [p for _, pts, _ in arm.log for p in pts]
    assert np.where([np.abs(p - f.c["start_joints"]).max() < 0.02 for p in q])[0][1:].min() > len(q) * 0.8      # 홈은 떠난 첫 점과 맨 끝에만


@pytest.mark.parametrize("error", [path.NoWay("과자가 안 보여요"), RuntimeError("카메라가 끊겼어요")])
def test_scan_that_finds_nothing_goes_home_without_going_to_the_person(error):
    def find():
        raise error
    f, arm = setup(find=find)
    f.scan = True
    res, msg, _, _ = run(f)
    assert (res, msg) == ("missed", str(error)) and arm.grips == [] and home(f, arm)


def test_scan_does_not_start_before_approval():
    f, arm = setup(find=lambda: SPOT, mock=False, approved=False)
    f.scan = True
    res, msg, _, _ = run(f)
    assert res == "refused" and "승인" in msg and not arm.log


def test_stop_is_heard_while_the_gripper_closes():
    f, arm = setup(find=lambda: SPOT)
    arm.g, stop = SimpleNamespace(on_width=None), []
    arm.close_gripper = lambda: (stop.append(1), arm.g.on_width(0.05))
    res, msg, _, _ = run(f, watch=lambda: "사람이 멈춤" if stop else "")
    assert (res, msg) == ("halted", "사람이 멈춤") and arm.g.on_width is None and arm.stops


def at(x, y, z=0.60):
    a = math.atan2(-y, -x)                                   # 로봇 쪽을 본다
    return SimpleNamespace(point=np.array([x, y, z]), facing=np.array([math.cos(a), math.sin(a), 0.0]))


@pytest.mark.parametrize("x, y", [(1.00, 0.0), (1.08, -0.20), (1.08, 0.25), (1.15, 0.12)])
def test_goes_to_where_the_person_sits(x, y):
    """2026-12-28 사용자: 사람이 맞추는 게 아니라 로봇이 찾아와야 한다. 입 앞 거리는 어디서나 같다."""
    m = at(x, y)
    f, arm = setup(measure=lambda: m)
    res, msg, _, _ = run(f)
    assert res == "handed", msg
    ends = np.array([p for _, pts, _ in arm.log for p in path.tips(pts, f.c)])
    near = np.linalg.norm(ends - m.point, axis=1).min()
    assert f.c["stop"]["gap"] - 0.01 < near < f.c["stop"]["gap"] + 0.06


def test_waits_and_tells_where_to_move():
    """못 가는 자리면 돌아가지 않고 과자를 든 채 서서 알린다. 옮기면 이어 간다."""
    n = []

    def measure():
        n.append(1)
        return at(1.25, 0.0) if len(n) <= 3 else MOUTH
    f, arm = setup(measure=measure)
    f.c["find"]["wait_s"] = 5.0
    res, msg, told, _ = run(f)
    assert res == "handed", msg
    assert any("앞으로" in s and "옮겨" in s for s in told) and arm.grips == ["close", "open"]


def test_gives_up_when_nobody_comes_and_stops_when_told_while_waiting():
    def nobody():
        raise path.NoWay("얼굴이 안 보여요")
    f, arm = setup(measure=nobody)
    f.c["find"]["wait_s"] = 0.05
    assert run(f)[:2] == ("missed", "얼굴이 안 보여요") and home(f, arm)
    n = []
    f, arm = setup(measure=lambda: (n.append(1), nobody())[1])
    f.c["find"]["wait_s"] = 5.0
    assert run(f, watch=lambda: "사람이 멈춤" if len(n) > 2 else "")[:2] == ("halted", "사람이 멈춤") and arm.stops


def test_advice_is_from_the_seated_persons_side():
    assert path.advice([1.12, 0.0, 0.60], C) == ""
    assert "앞으로" in path.advice([1.25, 0.0, 0.60], C) and "뒤로" in path.advice([0.90, 0.0, 0.60], C)
    assert "왼쪽" in path.advice([1.12, 0.30, 0.60], C) and "오른쪽" in path.advice([1.12, -0.30, 0.60], C)


class Eyes:
    """움직이는 동안 잰 입을 지어내는 Follow. at(손끝 x) → 입 자리 또는 None(못 잼)."""

    def __init__(self, arm, at):
        self.arm, self.at, self.on, self.good = arm, at, False, []

    def start(self):
        self.on, self.good = True, []

    def stop(self):
        self.on = False

    def recent(self):
        p = self.at(path.joint_path.frame(self.arm.q, C["limits"]["links"])[0][0])
        if p is not None:
            self.good = [*self.good, (time.monotonic(), np.asarray(p, float))][-3:]
        return list(self.good)


def moves(f):
    legs, go = [], f._go
    f._go = lambda name, *a, **k: (legs.append(name), go(name, *a, **k))
    return legs


def smooth(at, measure=lambda: MOUTH, **kw):
    f, arm = setup(measure=measure, **kw)
    arm.fast, f.c["loop"]["start_wait_s"] = 40.0, 0.5
    f.follow = Eyes(arm, at)
    return f, arm


def test_goes_to_the_mouth_without_stopping():
    """2026-12-28 사용자: 얼굴로 다가올 때 중간중간 멈추지 않게. 입 쪽 길은 carry와 near 한 번씩이고, 서서 재는 것은 처음 한 번뿐."""
    n = []
    f, arm = smooth(lambda x: MOUTH.point, measure=lambda: (n.append(1), MOUTH)[1])
    legs = moves(f)
    res, msg, _, _ = run(f)
    assert res == "handed", msg
    assert legs[:6] == ["above", "down", "up", "carry", "near", "turn"] and len(n) == 1 and arm.stops == 0
    assert not f.follow.on and home(f, arm)


def test_not_seeing_the_face_on_the_way_stops_within_a_step_and_measures_standing():
    n = []
    f, arm = smooth(lambda x: None, measure=lambda: (n.append(1), MOUTH)[1])
    legs = moves(f)
    res, msg, _, _ = run(f)
    assert res == "handed", msg
    assert legs.count("carry") > 3 and len(n) > 4 and arm.stops >= f.c["guard"]["pauses"]


def test_person_moving_on_the_way_stops_and_backs_off():
    moved = SimpleNamespace(point=MOUTH.point + [0, 0.08, 0], facing=MOUTH.facing)
    f, arm = smooth(lambda x: moved.point if x > 0.65 else MOUTH.point)
    tip = lambda: path.joint_path.frame(arm.q, C["limits"]["links"])[0][0]
    f.measure = lambda: moved if tip() > 0.65 else MOUTH
    res, msg, _, _ = run(f)
    assert res == "missed" and "움직이셨" in msg and arm.stops and home(f, arm)
    far = max(path.joint_path.frame(q, C["limits"]["links"])[0][0] for q in [s for s, _, _ in arm.log])
    assert far < 0.75                                         # 움직인 것을 본 뒤 곧 섰다


def test_one_bad_reading_only_pauses_and_goes_on():
    f, arm = smooth(lambda x: MOUTH.point + [0, 0.10 if 0.60 < x < 0.64 else 0, 0])
    res, msg, _, _ = run(f)
    assert res == "handed", msg


def test_stop_and_touch_still_halt_on_the_smooth_way():
    f, arm = smooth(lambda x: MOUTH.point)
    tip = lambda: path.joint_path.frame(arm.q, C["limits"]["links"])[0]
    res, msg, _, _ = run(f, watch=lambda: "사람이 멈춤" if tip()[0] > 0.65 else "")
    assert (res, msg) == ("halted", "사람이 멈춤") and arm.w < 0.05
    f, arm = smooth(lambda x: MOUTH.point)
    arm.force = lambda: np.array([0, 0, 12.0 if arm.path is not None and 0.70 < path.joint_path.frame(arm.q, C["limits"]["links"])[0][0] < 0.72 else 0.0])
    res, msg, _, _ = run(f)
    assert res == "halted" and "닿은" in msg


def test_slow_drift_is_not_a_touch_but_the_limit_is_the_same():
    """이어서 가도 힘의 기준은 전처럼 6cm마다 새로 잡는다. 한계 10N은 그대로."""
    from bedside_robot.feeding.run import _Rebase
    arm = SimpleNamespace(q=0.0, joints=lambda: arm.q, force=lambda: np.array([0, 0, arm.f]), f=0.0, name="x")
    frame = path.joint_path.frame
    path.joint_path.frame = lambda q, links: (np.array([q, 0, 0]), None)
    try:
        r = _Rebase(arm, None, 0.06)
        first, most = r.force(), 0.0
        for i in range(100):
            arm.q, arm.f = i * 0.005, i * 0.15                # 0.5m에 15N 천천히
            most = max(most, np.linalg.norm(r.force() - first))
        assert most < 3.0 and r.name == "x"
        arm.f += 11.0                                         # 갑자기 11N
        assert np.linalg.norm(r.force() - first) > 10.0
    finally:
        path.joint_path.frame = frame


def test_joints_at_the_moment_of_the_picture():
    from bedside_robot.feeding.follow import joints_when
    heard = [(10 + i * 0.01, np.full(6, i * 0.001)) for i in range(100)]
    assert np.allclose(joints_when(heard, 10.255), 0.0255)
    assert joints_when(heard, 9.9) is None and joints_when(heard, 11.2) is None and joints_when([], 1.0) is None


def test_joined_legs_take_a_new_force_base_where_they_used_to_stop():
    """합친 구간: 들기는 접시에서 뗀 뒤 한 번, 입 쪽을 오가는 길은 6cm마다. 끝나면 남지 않는다."""
    f, arm = smooth(lambda x: MOUTH.point)
    seen, move = [], f._move
    f._move = lambda *a, **k: (seen.append(f.rebase), move(*a, **k))[1]
    assert run(f)[0] == "handed" and f.rebase is None
    step = f.c["guard"]["step"]
    assert seen[0] is None and seen[1] is None                # 과자 위로, 내려가기
    assert seen[2][1] == 1 and abs(seen[2][0] - 0.045) < 0.01
    assert seen[3] == seen[4] == (step,) and seen[5] is None and seen.count((step,)) >= 4


@pytest.mark.parametrize("mouth", [(1.10, -0.06, 0.57), (1.155, 0.0, 0.60), (1.16, 0.06, 0.64)])
def test_home_from_every_place_without_knowing_the_way_it_came(mouth):
    """먹이다 멈춘 뒤 프로그램을 다시 켜면 온 길을 모른다. 손을 눕힌 자세마다 홈으로 가지 못했다 (실물 2026-12-30)."""
    there = SimpleNamespace(point=np.array(mouth), facing=MOUTH.facing)
    f, arm = setup(measure=lambda: there, find=lambda: (0.47, 0.0, None))
    f.scan, stops, go = True, {}, f._go
    f._go = lambda name, *a, **k: (go(name, *a, **k), stops.update({name: arm.joints().copy()}))
    assert run(f)[0] == "handed" and {"scan", "above", "down", "up", "carry", "near", "turn"} <= set(stops)
    for name, q in stops.items():
        again = MockJointArm(q, held_width=0.015, fast=600.0)
        tip = path.joint_path.frame(q, C["limits"]["links"])[0]
        g = Feeder(again, f.c, None)
        away, _ = path.homeward(q, f.c)
        assert all(path.joint_path.frame(p, C["limits"]["links"])[0][0] <= tip[0] + 0.003 for p in away), name      # 사람 쪽으로 가지 않는다
        assert g.homeward(lambda: "") == "" and g._home() and again.grips == [], name


def test_home_without_the_way_stops_when_told():
    f, arm = setup()
    was = arm.joints().copy()
    assert f.homeward(lambda: "사람이 멈춤") == "사람이 멈춤" and np.allclose(arm.joints(), was)
