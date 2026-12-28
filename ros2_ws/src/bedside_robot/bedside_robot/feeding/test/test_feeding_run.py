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
    """홈을 오가지 않는다 (2026-12-28 사용자). 재는 자세에서 과자 위로 바로 내려가 쥐고, 들고 올라와 한 번 더 잰다."""
    seen, legs = [], []
    f, arm = setup(measure=lambda: (seen.append(arm.joints().copy()), MOUTH)[1])
    go = f._go
    f._go = lambda name, *a, **k: (legs.append(name), go(name, *a, **k))
    assert run(f)[0] == "handed"
    order = [n for i, n in enumerate(legs) if i == 0 or legs[i - 1] != n]       # 입 쪽 길은 guard.step마다 끊어 간다
    assert order[:7] == ["look", "back", "down", "up", "rise", "carry", "near"]
    assert "home" not in legs[:-1]
    assert np.abs(seen[0] - seen[1]).max() < 0.05                                  # 들기 전과 든 뒤 같은 자세에서 잰다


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


@pytest.mark.parametrize("kw, word", [({"mock": False}, "승인"), ({"mock": False, "approved": True}, "찾을 카메라")])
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
def test_comes_home_without_the_snack_when_it_cannot_measure(measure):
    def look():
        if measure == "안 보임":
            raise path.NoWay("얼굴이 안 보여요")
        return SimpleNamespace(point=MOUTH.point + [0.4, 0, 0], facing=MOUTH.facing)
    f, arm = setup(measure=look)
    res, msg, *_ = run(f)
    assert res == "missed" and home(f, arm) and not arm.grips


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


def test_head_moved_while_fetching_puts_it_back():
    box = {}
    f, arm = setup(heads=lambda: moving_heads(arm, lambda: "close" in box["arm"].grips)())
    box["arm"] = arm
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
