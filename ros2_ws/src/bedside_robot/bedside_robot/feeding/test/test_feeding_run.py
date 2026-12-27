"""먹여주기 전체 순서. 가짜 팔만 쓴다."""
import copy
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
MOUTH = SimpleNamespace(point=np.array([0.80, -0.70, 0.44]), facing=np.array([-0.574, 0.819, 0.0]))
HEAD = [list(MOUTH.point + [0.05, -0.08, 0.05])]


class Hold:
    def __init__(self, after=0.05, near=lambda: ""):
        self.after, self.near, self.end = after, near, float("inf")

    def begin(self, feeding=False, settle=0.0):
        assert feeding and settle > 0
        self.end = time.monotonic() + self.after

    def finished(self):
        return time.monotonic() > self.end

    def __call__(self):
        return self.near()


def setup(width=0.058, measure=lambda: MOUTH, heads=None, mock=True, **kw):
    c = copy.deepcopy(C)
    c.update(kw)
    arm = MockJointArm(c["start_joints"], held_width=width, fast=600.0)
    return Feeder(arm, c, measure, heads, mock), arm


def run(f, watch=lambda: "", hold=None):
    told, states = [], []
    return (*f.run(watch, told.append, states.append, hold or Hold()), told, states)


def home(f, arm):
    return np.abs(arm.joints() - f.c["start_joints"]).max() < 0.02 and arm.width() > 0.09


def test_whole_job_puts_the_holder_back():
    f, arm = setup()
    res, msg, told, states = run(f)
    assert (res, states) == ("handed", ["handover", "returning"]), msg
    assert arm.grips == ["close", "open"] and home(f, arm) and not f.done
    where = [path.joint_path.frame(q, C["limits"]["links"])[0] for q in (arm.log[4][0], )]
    assert np.isfinite(where).all()


def test_opens_only_where_it_picked_up():
    f, arm = setup()
    at, opened = [], arm.open_gripper
    arm.open_gripper = lambda: (at.append(path.joint_path.frame(arm.joints(), C["limits"]["links"])[0]), opened())
    assert run(f)[0] == "handed"
    assert len(at) == 1 and np.linalg.norm(at[0] - C["holder"]["at"]) < 0.005


def test_waits_until_time_is_up_and_for_people_to_leave():
    f, arm = setup(wait_s=0.1)
    t, near = time.monotonic(), []
    res = run(f, hold=Hold(9.0, lambda: near.append(1) or ("가까워요" if len(near) < 5 else "")))
    assert res[0] == "handed" and len(near) == 5 and time.monotonic() - t < 5


def test_stays_put_when_people_never_leave():
    f, arm = setup(wait_s=0.02, clear_s=0.05)
    res, msg, *_ = run(f, hold=Hold(0.0, lambda: "손이 가까이 있어요"))
    assert res == "gone" and "물러나지 않고" in msg and arm.grips == ["close"]
    assert f.recover(lambda text: True, lambda: "") and home(f, arm)


@pytest.mark.parametrize("kw, word", [({"mock": False}, "승인"), ({"mock": False, "approved": True}, "사람 감시")])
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


def test_empty_holder_place():
    f, arm = setup(width=0.001)
    res, msg, *_ = run(f)
    assert res == "missed" and "제자리에 없어요" in msg and home(f, arm)


def test_something_bigger_than_the_holder():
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


@pytest.mark.parametrize("n", range(1, 9))
def test_stop_at_any_moment_then_recover(n):
    """n번째 이동 중에 정지: 그 자리에 서고, 사람이 확인하면 온 길로 돌아와 홀더를 제자리에 둔다."""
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


def test_dropped_holder_stops():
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
    f, arm = setup(wait_s=0.02, clear_s=0.02)
    run(f, hold=Hold(0.0, lambda: "가까워요"))
    arm.q, n = arm.q + 0.2, len(arm.log)
    assert not f.recover(lambda text: True, lambda: "") and len(arm.log) == n
