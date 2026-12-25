"""건네주기 (give.py): 가짜 팔만 쓴다. 사람이 당겨야만 열고, 멈춤·시간 초과면 그 자리에 서는지."""
import copy
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from bedside_core.config import config_path, load_config
from bedside_core.safety import joint_path as jp
from bedside_robot.act_mock import MockJointArm
from bedside_robot.give import DOWN, Straight, carry_path, give, reachable, slow_cfg

CFG = load_config(config_path(Path(__file__).resolve().parents[4], "act.yaml"))
CFG["loop"].update(poll_s=0.001, start_wait_s=0.02)
for s in (CFG["speed"], CFG["speed"]["low"], CFG["give"]):
    s["tip_max"] = 1e9                     # 가짜 팔은 시험 시간을 줄이려고 빨리 움직인다
CFG["give"].update(after_open_s=0.01)
LINKS = CFG["limits"]["links"]


def held_arm():
    """티슈를 뽑아 든 자세 (갑 위, 아래를 봄)의 가짜 팔."""
    q = jp.reach(np.array(CFG["start_joints"]), CFG["fetch"]["mock"]["box"], DOWN, LINKS)
    arm = MockJointArm(q, fast=500.0)
    arm.close_gripper()
    arm.grips.clear()
    return arm


def pull_after(arm, s, n=None):
    n = CFG["give"]["lift_n"] + 1 if n is None else n
    threading.Timer(s, lambda: setattr(arm, "push", np.array([0, 0, n * CFG["give"]["up_sign"]], float))).start()


def test_give_point_is_reachable():
    assert reachable(CFG) == ""


def test_slow_cfg_only_lowers():
    c = slow_cfg(CFG)
    assert c["force"]["travel"] <= CFG["force"]["travel"] and c["force"]["travel"] <= CFG["give"]["force_n"]
    assert c["speed"]["tip"] <= CFG["give"]["tip"] and c["speed"]["joint"] <= CFG["speed"]["joint"]


def test_hands_over_when_pulled_then_goes_home():
    arm = held_arm()
    r = give(arm, CFG, waiting=lambda: pull_after(arm, 0.05))
    assert r.ok and r.released and arm.grips == ["open"], r.reason
    assert np.abs(arm.joints() - CFG["start_joints"]).max() < CFG["loop"]["start_tol"]
    tip = jp.pose(arm.log[0][1][-1], LINKS)[0]
    assert np.allclose(tip, CFG["give"]["xyz"], atol=0.005)          # 첫 이동이 건네줄 곳에서 끝난다


def test_a_pull_that_comes_with_the_word_counts():
    """받으라는 말이 떨어지자마자 당겨도 놓는다. 당긴 힘을 기준으로 삼으면 30초 동안 놓지 않는다."""
    arm, c = held_arm(), copy.deepcopy(CFG)
    c["give"]["wait_s"] = 0.5
    r = give(arm, c, waiting=lambda: setattr(arm, "push", np.array([0, 0, (c["give"]["lift_n"] + 1) * c["give"]["up_sign"]], float)))
    assert r.ok and r.released, r.reason


def test_wrist_turns_a_little_when_it_would_run_out_of_range():
    """물건의 방향에 따라 손목이 끝 가까이 돌아간 채 집는다. 그대로 옮기면 범위를 벗어나는 자세에서도 건넨다."""
    lo, hi = (np.array(CFG["limits"][k]) for k in ("joint_min", "joint_max"))
    q = jp.reach(np.array(CFG["start_joints"]), [0.45, 0.18, 0.16], DOWN, LINKS)
    tight = [q + [0, 0, 0, 0, 0, d - q[5]] for d in (lo[5] + 0.03, hi[5] - 0.03)]
    stuck = [t for t in tight if isinstance(carry_path(t, CFG), str)]
    assert stuck
    for now in stuck:
        pts = Straight().there(now, CFG)
        assert not isinstance(pts, str) and jp.check(now, pts, CFG["limits"]) == ""
        assert np.allclose(jp.frame(pts[-1], LINKS)[0], CFG["give"]["xyz"], atol=1e-3)


def test_small_or_sideways_push_does_not_open():
    arm = held_arm()
    c = copy.deepcopy(CFG)
    c["give"]["wait_s"] = 0.3
    pull_after(arm, 0.0, n=c["give"]["lift_n"] * 0.5)
    r = give(arm, c)
    assert not r.ok and r.stage == "wait" and not r.released and arm.grips == []
    assert "받지 않았어요" in r.reason and len(arm.log) == 1              # 건네줄 곳까지만 가고 그 자리에 선다


def test_wrong_sign_does_not_open():
    arm = held_arm()
    c = copy.deepcopy(CFG)
    c["give"]["wait_s"] = 0.3
    pull_after(arm, 0.0, n=-(c["give"]["lift_n"] + 2))                 # 아래로 누름
    r = give(arm, c)
    assert not r.ok and not r.released and arm.grips == []


def test_a_gripper_that_does_not_open_never_pulls_the_hand_along():
    """열라고 했는데 안 열리면 그 자리에 선다. 전에는 쥔 채로 홈으로 가며 "건네드렸어요"라고 했다 (2026-12-25 고장 넣기 시험)."""
    arm = held_arm()
    arm.open_gripper = lambda: arm.grips.append("open")
    r = give(arm, CFG, waiting=lambda: pull_after(arm, 0.05))
    assert not r.ok and not r.released and "열리지 않" in r.reason and r.stage == "open" and len(arm.log) == 1


@pytest.mark.parametrize("wide, gone", ((0.1, True), (0.03, False)))
def test_stop_right_after_opening_still_counts_as_given(wide, gone):
    """막 연 뒤에 멈춰도, 열렸으면 받은 것으로 남긴다 (마신 양을 적게 세지 않게)."""
    arm = held_arm()
    arm.open_gripper = lambda: (arm.grips.append("open"), setattr(arm, "w", wide))
    r = give(arm, CFG, watch=lambda: "멈춤" if arm.grips else "", waiting=lambda: pull_after(arm, 0.05))
    assert not r.ok and r.stage == "open" and r.released is gone


def test_stop_while_waiting_keeps_holding():
    arm = held_arm()
    why = {"v": ""}
    threading.Timer(0.1, lambda: why.update(v="중지 버튼을 눌렀어요")).start()
    r = give(arm, CFG, watch=lambda: why["v"])
    assert not r.ok and r.reason == "중지 버튼을 눌렀어요" and not r.released and arm.grips == [] and arm.stops >= 1


def test_stop_before_moving_sends_nothing():
    arm = held_arm()
    r = give(arm, CFG, watch=lambda: "중지 버튼을 눌렀어요")
    assert not r.ok and arm.log == [] and arm.grips == []


def test_unreachable_point_sends_nothing():
    arm = held_arm()
    c = copy.deepcopy(CFG)
    c["give"]["xyz"] = [1.5, -0.3, 0.25]
    r = give(arm, c)
    assert not r.ok and "닿지" in r.reason and arm.log == [] and arm.grips == []


def test_bump_while_carrying_stops():
    arm = held_arm()
    arm.fast = 2.0
    arm.seconds = 1.0
    go = arm.start_path                                               # 출발한 바로 뒤에 부딪힌다. 시간으로 맞추면 길 계산이 느린 날에 출발 전 힘이 기준이 되어 못 잡는다
    arm.start_path = lambda *a: (go(*a), setattr(arm, "push", np.array([CFG["give"]["force_n"] + 5, 0, 0], float)))
    t = time.monotonic()
    r = give(arm, CFG)
    assert not r.ok and "닿은" in r.reason and r.stage == "carry" and arm.grips == [] and time.monotonic() - t < 5


def test_a_stop_at_the_very_moment_of_the_pull_keeps_holding():
    arm, why = held_arm(), {"v": ""}

    def waiting():
        force = arm.force

        def pulled():
            why["v"] = "정지"                                          # 당김을 읽는 사이에 정지가 왔다
            return np.array([0, 0, (CFG["give"]["lift_n"] + 1) * CFG["give"]["up_sign"]], float)
        n = []
        arm.force = lambda: pulled() if len(n) else (n.append(1), force())[1]        # 처음 한 번은 기준값
    r = give(arm, CFG, watch=lambda: why["v"], waiting=waiting)
    assert r.reason == "정지" and arm.grips == [] and not r.released


def test_a_broken_force_sensor_while_waiting_stops():
    arm = held_arm()
    r = give(arm, CFG, waiting=lambda: threading.Timer(0.05, lambda: setattr(arm, "push", np.full(3, np.nan))).start())
    assert not r.ok and "힘 센서" in r.reason and arm.grips == [] and r.stage == "wait"


@pytest.mark.parametrize("stop", [False, True])
def test_it_waits_for_the_hand_to_leave_and_never_backs_into_it(stop):
    c = copy.deepcopy(CFG)
    c["give"]["clear_s"] = 5.0 if stop else 0.15
    arm, asked = held_arm(), []
    r = give(arm, c, watch=lambda: "정지" if stop and len(asked) > 3 else "", waiting=lambda: pull_after(arm, 0.02), clear=lambda: asked.append(1) or "손이 가까이 있어요")
    assert not r.ok and r.released and len(arm.log) == 1 and len(asked) > 1        # 건네줄 곳까지만 갔고 물러나지 않았다
    assert r.reason == "정지" if stop else "물러나지 않고" in r.reason
    left = iter(["손이 가까이 있어요"] * 5)
    arm = held_arm()
    r = give(arm, CFG, waiting=lambda: pull_after(arm, 0.02), clear=lambda: next(left, ""))
    assert r.ok and next(left, None) is None


class Blocked(Straight):
    def __init__(self, **kw):
        self.kw = kw

    def ready(self, cfg):
        return self.kw.get("ready") or super().ready(cfg)

    def there(self, now, cfg):
        return self.kw.get("there") or super().there(now, cfg)

    def home(self, now, cfg):
        return self.kw.get("home") or super().home(now, cfg)


@pytest.mark.parametrize("kw,moves,released", [(dict(ready="막힘"), 0, False), (dict(there="막힘"), 0, False), (dict(home="막힘"), 1, True), (dict(home=[[np.full(6, 9.0)]]), 1, True)])
def test_a_blocked_way_is_never_forced(kw, moves, released):
    arm = held_arm()
    r = give(arm, CFG, waiting=lambda: pull_after(arm, 0.02), way=Blocked(**kw))
    assert not r.ok and r.released is released and len(arm.log) == moves and ("막힘" in r.reason or "home" in kw)


def test_other_things_block_the_straight_way_both_ways():
    from bedside_core.safety.body import Post
    arm, c = held_arm(), copy.deepcopy(CFG)
    side = load_config(config_path(Path(__file__).resolve().parents[4], "side.yaml"))
    c.update({k: v for k, v in side.items() if k not in c})
    now = arm.joints()
    pts = Straight().there(now, c)
    x, y, _ = jp.pose(pts[len(pts) // 2], LINKS)[0]
    c["others"] = [Post("컵", float(x), float(y), 0.05, 0.0, 0.40, round=True)]
    assert isinstance(Straight().there(now, c), str)
    r = give(arm, c)
    assert not r.ok and arm.log == [] and arm.grips == []


def test_ctrl_c_while_handing_over_stops_and_is_not_swallowed():
    arm = held_arm()
    with pytest.raises(KeyboardInterrupt):
        give(arm, CFG, waiting=lambda: (_ for _ in ()).throw(KeyboardInterrupt))
    assert arm.stops == 1 and arm.grips == []
