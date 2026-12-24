"""건네주기 (give.py): 가짜 팔만 쓴다. 사람이 당겨야만 열고, 멈춤·시간 초과면 그 자리에 서는지."""
import copy
import threading
import time
from pathlib import Path

import numpy as np

from bedside_core.config import config_path, load_config
from bedside_core.safety import joint_path as jp
from bedside_robot.act_mock import MockJointArm
from bedside_robot.give import DOWN, give, reachable, slow_cfg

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
