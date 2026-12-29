"""기존 꽂기 방식을 시뮬에서 돌린다. 찾는 순서와 판단은 로봇이 쓰는 plug.py의 PlugRun._plug를 고치지 않고 그대로 부르고, 팔을 움직이는 부분만 시뮬 손끝으로 바꾼다."""
from __future__ import annotations

import types

import numpy as np
from hand import Hand

from bedside_robot import plug
from bedside_robot.act_run import Halt


class Opened(Exception):
    """어댑터를 놓았다. 꽂기는 여기까지다."""


class RulePlug(plug.PlugRun):
    def __init__(self, hand: Hand):                            # noqa: super().__init__은 집는 길을 만든다. 여기서는 꽂기만 한다
        self.h, self.c, self.over, self.end, self.tries = hand, hand.robot, [hand.robot["start_joints"]], 0.0, 0
        self.thing = {**hand.thing, "plug": {**hand.g, "socket": [0.0, 0.0, 0.0, 0.0]}}
        self.limit_s = hand.g["max_s"]

        def opened():
            raise Opened
        self.arm = types.SimpleNamespace(force=lambda: hand.force()[:3], joints=lambda: None, open_gripper=opened)

    def _tip(self, _):
        return np.array(self.h.w.at[:3]), 0.0

    def _go(self, points, text):
        pass

    def _slide(self, xy, z, text):
        self._stop_if()
        self.h.move((*xy, min(z, self.h.g["pin"] + 0.02), 0.0))

    def _down(self, xy, z, force, text):
        self._stop_if()
        return self.h.move((*xy, z, 0.0), force, self.force0)

    def _check_held(self, *_):
        pass

    def _near(self, *_):                                       # 시뮬은 구멍 바로 위에서 시작한다
        pass

    def _settle(self):                                         # 시뮬의 힘은 늦게 오지 않는다
        pass

    def _event(self, *_, **__):
        pass

    def _stop_if(self):
        if self.h.t > self.limit_s:
            raise Halt("시간이 다 됐어요")


def rule(hand: Hand) -> str:
    run = RulePlug(hand)
    try:
        run._plug()
    except Opened:
        return ""
    except Halt as e:                                          # Miss도 Halt다
        return str(e)
    finally:
        hand.tries = run.tries
    return "끝나지 않음"
