"""시선이 닿는 곳으로 카메라 돌리기 (aim.py, real_arm.look_at). 가짜 DSR로만 시험한다."""
import math
import threading
from pathlib import Path

import numpy as np
import pytest

from bedside_core.config import config_path, load_config
from bedside_core.safety import joint_path
from bedside_robot.aim import Aim, CannotAim
from bedside_robot.real_arm import RealArm, RobotError
from test_real_arm import CFG, Client, Dr, Req

ROOT = Path(__file__).resolve().parents[4]
ACT = load_config(config_path(ROOT, "act.yaml"))
HAND = np.load(config_path(ROOT, "perception.yaml").parent / "flange_to_cam.npy")
HOME = ACT["start_joints"]


def aim():
    return Aim(HOME, HAND, CFG["arm"]["tcp_length"], ACT["limits"], CFG["arm"]["aim_step"])


def test_camera_centre_lands_on_the_point():
    a = aim()
    c = a.center(HOME, 0.001)
    assert 0.2 < c[0] < 0.9 and abs(c[1]) < 0.45
    for move in ((0.05, 0.0), (0.0, 0.05), (0.04, -0.02)):
        p = c + [*move, 0]
        q = a.joints(p)
        assert np.abs(a.center(q, 0.001) - p).max() < 0.002 and not a.refuse(HOME, q)
        assert np.abs(joint_path.frame(q, ACT["limits"]["links"])[1] - joint_path.frame(HOME, ACT["limits"]["links"])[1]).max() < 1e-3


def test_far_point_is_partial_or_refused_never_outside_limits():
    a = aim()
    c = a.center(HOME, 0.001)
    ok = no = 0
    for x in np.arange(-0.6, 0.61, 0.15):
        for y in np.arange(-0.6, 0.61, 0.15):
            try:
                q = a.joints(c + [x, y, 0])
            except CannotAim:
                no += 1
                continue
            ok += 1
            assert joint_path.check(HOME, joint_path.split(HOME, [q], 0.02), ACT["limits"]) == ""
    assert ok > 10 and no > 0


def real(dr, a=None):
    return RealArm(dict(CFG["arm"], poll_s=0.001, stop_timeout_s=0.05, start_wait_s=0.03), dr, Client(dr), Req, a)


class At(Dr):
    """처음 자세를 아는 팔."""

    def __init__(self, q):
        super().__init__()
        self.at = np.degrees(q).tolist()

    def get_current_posj(self):
        return self.moves[-1][0] if self.moves else self.at


def test_look_at_moves_slowly_and_only_along_learned_joints():
    a = aim()
    p = a.center(HOME, 0.001) + [0.05, 0.05, 0]
    dr = At(HOME)
    arm = real(dr, a)
    assert arm.can_look_at(p) and arm.look_at(p, threading.Event())
    (j, vel, acc), = dr.moves
    assert np.abs(np.radians(j) - a.joints(p)).max() < 1e-9 and vel == pytest.approx(10, abs=0.01)
    dr = At([0, 0, math.pi / 2, 0, math.pi / 2, 0])                  # 배운 범위 밖에서 출발
    with pytest.raises(RobotError):
        real(dr, a).look_at(p, threading.Event())
    assert not dr.moves


def test_without_a_table_pose_gaze_is_refused():
    assert not real(At(HOME)).can_look_at((0.5, 0, 0))
    from bedside_robot.robot_node import _aim
    assert _aim(CFG["arm"], ROOT) is None                             # real.yaml의 테이블 자세는 아직 재지 않았다
    assert _aim(dict(CFG["arm"], look_joints={"table": HOME}), ROOT).joints(aim().center(HOME, 0.001)) is not None
