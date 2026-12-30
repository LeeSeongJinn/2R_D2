"""실제 팔의 관절값 시각 (ROS 없이)."""
import time
from types import SimpleNamespace as N

import numpy as np
import pytest

from bedside_robot.act_arm import ActArm
from bedside_robot.real_arm import RobotError


def test_joint_values_carry_the_time_they_were_measured():
    """읽기 서비스는 0.1초마다만 새 값이라, 읽은 시각으로 속도를 재면 가끔 두 배가 되어 헛멈춤이 났다 (2026-12-24)."""
    heard = {}
    node = N(create_subscription=lambda kind, name, call, depth: heard.update({name: call}))
    arm = ActArm(N(dr=N(get_current_posj=lambda: [0.0] * 6), a={"id": "dsr01"}), None, {})
    assert np.allclose(arm.joints_at()[1], 0)                                 # 아직 토픽이 없으면 읽은 값
    arm.listen(node)
    at = time.time() - 0.3
    names = ["joint_1", "joint_2", "joint_4", "joint_5", "joint_3", "joint_6"]                # 드라이버가 보내는 순서는 번호 순서가 아니다
    heard["/dsr01/joint_states"](N(name=names, position=[1, 2, 4, 5, 3, 6], header=N(stamp=N(sec=int(at), nanosec=int(at % 1 * 1e9)))))
    t, q = arm.joints_at()
    assert abs(time.monotonic() - t - 0.3) < 0.05 and q.tolist() == [1, 2, 3, 4, 5, 6]


class Dr:
    state, ret, motion = 1, 0, 0

    def __init__(self):
        self.sent = []

    def posj(self, *j):
        return list(j)

    def amovej(self, p, vel, acc, time):
        self.sent.append(("j", [p], vel, acc, time))
        return self.ret

    def amovesj(self, pts, vel, acc, time):
        self.sent.append(("sj", pts, vel, acc, time))
        return self.ret

    def get_robot_state(self):
        return self.state

    def check_motion(self):
        return self.motion


def rig(stop_ready=True):
    dr, halted, grips = Dr(), [], []
    real = N(dr=dr, a={"id": "dsr01", "joint_acc": 1.0, "start_wait_s": 0.5}, stop_client=N(service_is_ready=lambda: stop_ready), _halt_and_confirm=halted.append)
    return ActArm(real, N(open=lambda: grips.append("open"), close=lambda: grips.append("close")), {"joint": 0.5}), dr, halted, grips


def test_a_path_is_sent_in_degrees_with_its_time():
    arm, dr, _, _ = rig()
    a, b = np.full(6, 0.1), np.full(6, 0.2)
    arm.start_path([a, b], 2.0)
    arm.start_path([b], 1.0)                                                  # 점 하나는 amovesj가 받지 않는다
    assert [s[0] for s in dr.sent] == ["sj", "j"] and [s[4] for s in dr.sent] == [2.0, 1.0]
    assert np.allclose(dr.sent[0][1], np.degrees([a, b])) and np.allclose(dr.sent[1][1], np.degrees([b])) and np.allclose(arm.goal, [b])
    assert np.allclose(dr.sent[0][2:4], np.degrees([0.5, 1.0]))


@pytest.mark.parametrize("state", [0, 3, 5, 6, 7, 9])
def test_a_robot_that_stopped_by_itself_gets_no_command(state):
    arm, dr, _, grips = rig()
    dr.state = state
    for do in (lambda: arm.start_path([np.zeros(6)], 1.0), arm.close_gripper):
        with pytest.raises(RobotError, match="스스로 멈춘"):
            do()
    assert not dr.sent and not grips
    arm.open_gripper()                                                        # 끼인 손을 빼는 여는 명령은 막지 않는다
    assert grips == ["open"]


def test_it_does_not_start_without_a_way_to_stop_and_notices_a_refused_command():
    arm, dr, _, _ = rig(stop_ready=False)
    with pytest.raises(RobotError, match="정지 서비스"):
        arm.start_path([np.zeros(6)], 1.0)
    assert not dr.sent
    arm, dr, _, _ = rig()
    dr.ret = -1
    with pytest.raises(RobotError, match="받지 않았습니다"):
        arm.start_path([np.zeros(6)], 1.0)


def test_moving_and_stop_ask_the_driver():
    arm, dr, halted, grips = rig()
    assert not arm.moving()
    dr.motion = 2
    assert arm.moving()
    t = time.monotonic()
    arm.start_path([np.zeros(6)], 1.0)
    arm.stop()
    assert len(halted) == 1 and halted[0] >= t + 0.5                          # 출발이 늦을 수 있는 동안은 계속 서 있는지 본다
    arm.close_gripper()
    assert grips == ["close"]


def test_it_knows_how_long_the_controller_stretches_a_path():
    """실물 2026-12-30 12:57: 4.17초로 보낸 33칸(가장 큰 칸 약 2.1도)을 제어기가 8.6초로 늘렸고, 두 배를 넘었다며 멈췄다."""
    arm, dr, _, _ = rig()
    arm.arm.a["joint_acc"] = np.radians(20)
    path = [np.full(6, np.radians(2.14 * k)) for k in range(1, 34)]
    assert 8.6 < arm.takes(np.zeros(6), path) < 9.5
    arm.acc = np.radians(30)
    assert 8.6 < arm.takes(np.zeros(6), path) < 9.5                 # 가속도를 올려도 제어기의 시간은 줄지 않았다 (실물 2026-12-30)
    arm.start_path(path, 4.0)
    assert np.isclose(dr.sent[-1][3], 30)
