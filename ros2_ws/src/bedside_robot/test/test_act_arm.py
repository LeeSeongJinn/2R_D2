"""실제 팔의 관절값 시각 (ROS 없이)."""
import time
from types import SimpleNamespace as N

import numpy as np

from bedside_robot.act_arm import ActArm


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
