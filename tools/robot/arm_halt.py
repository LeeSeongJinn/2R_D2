"""팔에 정지 명령을 보내고 정말 섰는지 본다. 팔을 움직이지 않는다. 섰으면 0, 확인하지 못하면 1.

    tools/robot/arm_run.sh tools/robot/arm_halt.py

start.sh가 통합 프로그램이 오류로 끝났을 때, 드라이버를 끄기 전에 부른다 (죽은 프로그램은 스스로 정지를 못 보냈을 수 있다).
비상정지를 대신하지 않는다. 그리퍼는 건드리지 않는다: 쥔 것은 쥔 채로 있다.
"""
from __future__ import annotations

import os
import sys
import time

STILL, WAIT_S = 0.001, 5.0      # 0.3초 동안 관절이 이만큼(rad)도 안 변하면 선 것. 이 시간 안에 확인되지 않으면 실패


def halt(stop, moving, joints, wait_s: float = WAIT_S, rest=time.sleep, now=time.monotonic) -> bool:
    """stop(): 정지를 보내고 받아들여졌는지. moving(): 움직이는지, 답이 없으면 None. joints(): 관절값, 없으면 None.
    정지가 받아들여진 뒤 이어서 두 번 서 있어야 True."""
    end, still = now() + wait_s, 0
    ok = stop()
    while now() < end:
        a = joints()
        rest(0.3)
        b = joints()
        if ok and moving() is False and a and b and max(abs(x - y) for x, y in zip(a, b)) < STILL:
            still += 1
            if still == 2:
                return True
        else:
            still = 0
            ok = stop() or ok
    return False


def main() -> int:
    import rclpy
    from bedside_robot.real_arm import DR_QSTOP
    from dsr_msgs2.srv import CheckMotion, MoveStop
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    rclpy.init()
    node, last = rclpy.create_node("arm_halt"), {}
    node.create_subscription(JointState, "/dsr01/joint_states", lambda m: last.update(q=list(m.position)), qos_profile_sensor_data)
    clients = {k: node.create_client(t, f"/dsr01/dsr_controller2/motion/{n}") for k, t, n in (("stop", MoveStop, "move_stop"), ("check", CheckMotion, "check_motion"))}
    ready = clients["stop"].wait_for_service(3.0)

    def ask(which, req):
        f = clients[which].call_async(req)
        rclpy.spin_until_future_complete(node, f, timeout_sec=1.0)
        return f.result() if f.done() else None

    def rest(s):
        end = time.monotonic() + s
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.02)

    def stop():
        r = ask("stop", MoveStop.Request(stop_mode=DR_QSTOP))
        return r is not None and r.success

    def moving():
        r = ask("check", CheckMotion.Request())
        return None if r is None or not r.success else r.status != 0
    ok = ready and halt(stop, moving, lambda: last.get("q"), rest=rest)
    print("  팔이 멈춘 것을 확인했습니다" if ok else "  ⚠ 팔이 멈췄는지 확인하지 못했습니다. 비상정지 버튼을 누르세요", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
