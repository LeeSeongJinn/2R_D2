"""그리퍼(RG2) 폭을 토픽으로 낸다. 읽기만 하고 그리퍼를 움직이지 않는다. arm_driver.sh가 드라이버와 함께 켜고, 드라이버가 꺼지면 스스로 끝난다.

  /dsr01/gripper/joint_states   sensor_msgs/JointState, name=rg2_width, position=손끝 사이 폭(m)

그리퍼는 팔과 다른 장치(192.168.1.1)라서 두산 드라이버의 토픽에는 없다. 집기 프로그램(real_trial.py 등)과 동시에 연결해도 된다
(확인함: 2026-12-24, 두 곳에서 같이 읽어 오류 0번, 집기 프로그램 쪽 읽기 11.4 → 11.5ms). 읽지 못하면 값을 내지 않고 다시 연결한다.
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "ros2_ws/src" / p) for p in ("bedside_robot", "bedside_core")]
RETRY_S = 2.0            # 읽지 못했을 때 다시 연결하기까지


class Reader:
    """connect()는 bedside_robot.rg2.Rg2를 돌려준다. 여기서는 폭 읽기만 쓴다."""
    def __init__(self, connect):
        self.connect, self.g, self.error = connect, None, ""

    def width(self):
        """폭(m). 읽지 못하면 None이고 다음에 새로 연결한다."""
        try:
            self.g = self.g or self.connect()
            return self.g.width()
        except Exception as e:           # 연결 끊김, 응답 없음, 선 빠짐: 종류와 상관없이 값을 내지 않는다
            self.error = str(e)
            if self.g:
                self.g.cli.close()
            self.g = None
            return None


def main() -> int:
    import rclpy
    import yaml
    from sensor_msgs.msg import JointState

    from bedside_robot.rg2 import Rg2
    cfg = yaml.safe_load((ROOT / "ros2_ws/src/bedside_robot/config/real.yaml").read_text(encoding="utf-8"))["gripper"]
    parent = os.getppid()                # arm_driver.sh에서는 드라이버(ros2 launch)
    rclpy.init()
    node = rclpy.create_node("gripper_values", namespace="/dsr01", start_parameter_services=False)
    pub, reader, was = node.create_publisher(JointState, "/dsr01/gripper/joint_states", 10), Reader(lambda: Rg2(cfg)), None
    while rclpy.ok() and os.getppid() == parent:
        start, w = time.monotonic(), reader.width()
        if (w is not None) != was:
            was = w is not None
            print("그리퍼 폭을 내보내는 중 (읽기만 함)" if was else f"그리퍼 폭을 읽지 못해 내보내지 않습니다: {reader.error}", flush=True)
        if w is not None and rclpy.ok():
            msg = JointState(name=["rg2_width"], position=[w])
            msg.header.stamp = node.get_clock().now().to_msg()
            pub.publish(msg)
        time.sleep(max(0.0, (1 / cfg["publish_hz"] if was else RETRY_S) - (time.monotonic() - start)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
