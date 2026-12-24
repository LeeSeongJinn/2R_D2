"""로봇 값(관절각, 팔 모양)을 유선으로 다른 PC에 보낸다. 로봇을 움직이지 않는다. 드라이버가 켜진 PC에서 실행하고, 끌 때는 Ctrl+C

  source ros2_ws/src/bedside_robot/handover/tools/robot_env.sh && python tools/robot/share_values.py

드라이버를 이 PC 안에서만 통신하게 켰을 때 쓴다. arm_driver.sh는 2026-12-24부터 드라이버를 유선에 직접 공개하므로 같이 켜지 않는다 (값이 두 번 나간다). 여기서는 값만 그대로 옮기고 명령(서비스)은 열지 않는다.
받는 쪽은 드라이버가 유선에 있을 때와 같은 토픽 이름을 쓴다. 드라이버가 꺼지면 스스로 끝난다.
한 프로그램은 같은 도메인에서 통신 범위를 하나만 가질 수 있어, 받는 쪽(이 PC 안)과 보내는 쪽(유선) 두 프로그램으로 나눠 이어 붙인다.
"""
import os
import re
import struct
import subprocess
import sys
import threading
import time

WAIT_S, GONE_S = 60.0, 10.0            # 첫 값을 기다리는 시간, 값이 이만큼 끊기면 드라이버가 꺼진 것
NODE = "values_to_lan"                 # /dsr01/values_to_lan: 다른 PC의 arm_driver.sh가 이것을 보고 켜지 않는다
LAN = '<CycloneDDS><Domain><General><Interfaces><NetworkInterface address="{}"/></Interfaces><AllowMulticast>spdp</AllowMulticast></General></Domain></CycloneDDS>'


def topics() -> list:
    """(이름, 형식, 늦게 들어온 쪽에도 마지막 값을 주는지). 위치 값과 모양뿐이다."""
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage
    return [("/dsr01/joint_states", JointState, False), ("/dsr01/robot_description", String, True), ("/tf", TFMessage, False), ("/tf_static", TFMessage, True)]


def qos(last: bool):
    from rclpy.qos import DurabilityPolicy, QoSProfile
    return QoSProfile(depth=1 if last else 100, durability=DurabilityPolicy.TRANSIENT_LOCAL if last else DurabilityPolicy.VOLATILE)


def pack(i: int, body: bytes) -> bytes:
    return struct.pack(">BI", i, len(body)) + body


def unpack(f):
    """(토픽 번호, 내용)을 차례로. 끊기면 끝."""
    while len(head := f.read(5)) == 5:
        i, n = struct.unpack(">BI", head)
        body = f.read(n)
        if len(body) < n:
            return
        yield i, body


def lan_address(text: str) -> str:
    m = re.search(r"inet (192\.168\.1\.\d+)/", text)
    return m.group(1) if m else ""


def send_out() -> None:
    """유선 쪽: 표준 입력으로 받은 것을 그대로 내보낸다."""
    import rclpy
    rclpy.init()
    node = rclpy.create_node(NODE, namespace="/dsr01", start_parameter_services=False)
    pubs = [node.create_publisher(t, n, qos(last)) for n, t, last in topics()]
    for i, body in unpack(sys.stdin.buffer):
        pubs[i].publish(body)


def main() -> int:
    addr = lan_address(subprocess.run(["ip", "-4", "-o", "addr", "show"], capture_output=True, text=True).stdout)
    if not addr:
        print("유선 주소(192.168.1.x)가 없어 보내지 않습니다")
        return 1
    import rclpy
    from rclpy.executors import ExternalShutdownException
    out = subprocess.Popen([sys.executable, __file__, "--out"], stdin=subprocess.PIPE, env={**os.environ, "CYCLONEDDS_URI": LAN.format(addr), "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"})
    rclpy.init()
    node, lock, seen = rclpy.create_node("share_values", start_parameter_services=False), threading.Lock(), [0.0, 0]

    def got(i, body) -> None:
        if i == 0:
            seen[0], seen[1] = time.monotonic(), seen[1] + 1
        with lock:
            out.stdin.write(pack(i, body))
            out.stdin.flush()
    for i, (n, t, last) in enumerate(topics()):
        node.create_subscription(t, n, lambda m, i=i: got(i, m), qos(last), raw=True)
    start = time.monotonic()
    try:
        while out.poll() is None:
            rclpy.spin_once(node, timeout_sec=0.2)
            if seen[1] == 1:
                seen[1] = 2
                print(f"로봇 값을 유선({addr})으로 보내는 중. 명령은 열지 않습니다", flush=True)
            if time.monotonic() - (seen[0] or start) > (GONE_S if seen[0] else WAIT_S):
                print("로봇 값이 오지 않아 끝냅니다 (드라이버가 꺼졌거나 안 켜짐)")
                return 0
    except (KeyboardInterrupt, ExternalShutdownException, BrokenPipeError):
        pass
    finally:
        out.stdin.close()
        out.wait(3)
    return 0


if __name__ == "__main__":
    sys.exit(send_out() if "--out" in sys.argv else main())
