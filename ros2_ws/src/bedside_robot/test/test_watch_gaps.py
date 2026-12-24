"""배달하는 동안에도 감시·정지 신호를 제때 처리하는지. 신호는 따로 띄운 프로세스가 0.1초마다 보낸다 (가짜 팔).

2026-12-24: rclpy MultiThreadedExecutor가 배달 중에 신호를 0.9~1.6초 늦게 넘겨 40회 중 18회 헛정지했다 (한도 0.5초)."""
import subprocess
import sys
import threading
import time

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")
from rclpy.action import ActionClient                                    # noqa: E402
from rclpy.executors import MultiThreadedExecutor                        # noqa: E402
from test_robot_node import ROOT, FileStore, config_path, load_config    # noqa: E402

from bedside_interfaces.action import Deliver                            # noqa: E402
from bedside_robot.mock_arm import MockArm                               # noqa: E402
from bedside_robot.robot_node import RobotNode                           # noqa: E402

SENDER = '''
import rclpy
from bedside_interfaces.msg import DetectedObject, DetectedObjects, Heartbeat, HumanState
rclpy.init()
n = rclpy.create_node("sender")
beat, human, seen = n.create_publisher(Heartbeat, "heartbeat", 10), n.create_publisher(HumanState, "human_state", 10), n.create_publisher(DetectedObjects, "detected_objects", 10)
def send():
    for s in ("voice", "gaze"):
        beat.publish(Heartbeat(source=s))
    h = HumanState(valid=True)
    h.header.frame_id = "base_link"
    human.publish(h)
    m = DetectedObjects()
    m.header.frame_id = "base_link"
    o = DetectedObject(id="1", label="tissue", confidence=0.9)
    o.position.x, o.position.y, o.position.z = 0.5, -0.2, 0.1
    m.objects = [o]
    seen.publish(m)
n.create_timer(0.1, send)
rclpy.spin(n)
'''


def test_signals_are_handled_on_time_while_delivering(tmp_path):
    from datetime import datetime
    (tmp_path / "card.yaml").write_text(f"patient: P1\nnpo: false\nswallow: normal\nhead_up: true\nfluid_limit_ml: 1500\nallergies: []\n"
                                        f"updated_at: {datetime.now().isoformat()}\n", encoding="utf-8")
    sender = subprocess.Popen([sys.executable, "-c", SENDER])
    rclpy.init()
    cfg = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "mock.yaml"))
    node = RobotNode(cfg, FileStore(tmp_path / "card.yaml", config_path(ROOT, "mock.yaml").parent / "mock/items.yaml", tmp_path / "in.jsonl"), MockArm(0.4, cfg["mock"]["start"]))
    node.start()
    got, real = [], node.watch.human
    node.watch.human = lambda valid, now: (got.append(now), real(valid, now))
    probe = rclpy.create_node("asker")
    client = ActionClient(probe, Deliver, "deliver")
    exe, ask = MultiThreadedExecutor(), MultiThreadedExecutor()
    exe.add_node(node)
    ask.add_node(probe)
    for e in (exe, ask):
        threading.Thread(target=e.spin, daemon=True).start()
    try:
        end = time.monotonic() + 10
        while not node.ready() and time.monotonic() < end:
            time.sleep(0.05)
        assert node.ready() and client.wait_for_server(5)
        ok, gaps = 0, []
        for _ in range(8):
            since = time.monotonic()
            f = client.send_goal_async(Deliver.Goal(request_id="r", object_id="1", label="tissue", destination="delivery"))
            while not f.done() and time.monotonic() < since + 5:
                time.sleep(0.01)
            r = f.result().get_result_async()
            while not r.done() and time.monotonic() < since + 10:
                time.sleep(0.01)
            ok += r.done() and r.result().result.success
            t = [v for v in got if v >= since - 0.1]
            gaps.append(max(b - a for a, b in zip(t, t[1:])))
        print("성공", ok, "/ 8, 가장 긴 간격", [round(g, 3) for g in gaps])
        assert ok == 8 and max(gaps) < cfg["timeouts"]["monitor_stale_s"] * 0.7, gaps
    finally:
        sender.kill()
        sender.wait()
        for e in (exe, ask):
            e.shutdown()
        node.destroy_node()
        probe.destroy_node()
        rclpy.shutdown()
