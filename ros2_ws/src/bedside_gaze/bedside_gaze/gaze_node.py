"""gaze 노드. 시선 프로그램이 HTTP로 보낸 물건 이름과 시선 직선을 ROS로 내보낸다. 로봇에 명령하지 않는다.

사람 감시가 아니므로 heartbeat와 human_state를 보내지 않는다 (보내면 robot이 감시가 되는 줄 안다).
POST /gaze {"name": "물통", "eye": [x, y, z], "to": [x, y, z]}. eye와 to는 책상 좌표(m)이고 없어도 된다.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import rclpy
from rclpy.node import Node

from bedside_core import desk
from bedside_core.config import config_path, load_config
from bedside_core.store import make_store
from bedside_interfaces.msg import GazeRay, GazeTarget

MAX_BODY = 4096


class GazeNode(Node):
    def __init__(self, store, frame: str, desk_to_robot=None, host: str = "127.0.0.1", port: int = 8766):
        super().__init__("gaze")
        self.store, self.frame, self.t = store, frame, desk_to_robot
        self.pub = self.create_publisher(GazeTarget, "gaze_target", 10)
        self.pub_ray = self.create_publisher(GazeRay, "gaze_ray", 10)
        self.server = ThreadingHTTPServer((host, port), self._handler())
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.get_logger().info(f"시선을 받습니다: http://{host}:{self.port}/gaze"
                               + ("" if self.t is not None else " (책상 위치를 재지 않아 물건 이름만 씁니다)"))

    def label_of(self, name: str) -> str:
        return next((label for label, item in self.store.items().items() if name and name in (label, *item.names)), "")

    def take(self, body: dict) -> None:
        """틀린 값이면 예외를 내고 아무것도 보내지 않는다."""
        name, eye, to = body["name"], body.get("eye"), body.get("to")
        if not isinstance(name, str) or (eye is None) != (to is None):
            raise ValueError("name은 글자, eye와 to는 함께")
        ray = desk.ray(self.t, eye, to) if eye is not None and self.t is not None else None
        stamp = self.get_clock().now().to_msg()
        m = GazeTarget(label=self.label_of(name))
        m.header.stamp, m.header.frame_id = stamp, self.frame
        self.pub.publish(m)
        if ray:
            r = GazeRay(confidence=1.0)
            r.header.stamp, r.header.frame_id = stamp, self.frame
            (r.origin.x, r.origin.y, r.origin.z), (r.direction.x, r.direction.y, r.direction.z) = ray
            self.pub_ray.publish(r)

    def _handler(self):
        node = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 2.0                         # 본문을 다 보내지 않는 연결이 남아 있지 않게

            def do_POST(self):
                if self.path != "/gaze":
                    return self._end(404)
                try:
                    n = int(self.headers.get("Content-Length", ""))
                    if not 0 < n <= MAX_BODY:
                        raise ValueError("본문 길이")
                    body = json.loads(self.rfile.read(n))
                    if not isinstance(body, dict):
                        raise ValueError("본문 모양")
                    node.take(body)
                except (ValueError, KeyError, TypeError):
                    return self._end(400)
                except Exception as e:            # DB가 끊겨도 노드는 계속 돈다
                    node.get_logger().warn(f"시선을 내보내지 못했습니다: {type(e).__name__}", throttle_duration_sec=5.0)
                    return self._end(503)
                self._end(200)

            def _end(self, code: int) -> None:
                self.send_response(code)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args) -> None:
                pass

        return Handler

    def destroy_node(self):
        self.server.shutdown()
        self.server.server_close()
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    boot = rclpy.create_node("gaze_params")
    root = Path(boot.declare_parameter("root", ".").value)
    kind = boot.declare_parameter("store", "file").value
    patient_id = boot.declare_parameter("patient_id", "").value
    host = boot.declare_parameter("host", "127.0.0.1").value
    port = boot.declare_parameter("port", 8766).value
    where = boot.declare_parameter("desk", "logs/gaze/desk_to_robot.json").value
    boot.destroy_node()
    cfg = load_config(config_path(root, "common.yaml"), config_path(root, "mock.yaml"))
    node = GazeNode(make_store(cfg, root, kind, patient_id), cfg["frames"]["base"], desk.load(root / where), host, port)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
