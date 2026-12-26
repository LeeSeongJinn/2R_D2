"""환자 화면에서 누른 것을 '말'(Utterance)로 바꿔 보낸다. 로봇에 직접 명령하지 않는다: manager의 확인과 안전 판단을 그대로 거친다.

"멈춤"만은 말이 아니라 정지(Emergency STOP)로 robot에 바로 보낸다.

모의 전용: 도메인 77, 이 PC 안으로 고정한다 (실제 로봇에서는 누르기만으로 팔이 움직일 수 있어 아직 열지 않는다).
눈으로 고르기가 붙으면 시선 쪽이 같은 일을 맡는다.

  venvs/bedside/bin/python tools/screen_input.py        # POST http://127.0.0.1:8001/pick {"pick": "water|yes|no|nurse|stop"}
"""
from __future__ import annotations

import json
import os
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FIXED = {"yes": "응", "no": "아니", "nurse": "간호사 불러"}


def item_names() -> dict:
    """물건 → 부르는 이름들. manager·robot이 쓰는 목록과 같다 (common.yaml files.items)."""
    sys.path.insert(0, str(ROOT / "ros2_ws/src/bedside_core"))
    from bedside_core.config import config_path, load_config
    cfg = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "mock.yaml"))
    return {k: v["names"] for k, v in yaml.safe_load((ROOT / cfg["files"]["items"]).read_text(encoding="utf-8")).items()}


def phrase(pick, items: dict) -> str:
    """화면이 고른 것 → 말. 정해 둔 것 밖이면 ""."""
    if not isinstance(pick, str):
        return ""
    if pick in FIXED:
        return FIXED[pick]
    return f"{items[pick][0]} 줘" if pick in items else ""


def handler(send, stop, items: dict, origin: str):
    class H(BaseHTTPRequestHandler):
        def _reply(self, code: int, body: dict) -> None:
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            if self.headers.get("Origin") == origin:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self._reply(200, {})

        def do_POST(self):
            # 다른 웹 페이지가 몰래 보내지 못하게: 우리 화면의 Origin과 JSON만 받는다
            if self.headers.get("Origin") != origin or self.headers.get_content_type() != "application/json":
                return self._reply(403, {"ok": False})
            try:
                n = int(self.headers.get("Content-Length", 0))
                pick = json.loads(self.rfile.read(n)).get("pick") if 0 < n <= 200 else None
            except Exception:
                pick = None
            if self.path == "/pick" and pick == "stop":      # 정지는 말로 바꾸지 않고 robot에 바로 (manager를 거치지 않는다)
                stop()
                return self._reply(200, {"ok": True})
            text = phrase(pick, items) if self.path == "/pick" else ""
            if not text:
                return self._reply(400, {"ok": False})
            send(text)
            self._reply(200, {"ok": True})

        def log_message(self, *_):
            pass

    return H


def main() -> None:
    os.environ["ROS_DOMAIN_ID"] = "77"
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    import rclpy

    from bedside_interfaces.msg import Emergency, Utterance
    cfg = yaml.safe_load((ROOT / "backend/config/backend.yaml").read_text(encoding="utf-8"))
    items = item_names()
    rclpy.init()
    node = rclpy.create_node("screen_input")
    pub = node.create_publisher(Utterance, "utterance", 10)
    pub_stop = node.create_publisher(Emergency, "emergency", 10)

    def stop() -> None:
        node.get_logger().warn("화면에서: 멈춤")
        m = Emergency(kind=Emergency.STOP, event_id=uuid.uuid4().hex, source="screen", text="화면 멈춤")
        m.header.stamp = node.get_clock().now().to_msg()
        pub_stop.publish(m)

    def send(text: str) -> None:
        node.get_logger().info(f"화면에서: {text}")
        pub.publish(Utterance(request_id=uuid.uuid4().hex, text=text, confidence=1.0))

    host, port = cfg["input_url"].rsplit("/", 1)[1].split(":")
    server = ThreadingHTTPServer((host, int(port)), handler(send, stop, items, f"http://{cfg['host']}:{cfg['port']}"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
