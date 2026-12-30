"""보는 물건 이름과 시선 직선 보내기 (gaze/publish.py). 카메라와 모델 없이 돈다."""
import json
import math
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaze"))
import publish  # noqa: E402

ITEMS = [{"name": "물통", "angle": (-10, -30)}, {"name": "휴지", "angle": (10, -30)}]


def flat(a, b):
    return math.dist(a, b)


def test_looked_name():
    assert publish.looked_name((-8, -29), ITEMS, 8, flat) == "물통" and publish.looked_name((9, -31), ITEMS, 8, flat) == "휴지"
    assert publish.looked_name((-30, -30), ITEMS, 8, flat) == "" and publish.looked_name((0, 0), [], 8, flat) == ""


def test_line_points_at_the_desk():
    eye, spot = (22.5, -55, 60), (5.0, 30.0)
    yaw = math.degrees(math.atan2(spot[0] - eye[0], spot[1] - eye[1]))
    pitch = math.degrees(math.atan2(-eye[2], math.hypot(spot[0] - eye[0], spot[1] - eye[1])))
    d = publish.line((yaw, pitch), eye)
    k = -d["eye"][2] / d["to"][2]
    assert [o + k * v for o, v in zip(d["eye"], d["to"])] == pytest.approx([0.05, 0.30, 0.0])


def test_send():
    got = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_address[1]}/"
    assert publish.send(url, "물통", eye=[0, 0, 1]) and got == [("/gaze", {"name": "물통", "eye": [0, 0, 1]})]
    s.shutdown()
    s.server_close()
    assert not publish.send(url, "물통") and not publish.send("이상한 주소", "물통")
