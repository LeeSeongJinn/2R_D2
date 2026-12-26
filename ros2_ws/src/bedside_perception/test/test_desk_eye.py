"""책상 카메라: 최근 몇 장에서 본 비율, 멈춘 영상·끊긴 영상 가리기. 카메라와 모델 없이 확인한다."""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from bedside_perception.desk_eye import DeskEye, Seen, fetch  # noqa: E402

CFG = {"window_s": 1.0, "min_frames": 3}


def test_ratio_of_recent_frames():
    s = Seen(**CFG)
    for t, labels in ((0.0, {"cup"}), (0.2, {"cup", "water"}), (0.4, {"cup"}), (0.6, set())):
        s.add(labels, t)
    assert s.ratios(0.6) == {"cup": 0.75, "water": 0.25}
    assert s.ratios(1.3) is None                       # 1초 안의 장이 3장보다 적으면 모른다


def test_nothing_seen_is_an_answer_but_no_frames_is_not():
    s = Seen(**CFG)
    assert s.ratios(0.0) is None
    for t in (0.0, 0.1, 0.2):
        s.add(set(), t)
    assert s.ratios(0.2) == {}


MIDDLE = np.zeros((480, 640), bool)
MIDDLE[200:300, 200:300] = True


def jpg(v: int) -> bytes:
    return cv2.imencode(".jpg", np.full((480, 640, 3), v, np.uint8))[1].tobytes()


class Detector:
    def detect(self, bgr):
        return [("cup", 0.9, MIDDLE), ("unknown", 0.9, MIDDLE)] if bgr.mean() > 100 else []


def test_a_frozen_picture_is_not_counted_and_unknown_names_are_dropped():
    shots = iter([jpg(200), jpg(200), jpg(201), jpg(202), None, b"broken"])
    eye = DeskEye(lambda: next(shots), Detector(), {"cup": "cup"}, Seen(**CFG))
    got = [eye.step(t / 10) for t in range(6)]
    assert got == [None, None, None, {"cup": 1.0}, {"cup": 1.0}, {"cup": 1.0}]      # 두 번째는 첫 장과 똑같다
    assert eye.why == "영상을 풀지 못함"


def test_a_thing_cut_by_the_edge_of_the_picture_is_not_counted():
    """2026-12-26: 화면 맨 위에 20픽셀만 걸린 것을 충전기(0.79)라고 했다. 손목 카메라에는 충전기가 없었다."""
    cut = np.zeros((480, 640), bool)
    cut[0:20, 83:121] = True

    class Edge:
        def detect(self, bgr):
            return [("charger", 0.79, cut), ("cup", 0.9, MIDDLE)]
    shots = iter([jpg(v) for v in (1, 2, 3)])
    eye = DeskEye(lambda: next(shots), Edge(), {"cup": "cup", "charger": "charger"}, Seen(**CFG))
    assert [eye.step(t / 10) for t in range(3)][-1] == {"cup": 1.0}


@pytest.fixture
def server():
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            ok = self.headers.get("X-Cam-Token") == "t"
            self.send_response(200 if ok else 401)
            self.end_headers()
            self.wfile.write(b"picture" if ok else b"")

        def log_message(self, *a):
            pass
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/desk.jpg"
    s.shutdown()
    s.server_close()


def test_fetch_sends_the_token_and_reports_failure_without_it(server):
    assert fetch(server, "t") == b"picture"
    with pytest.raises(OSError, match="401"):
        fetch(server, "wrong")
