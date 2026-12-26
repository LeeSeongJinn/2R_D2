import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.input import deliver, pin_mock_env, same_page  # noqa: E402
from backend.app.main import make_app  # noqa: E402
from backend.app.state import State  # noqa: E402

ITEMS = {"water": ("물",)}
ORIGIN = "http://127.0.0.1:8000"
CFG = {"host": "127.0.0.1", "port": 8000, "tiles": ["water"], "fresh_s": 1.5, "result_show_s": 8.0, "call_show_s": 15.0}


def run(pick):
    said, stops = [], []
    code = deliver(pick, ITEMS, said.append, lambda: stops.append(1))
    return code, said, stops


def test_stop_goes_to_emergency_not_utterance():
    assert run("stop") == (200, [], [1])


def test_item_is_an_utterance():
    assert run("water") == (200, ["물 줘"], [])


def test_unknown_pick_sends_nothing():
    for pick in ("멈춰", ["water"], None):
        assert run(pick) == (400, [], [])


def test_other_page_is_rejected():
    assert same_page(ORIGIN, "application/json", ORIGIN)
    assert same_page(ORIGIN, "application/json; charset=utf-8", ORIGIN)
    assert not same_page("http://evil.test", "application/json", ORIGIN)
    assert not same_page(None, "application/json", ORIGIN)
    assert not same_page(ORIGIN, "text/plain", ORIGIN)


def test_input_is_pinned_to_mock_domain():
    env = {"ROS_DOMAIN_ID": "60"}
    pin_mock_env(env)
    assert env == {"ROS_DOMAIN_ID": "77", "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}


class Recorder:
    def __init__(self):
        self.said, self.stops = [], 0

    def send(self, text):
        self.said.append(text)

    def stop(self):
        self.stops += 1


@pytest.fixture
def serve():
    """make_app을 실제 uvicorn으로 빈 포트에 띄운다."""
    import uvicorn
    servers = []

    def start(sender, tracker=None):
        state = State(CFG, ITEMS)
        app = make_app(state, CFG, True, sender=sender, tracker=tracker)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.02)
        servers.append((server, thread))
        return f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"

    yield start
    for server, thread in servers:
        server.should_exit = True
        thread.join(timeout=3)


def post(url, body, origin=ORIGIN):
    req = urllib.request.Request(f"{url}/pick", body, {"Origin": origin, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=2) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_route_stop_calls_stop_once(serve):
    sender = Recorder()
    assert post(serve(sender), json.dumps({"pick": "stop"}).encode()) == 200
    assert (sender.said, sender.stops) == ([], 1)


def test_route_without_sender_is_404(serve):
    assert post(serve(None), json.dumps({"pick": "stop"}).encode()) == 404


def test_route_rejects_other_page_and_big_or_broken_body(serve):
    sender = Recorder()
    url = serve(sender)
    assert post(url, b'{"pick":"stop"}', "http://evil.test") == 403
    assert post(url, b'{"pick":"' + b"a" * 300 + b'"}') == 400
    assert post(url, b"not json") == 400
    assert (sender.said, sender.stops) == ([], 0)


def test_state_says_whether_input_is_on(serve):
    for sender, expected in ((Recorder(), True), (None, False)):
        with urllib.request.urlopen(f"{serve(sender)}/api/state", timeout=2) as r:
            assert json.load(r)["input"] is expected


class FakeGaze:
    def __init__(self):
        self.asked = []

    def latest(self):
        return {"type": "gaze", "face": True, "blink": False, "x": 0.5, "y": 0.5, "t": 1.0}

    def request(self, cmd, timeout=5.0, **kw):
        self.asked.append((cmd, kw))
        return {"ok": True, "at": "2026-12-25 10:00"}


def calib(url, cmd, body=b"{}", origin=ORIGIN):
    req = urllib.request.Request(f"{url}/api/calib/{cmd}", body, {"Origin": origin, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=2) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, None


def test_calib_routes(serve):
    gaze = FakeGaze()
    url = serve(Recorder(), gaze)
    assert calib(url, "start")[0] == 200
    assert calib(url, "collect", b'{"x":0.1,"y":0.9,"ms":99999}')[0] == 200
    assert gaze.asked == [("start", {}), ("collect", {"x": 0.1, "y": 0.9, "ms": 3000})]
    assert calib(url, "collect", b'{"x":"a"}')[0] == 400
    assert calib(url, "shutdown")[0] == 404
    assert calib(url, "reset", origin="http://evil.test")[0] == 403
    assert len(gaze.asked) == 2
    with urllib.request.urlopen(f"{url}/api/calib", timeout=2) as r:
        assert json.load(r)["at"] == "2026-12-25 10:00"


def test_gaze_stream_and_state(serve):
    url = serve(Recorder(), FakeGaze())
    with urllib.request.urlopen(f"{url}/events/gaze", timeout=2) as r:
        assert json.loads(r.readline().decode()[6:])["x"] == 0.5
    with urllib.request.urlopen(f"{url}/api/state", timeout=2) as r:
        v = json.load(r)
        assert (v["gaze_url"], v["relock_s"]) == ("/events/gaze", 20)


def test_without_tracker_there_is_no_gaze(serve):
    url = serve(Recorder())
    assert calib(url, "start")[0] == 404
    with urllib.request.urlopen(f"{url}/api/state", timeout=2) as r:
        assert json.load(r)["gaze_url"] == ""


def test_screen_files_are_not_reused_from_browser_cache(serve):
    """예전 js가 새 화면과 섞이면 화면이 '연결하는 중'에서 멈춘다. 매번 바뀌었는지 물어보게 한다."""
    url = serve(None)
    for path in ("/", "/static/app.js", "/static/gaze.js"):
        with urllib.request.urlopen(url + path, timeout=2) as r:
            assert r.headers.get("Cache-Control") == "no-cache", path


def test_face_preview_is_passed_through_and_not_cached(serve):
    import base64

    class Cam(FakeGaze):
        reply = {"ok": True, "jpeg": base64.b64encode(b"\xff\xd8face").decode()}

        def request(self, cmd, timeout=5.0, **kw):
            assert cmd == "frame"
            return self.reply

    gaze = Cam()
    url = serve(None, gaze)
    with urllib.request.urlopen(f"{url}/api/face", timeout=2) as r:
        assert (r.read(), r.headers["Content-Type"]) == (b"\xff\xd8face", "image/jpeg")
        assert r.headers["Cache-Control"] == "no-store"
        assert r.headers["Cross-Origin-Resource-Policy"] == "same-origin"      # 다른 웹 페이지가 끼워 넣지 못하게
    gaze.reply = {"ok": False}
    for u in (url, serve(None)):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(f"{u}/api/face", timeout=2)
        assert e.value.code == 404
