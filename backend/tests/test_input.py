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

    def start(sender):
        state = State(CFG, ITEMS)
        app = make_app(state, CFG, True, sender=sender)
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
