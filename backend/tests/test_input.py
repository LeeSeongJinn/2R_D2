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

    def gaze(self, on):
        self.gazes = getattr(self, "gazes", []) + [on]


@pytest.fixture
def serve():
    """make_app을 실제 uvicorn으로 빈 포트에 띄운다."""
    import uvicorn
    servers = []

    def start(sender, tracker=None, level="all", state=None):
        app = make_app(state or State(CFG, ITEMS), CFG, True, sender=sender, tracker=tracker, level=level)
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


def post(url, body, origin=ORIGIN, path="/pick"):
    req = urllib.request.Request(f"{url}{path}", body, {"Origin": origin, "Content-Type": "application/json"})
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


# ── 실제 로봇 화면의 누르기 (--touch safe|all) ──
def press(pick, screen, level="safe", item="", on=""):
    said, stops = [], []
    code = deliver(pick, ITEMS, said.append, lambda: stops.append(1), screen=screen, level=level, item=item, on=on)
    return code, said, stops


@pytest.mark.parametrize("pick,screen", [("water", "idle"), ("yes", "confirm")])
def test_safe_screen_cannot_start_the_arm(pick, screen):
    assert press(pick, screen, item="water", on="water") == (403, [], [])


@pytest.mark.parametrize("pick,screen,said", [("cancel", "confirm", "취소"), ("cancel", "busy", "취소"), ("no", "confirm", "아니"),
                                              ("nurse", "moving", "간호사 불러")])
def test_safe_screen_can_back_out_and_call(pick, screen, said):
    assert press(pick, screen) == (200, [said], [])


@pytest.mark.parametrize("pick,screen", [("cancel", "moving"), ("cancel", "idle"), ("no", "idle"), ("water", "confirm"), ("yes", "idle")])
def test_a_press_that_does_not_fit_the_screen_is_refused(pick, screen):
    assert press(pick, screen, level="all", item="water", on="water") == (409, [], [])


def test_stop_works_on_every_screen_at_every_level():
    for level in ("safe", "all"):
        for screen in ("idle", "busy", "moving", "stopped", "offline", "confirm"):
            assert press("stop", screen, level) == (200, [], [1])


def test_yes_is_only_for_the_thing_that_was_shown():
    assert press("yes", "confirm", "all", item="water", on="water") == (200, ["응"], [])
    for seen in ("tissue", "", None):
        assert press("yes", "confirm", "all", item="water", on=seen) == (409, [], [])


def test_route_checks_the_screen_and_tells_what_can_be_pressed(serve):
    sender = Recorder()
    url = serve(sender, level="safe")
    with urllib.request.urlopen(f"{url}/api/state", timeout=2) as r:
        d = json.load(r)
    assert d["input"] is True and sorted(d["picks"]) == ["cancel", "no", "nurse", "stop"]
    assert post(url, b'{"pick":"water"}') == 403                    # 버튼을 숨겨도 서버가 막는다
    assert post(url, b'{"pick":"cancel"}') == 409                   # 소식이 없는 화면(offline)에는 취소할 것이 없다
    assert post(url, b'{"pick":"stop"}') == 200 and (sender.said, sender.stops) == ([], 1)


def test_view_only_screen_offers_nothing(serve):
    with urllib.request.urlopen(f"{serve(None)}/api/state", timeout=2) as r:
        assert json.load(r)["picks"] == []


# ── 화면의 정지 해제 ──
class Releaser(Recorder):
    released = 0

    def release(self):
        self.released += 1
        return False, "마이크 신호 없음"


class Stopped(State):
    def view(self):
        return {**super().view(), "screen": "stopped"}


def release(url, body):
    req = urllib.request.Request(f"{url}/release", body, {"Origin": ORIGIN, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=2) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, None


def test_release_on_the_stopped_screen_tells_why_the_robot_refused(serve):
    sender = Releaser()
    url = serve(sender, level="safe", state=Stopped(CFG, ITEMS))
    with urllib.request.urlopen(f"{url}/api/state", timeout=2) as r:
        assert json.load(r)["release"] is True
    assert release(url, b"{}") == (200, {"ok": False, "reason": "마이크 신호 없음"}) and sender.released == 1


def test_no_release_when_view_only_or_not_stopped(serve):
    sender = Releaser()
    assert release(serve(None, state=Stopped(CFG, ITEMS)), b"{}") == (404, None)
    assert release(serve(sender), b"{}") == (409, None) and sender.released == 0


def test_items_and_cancel_can_be_picked_on_the_choose_screen():
    said = []
    for pick in ("water", "cancel"):
        assert deliver(pick, ITEMS, said.append, lambda: None, screen="choose") == 200
    assert said == ["물 줘", "취소"]
    assert deliver("water", ITEMS, said.append, lambda: None, screen="choose", level="safe") == 403


def gaze_mode(url, body, origin=ORIGIN):
    return post(url, body, origin, "/gaze-mode")


class Tracker:
    def __init__(self):
        self.enabled = []

    def set_enabled(self, on):
        self.enabled.append(on)

    def latest(self):
        return None


def state_of(url):
    return json.loads(urllib.request.urlopen(url + "/api/state").read())


def test_gaze_toggle_tells_the_manager_and_the_camera(serve):
    sender, tracker = Recorder(), Tracker()
    url = serve(sender, tracker=tracker, level="safe")
    assert state_of(url)["gaze_on"] is True and state_of(url)["gaze_toggle"] is True
    assert gaze_mode(url, b'{"on": false}') == 200
    assert sender.gazes == [False] and tracker.enabled == [False] and state_of(url)["gaze_on"] is False


def test_gaze_toggle_refuses(serve):
    sender = Recorder()
    assert gaze_mode(serve(None), b'{"on": false}') == 404
    url = serve(sender)
    assert gaze_mode(url, b'{"on": false}', origin="http://evil.example") == 403
    assert gaze_mode(url, b'{"on": "no"}') == 400
    assert not hasattr(sender, "gazes")


def test_nurse_page_lists_and_acknowledges_calls_even_without_input(serve):
    state = State(CFG, ITEMS)
    url = serve(None, state=state)                         # 보기만 하는 backend도 호출은 받는다
    state.on_call("a1", "환자 요청", False)
    with urllib.request.urlopen(f"{url}/nurse", timeout=2) as r:
        assert "호출" in r.read().decode()
    with urllib.request.urlopen(f"{url}/api/calls?sound=1", timeout=2) as r:
        assert [c["id"] for c in json.load(r)["calls"]] == ["a1"]
    assert post(url, b'{"call_id":"a1"}', "http://evil.test", "/calls/ack") == 403
    assert post(url, b'{"call_id":"a1"}', path="/calls/ack") == 200
    assert post(url, b'{"call_id":"a1"}', path="/calls/ack") == 404
