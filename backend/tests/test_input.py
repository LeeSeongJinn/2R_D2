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

from backend.app.input import allowed, deliver, eyes_pick, item_of, named, own_origins, pin_mock_env, same_page  # noqa: E402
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
    assert same_page(ORIGIN, "application/json", (ORIGIN,))
    assert same_page(ORIGIN, "application/json; charset=utf-8", (ORIGIN,))
    assert not same_page("http://evil.test", "application/json", (ORIGIN,))
    assert not same_page(None, "application/json", (ORIGIN,))
    assert not same_page(ORIGIN, "text/plain", (ORIGIN,))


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

    def start(sender, tracker=None, level="all", state=None, eye_pick=True):
        app = make_app(state or State(CFG, ITEMS), CFG, True, sender=sender, tracker=tracker, level=level, eye_pick=eye_pick)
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
        self.asked, self.running, self.starts = [], 0, 0

    def start(self):
        self.starts += not self.running          # 진짜처럼, 켜져 있으면 그대로
        self.running = 1

    def close(self):
        self.running = 0

    def latest(self):
        return {"type": "gaze", "face": True, "blink": False, "spot": [0.5, 0.5], "t": 1.0, "target": 0, "boxes": [{"n": 0, "label": "물병", "name": "bottle"}]}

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
    points = {"corners": [[0.123456789, 0.123456789]] * 4, "grid": [45, 45], "eye": [55, 60]}
    assert calib(url, "check", json.dumps({**points, "cmd": "x"}).encode())[0] == 200
    assert gaze.asked == [("start", {}), ("check", points)]               # 정해 둔 것만 넘긴다
    assert calib(url, "check", b'{"corners":"' + b"a" * 600 + b'"}')[0] == 400
    assert calib(url, "shutdown")[0] == 404
    assert calib(url, "keep", origin="http://evil.test")[0] == 403
    assert len(gaze.asked) == 2
    with urllib.request.urlopen(f"{url}/api/calib", timeout=2) as r:
        assert json.load(r)["at"] == "2026-12-25 10:00"


def test_gaze_stream_and_state(serve):
    url = serve(Recorder(), FakeGaze())
    with urllib.request.urlopen(f"{url}/events/gaze", timeout=2) as r:
        g = json.loads(r.readline().decode()[6:])
        assert g["spot"] == [0.5, 0.5] and g["target"] is None      # labels 설정이 없으면 "물병"이 무엇인지 모른다
    with urllib.request.urlopen(f"{url}/api/state", timeout=2) as r:
        v = json.load(r)
        assert v["gaze_url"] == "/events/gaze"


def test_desk_items_become_our_items():
    labels, items = {"bottle": "water", "cup": "cup"}, {"water": ["물", "물통"], "tissue": ["곽티슈", "휴지"]}
    assert item_of({"name": "bottle", "label": "물병"}, labels, items) == "water"
    assert item_of({"name": "tissue_box", "label": "휴지"}, labels, items) == "tissue"
    assert item_of({"name": "cup", "label": "컵"}, labels, items) == ""          # 우리가 주는 물건이 아니다
    g = {"target": 1, "boxes": [{"n": 0, "name": "bottle", "label": "물병"}, {"n": 1, "name": "cup", "label": "컵"}]}
    out = named(g, labels, items, {"water": "물통"})
    assert out["target"] is None and [(b["id"], b["name"]) for b in out["boxes"]] == [("water", "물통"), ("", "컵")]
    assert named({**g, "target": 0}, labels, items, {})["target"] == "water" and g["target"] == 1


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


@pytest.mark.parametrize("pick,screen,said", [("cancel", "confirm", "취소"), ("cancel", "busy", "취소"), ("no", "confirm", "아니")])
def test_safe_screen_can_back_out(pick, screen, said):
    assert press(pick, screen) == (200, [said], [])


@pytest.mark.parametrize("pick,screen", [("cancel", "moving"), ("cancel", "idle"), ("no", "idle"), ("water", "confirm"), ("yes", "idle")])
def test_a_press_that_does_not_fit_the_screen_is_refused(pick, screen):
    assert press(pick, screen, level="all", item="water", on="water") == (409, [], [])


def test_the_screen_has_no_nurse_button():
    """말로만 부른다 (2026-12-29 사용자)."""
    assert press("nurse", "idle", level="all") == (400, [], [])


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
    assert d["input"] is True and sorted(d["picks"]) == ["cancel", "full", "no", "stop"]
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


def state_of(url):
    return json.loads(urllib.request.urlopen(url + "/api/state").read())


def test_gaze_toggle_tells_the_manager_and_the_camera(serve):
    sender, tracker = Recorder(), FakeGaze()
    tracker.running = 1
    url = serve(sender, tracker=tracker, level="safe")
    assert state_of(url)["gaze_on"] is True and state_of(url)["gaze_toggle"] is True
    assert gaze_mode(url, b'{"on": false}') == 200
    assert sender.gazes == [False] and tracker.running == 0 and state_of(url)["gaze_on"] is False


def test_gaze_off_ends_the_eye_mode_stream(serve):
    gaze = FakeGaze()
    url = serve(Recorder(), gaze)
    stream = urllib.request.urlopen(f"{url}/events/gaze", timeout=2)
    stream.readline()
    assert gaze_mode(url, b'{"on": false}') == 200
    stream.read()                                # 끝나야 돌아온다
    assert gaze.running == 0
    time.sleep(0.2)
    assert gaze.running == 0 and gaze.starts == 1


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


# ── 눈으로 고르기 모드 ──
@pytest.mark.parametrize("mock_input,touch,enabled,expected", [
    (True, "", False, True),            # 모의
    (False, "", True, False),           # 보기 전용
    (False, "safe", True, False),       # 물건도 "예"도 못 고르는 화면
    (False, "all", False, False),       # 실제 로봇: 재서 통과한 뒤 설정을 켜야 한다
    (False, "all", True, True),
])
def test_eyes_cannot_start_the_real_arm_until_measured(mock_input, touch, enabled, expected):
    assert eyes_pick(mock_input, touch, {"enabled": enabled}) is expected


def test_practice_refuses_eye_picks_that_start_the_arm_but_not_stop(serve):
    sender = Recorder()
    url = serve(sender, FakeGaze(), eye_pick=False)
    with urllib.request.urlopen(f"{url}/api/state", timeout=2) as r:
        v = json.load(r)
    assert v["gaze_url"] and v["eye_pick"] is False
    for pick in ("water", "yes"):
        assert post(url, json.dumps({"pick": pick, "by": "eyes"}).encode()) == 403
    assert post(url, b'{"pick":"stop","by":"eyes"}') == 200
    assert (sender.said, sender.stops) == ([], 1)


def test_webcam_runs_only_while_a_screen_is_in_eye_mode(serve):
    gaze = FakeGaze()
    url = serve(None, gaze)
    urllib.request.urlopen(f"{url}/api/state", timeout=2).read()
    assert gaze.running == 0 and gaze.starts == 0
    a, b = (urllib.request.urlopen(f"{url}/events/gaze", timeout=2) for _ in range(2))
    a.readline(), b.readline()
    assert (gaze.running, gaze.starts) == (1, 1)
    a.close()
    time.sleep(0.4)
    assert gaze.running == 1
    b.close()
    for _ in range(50):
        if not gaze.running:
            break
        time.sleep(0.05)
    assert gaze.running == 0


def test_other_page_cannot_turn_the_webcam_on(serve):
    gaze = FakeGaze()
    req = urllib.request.Request(f"{serve(None, gaze)}/events/gaze", headers={"Origin": "http://evil.test"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=2)
    assert e.value.code == 403 and gaze.starts == 0


def test_jobs_for_a_person_need_the_all_level():
    """[충전기 꽂기]와 [과자]는 통합 프로그램의 화면에서만 누를 수 있다."""
    picks = State(CFG, ITEMS, plug=True, feed=True).picks
    for pick, said in (("plug", "충전기 꽂아 줘"), ("feed", "간식 먹여줘")):
        for things, level, want in ((picks, "all", 200), (picks, "safe", 403), (ITEMS, "all", 400)):
            sent = []
            assert deliver(pick, things, sent.append, lambda: None, screen="idle", level=level) == want and sent == ([said] if want == 200 else [])


def test_with_eyes_on_a_safe_screen_only_things_picked_by_eye_start_the_arm(serve):
    """통합 프로그램의 화면(--touch safe --eyes): 눈으로 고른 물건만 받는다. 누른 물건과 "예"는 전처럼 거절한다."""
    sender = Recorder()
    state = State(CFG, ITEMS)
    seen = state.view
    state.view = lambda: {**seen(), "screen": "idle"}             # 쉬는 화면
    url = serve(sender, FakeGaze(), level="safe", state=state, eye_pick=True)
    v = state_of(url)
    assert v["eye_pick"] is True and v["picks"] == ["cancel", "no", "stop", "full"]
    for body in ({"pick": "water"}, {"pick": "yes"}, {"pick": "yes", "by": "eyes"}, {"pick": ["water"], "by": "eyes"}):
        assert post(url, json.dumps(body).encode()) in (400, 403), body
    assert sender.said == []
    assert post(url, b'{"pick":"water","by":"eyes"}') == 200 and len(sender.said) == 1


def test_the_same_screen_opened_as_localhost_works_and_others_do_not(serve):
    """localhost로 연 화면에서 [멈춤]도 고르기도 거절됐다 (2026-12-29 실물)."""
    sender = Recorder()
    url = serve(sender)
    assert post(url, b'{"pick":"stop"}', origin="http://localhost:8000") == 200 and sender.stops == 1
    for bad in ("http://localhost:5001", "http://localhost.evil.test:8000", "https://localhost:8000", "null"):
        assert post(url, b'{"pick":"stop"}', origin=bad) == 403, bad
    assert own_origins("192.168.1.5", 8000) == ("http://192.168.1.5:8000",)       # 밖에 연 화면은 그 주소만


def test_feed_and_plug_start_by_eye_like_other_things(serve):
    """통합 프로그램의 화면(--touch all --eyes --plug --feed)."""
    sender = Recorder()
    state = State(CFG, ITEMS, plug=True, feed=True)
    seen = state.view
    state.view = lambda: {**seen(), "screen": "idle"}
    url = serve(sender, FakeGaze(), level="all", state=state, eye_pick=True)
    assert {"water", "plug", "feed"} <= set(state_of(url)["picks"])
    for pick in (b'"plug"', b'"feed"'):
        assert post(url, b'{"pick":' + pick + b',"by":"eyes"}') == 200 and post(url, b'{"pick":' + pick + b'}') == 200
    assert sender.said == ["충전기 꽂아 줘"] * 2 + ["간식 먹여줘"] * 2


def test_feed_by_eye_is_refused_while_practicing_or_without_the_tile(serve):
    for feed, eye_pick, want in ((True, False, 403), (False, True, 400)):
        sender, state = Recorder(), State(CFG, ITEMS, feed=feed)
        seen = state.view
        state.view = lambda seen=seen: {**seen(), "screen": "idle"}
        url = serve(sender, FakeGaze(), level="all", state=state, eye_pick=eye_pick)
        assert post(url, b'{"pick":"feed","by":"eyes"}') == want and sender.said == []


def test_snack_seen_on_the_desk_is_the_feed_tile():
    """책상 카메라가 본 과자는 [과자] 칸과 같다. 그 칸이 없는 화면에서는 고를 수 없다."""
    items = {**ITEMS, "snack": ("과자", "막대과자")}
    box = {"n": 0, "name": "snack", "label": "과자"}
    for feed, want in ((True, "feed"), (False, None)):
        g = named({"boxes": [box], "target": 0}, {"bottle": "water"}, State(CFG, items, plug=True, feed=feed).picks, {})
        assert g["target"] == want and g["boxes"][0]["id"] == (want or "") and g["boxes"][0]["name"] == "과자"


def test_an_answer_is_only_for_the_question_on_the_screen(serve):
    sender, state = Recorder(), State(CFG, ITEMS, plug=True)
    url = serve(sender, state=state)
    say = lambda **d: post(url, json.dumps(d).encode(), path="/answer")  # noqa: E731
    assert say(id=3, ok=True) == 409
    state.on_robot(False, False, "")
    state.on_task(request_id="1", step="plug_check", result="running", item="plug", reason="3\n손이 없습니까?")
    assert state_of(url)["ask"] == {"id": 3, "text": "손이 없습니까?"}
    assert [say(id=2, ok=True), say(id="3", ok=True), say(id=3, ok="yes"), say(id=3)] == [409] * 4 and sender.said == []
    assert post(url, b'{"id":3,"ok":true}', origin="http://evil", path="/answer") == 403
    assert say(id=3, ok=True) == 200 and say(id=3, ok=False) == 200 and sender.said == ["확인 3", "아니오 3"]
    assert post(serve(sender, state=state, level="safe"), b'{"id":3,"ok":true}', path="/answer") == 404


# ── [멈춤] 뒤 쥔 것 놓기 ──
class Holding(State):
    held = True

    def view(self):
        return {**super().view(), "screen": "idle", "held": self.held}


def test_while_holding_only_let_go_works(serve):
    sender, state = Recorder(), Holding(CFG, ITEMS)
    url = serve(sender, state=state)

    def let_go(origin=ORIGIN):
        req = urllib.request.Request(f"{url}/let-go", b"{}", {"Origin": origin, "Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=2).status
        except urllib.error.HTTPError as e:
            return e.code
    with urllib.request.urlopen(f"{url}/api/state", timeout=2) as r:
        assert "water" not in json.load(r)["picks"]
    assert post(url, b'{"pick":"water"}') == 403 and post(url, b'{"pick":"water","by":"eyes"}') == 403
    assert post(url, '{"pick":"놓기"}'.encode()) == 400 and let_go("http://evil") == 403 and sender.said == []
    assert let_go() == 200 and sender.said == ["놓기"]
    state.held = False
    assert let_go() == 409
