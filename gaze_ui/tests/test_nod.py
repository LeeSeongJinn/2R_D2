"""고개짓 예/아니오 (web/confirm.py HeadNod, Either). 각도를 직접 넣는다. 카메라·모델·로봇 없음."""
import os
import subprocess
import sys

import numpy as np
import pytest

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
sys.path.insert(0, WEB)
import flow as fl  # noqa: E402
from confirm import NO, YES, Either, GazeCards, HeadNod  # noqa: E402
from test_flow import AWAY, NO as NO_CARD, TISSUE, YES as YES_CARD, Clock, CountingRobot  # noqa: E402


def wave(deg, times, hz=1.5, axis=1, side=0.0):
    """t초 뒤의 [좌우, 위아래]. 한쪽으로 deg만큼 갔다 돌아오기를 times번."""
    def at(t):
        a = deg * (1 - np.cos(2 * np.pi * hz * t)) / 2 if t < times / hz else 0.0
        out = [side * a, side * a]
        out[axis] = a
        return out
    return at


def shake(deg, times, hz=1.5):
    return lambda t: [deg * np.sin(2 * np.pi * hz * t) if t < times / hz else 0.0, 0.0]


def play(n, motion, seconds=3.0, fps=20, noise=0.0, t0=0.0, seed=0, still=0.6):
    """still초 가만히 있다가 motion. 나온 답들."""
    rng, got = np.random.default_rng(seed), []
    for i in range(int((still + seconds) * fps)):
        t = i / fps
        h = np.array(motion(t - still) if t >= still else [0.0, 0.0]) + rng.normal(0, noise, 2) + [5, -20]
        got.append(n.step(t0 + t, {"state": "ok", "head": h.tolist(), "t": t0 + t}))
    return [g for g in got if g]


def fresh():
    n = HeadNod()
    n.begin({}, 0.0)
    return n


@pytest.mark.parametrize("fps", [10, 15, 30])
@pytest.mark.parametrize("hz", [1.0, 1.5, 2.0])
def test_two_nods_yes_and_shake_no(fps, hz):
    for seed in range(5):
        assert play(fresh(), wave(14, 2, hz), fps=fps, noise=0.4, seed=seed) == [YES]
        assert play(fresh(), shake(12, 2, hz), fps=fps, noise=0.4, seed=seed)[:1] == [NO]


@pytest.mark.parametrize("name,motion", [
    ("한 번만 끄덕임", wave(20, 1)),
    ("작은 끄덕임", wave(4, 4)),
    ("비스듬함", wave(15, 3, side=0.9)),
    ("카드를 보려고 숙이고 있음", lambda t: [0.0, 20 * min(t / 0.4, 1)]),
    ("천천히 위아래를 봄", wave(25, 3, hz=0.35)),
    ("옆을 봤다가 돌아옴", wave(30, 1, hz=0.8, axis=0)),
    ("가만히 있음", lambda t: [0.0, 0.0])])
def test_not_an_answer(name, motion):
    for seed in range(5):
        assert play(fresh(), motion, seconds=9, noise=0.5, seed=seed) == [], name


def test_losing_face_starts_over():
    n = fresh()
    assert play(n, wave(14, 1), seconds=0.67) == []
    n.step(1.3, {"state": "noface", "angle": None})
    assert play(n, wave(14, 1), seconds=1.5, t0=1.35, still=0.0) == []


def test_keeps_shaking_into_next_question_is_not_an_answer():
    n = fresh()
    assert play(n, shake(12, 9), seconds=1.2)[:1] == [NO]
    n.begin({}, 0.0)
    assert play(n, shake(12, 9), seconds=3, t0=2.0, still=0.0) == []


def test_same_picture_twice_and_broken_numbers():
    n = fresh()
    for i in range(200):
        assert n.step(i * 0.03, {"head": [0.0, 20.0 * (i % 2)], "t": 1.0}) is None
    assert n.step(9.0, {"head": [float("nan"), 0.0], "t": 9.0}) is None and not n.seen


class Fixed(GazeCards):
    def __init__(self, ans, prog=None):
        self.ans, self.p = ans, prog or {}

    def begin(self, item, now):
        pass

    def step(self, now, gaze):
        return self.ans

    def progress(self):
        return self.p


def test_no_wins():
    assert Either(Fixed(YES), Fixed(NO)).step(0, {}) == NO
    assert Either(Fixed(YES), Fixed(None, {NO: 0.7})).step(0, {}) is None
    assert Either(Fixed(None), Fixed(YES)).step(0, {}) == YES


def go(motion, ang=AWAY, seconds=3.0):
    """휴지를 고른 뒤 고개짓. (흐름, 로봇)."""
    clock, robot, said = Clock(), CountingRobot(), []
    items = [{"label": "휴지", "angle": TISSUE, "poly": [], "box": [0, 0, 1, 1]}]
    f = fl.Flow(robot, lambda: (items, [], ""), Either(GazeCards(fl.Dwell, [YES_CARD, NO_CARD], fl.CONFIRM_HOLD, fl.LIMIT), HeadNod(), ask="끄덕여 주세요"),
                said.append, clock)
    assert f.start()[0]

    def tick(a, head):
        clock.t += 0.05
        f.tick({"state": "ok", "angle": a, "head": head, "t": clock.t}, True, True)
    # 고르는 동안의 끄덕임은 답이 아니다
    while f.state == fl.SELECT:
        tick(TISSUE, wave(14, 99)(clock.t))
    assert f.state == fl.CONFIRM and robot.calls == [] and "끄덕여 주세요" in said[-1]
    for i in range(int((0.6 + seconds) / 0.05)):
        if f.state == fl.CONFIRM:
            t = i * 0.05 - 0.6
            tick(ang, motion(t) if t >= 0 else [0.0, 0.0])
    return f, robot


def test_flow_nod_sends_once_shake_sends_nothing():
    f, robot = go(wave(14, 2))
    assert f.state == fl.RUN and robot.calls == [("fetch", "휴지")]
    f, robot = go(shake(12, 2))
    assert f.state == fl.SELECT and robot.calls == [] and f.history[0]["result"] == "아니오"


def test_cards_still_work():
    f, robot = go(lambda t: [0.0, 0.0], ang=YES_CARD)
    assert f.state == fl.RUN and robot.calls == [("fetch", "휴지")]


@pytest.mark.parametrize("more,env", [(["--robot", "http://127.0.0.1:9"], {}), ([], {"GAZE_ROBOT_URL": "http://127.0.0.1:9"}), (["--mouse"], {})])
def test_refuses_real_robot_and_mouse(more, env):
    r = subprocess.run([sys.executable, os.path.join(WEB, "fetch_app.py"), "--nod", "--no-browser", *more], env={**os.environ, **env}, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "--nod" in r.stderr


def test_nod_is_on_without_a_flag_only_for_the_fake_robot():
    """고개짓은 가짜 로봇일 때만 기본으로 켜진다. 실제 로봇 서버와 함께면 음성만 (고개짓 기준 실물 미확인)."""
    src = open(os.path.join(WEB, "fetch_app.py"), encoding="utf-8").read()
    assert "nod = not (a.no_nod or a.robot or a.mouse)" in src and 'S["nod"] and not talk' in src and "HeadNod() if nod else None" in src


def test_engine_gives_unfiltered_head_angle():
    """얼굴 점을 고개 숙인 만큼 돌려 넣으면 고개 각도가 그만큼 바뀐다 (떨림 필터를 거치지 않은 값)."""
    pytest.importorskip("torch")
    import cv2
    import engines as en
    sys.path.insert(0, os.path.join(os.path.dirname(WEB), "gaze"))
    import gaze_real as gr
    eng = object.__new__(next(c for c in vars(en).values() if isinstance(c, type) and "direction" in vars(c) and "step" in vars(c)))
    eng.fm, eng.focal, eng.blink, eng.head_f = en.face_model6(), 1.0, lambda pts: True, en.OneEuro1(en.HEAD_CUT, np.array(en.HEAD_BETA))
    est = object.__new__(gr.EngineEstimator)
    est.eng, frame, K = eng, np.zeros((720, 1280, 3), np.uint8), en.camera_matrix(1280, 720, 1.0)

    def head(deg, axis):
        r = np.zeros(3)
        r[axis] = np.radians(deg)
        pts = np.full((478, 2), 600.0)
        pts[33], pts[263] = (560, 300), (720, 300)
        pts[en.MP6] = cv2.projectPoints(eng.fm.astype(float), r, np.array([0, 0, 600.0]), K, None)[0].reshape(-1, 2)
        eng.lm = lambda f: pts
        assert est.extract_features(frame)[1]                 # 깜빡이는 동안에도 고개 각도는 나온다
        return np.array(est.head)
    base = head(0, 0)
    assert abs(abs((head(12, 0) - base)[1]) - 12) < 1.5 and abs((head(12, 0) - base)[0]) < 1.5
    assert abs(abs((head(12, 1) - base)[0]) - 12) < 1.5
    eng.lm = lambda f: None
    est.extract_features(frame)
    assert est.head is None
