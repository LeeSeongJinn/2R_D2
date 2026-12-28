"""음성 예/아니오 (web/confirm.py answer, Voice). 마이크·모델·로봇 없음."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web"))
import flow as fl  # noqa: E402
from confirm import NO, YES, Either, HeadNod, Voice, answer, asked  # noqa: E402
from mock_robot import MockRobot  # noqa: E402


def test_words():
    for t in ("네", "예.", "응", "네네", "네, 주세요", "그래요", "맞아", "응 가져다줘"):
        assert answer(t) == YES, t
    for t in ("아니", "아니요", "아뇨", "아니 괜찮아", "네 아니요", "싫어", "됐어", "응 아니"):
        assert answer(t) == NO, t
    for t in ("", "어", "네가 했잖아", "예전에", "저거 뭐야", "오늘 날씨 좋네", "이걸 가져다드릴까요"):
        assert answer(t) is None, t


def test_only_after_the_guide_ends():
    end = [None]
    v = Voice(lambda: end[0])
    v.hear("네", 0.9, 0.1, 5.0)
    assert v.step(5, {}) is None                       # 묻기 전
    v.begin({}, 10.0)
    v.hear("네", 0.9, 0.1, 11.0)                       # 안내가 나오는 중
    end[0] = 14.0
    v.hear("네", 0.9, 0.1, 13.5)                       # 안내 중에 시작한 말
    assert v.step(15, {}) is None
    v.hear("네", 0.2, 0.1, 15.0)
    v.hear("네", 0.9, 0.001, 15.0)                     # 확신이 없거나 너무 작다
    assert v.step(15, {}) is None
    v.hear("네", 0.9, 0.1, 15.0)
    v.hear("아니", 0.2, 0.001, 15.5)                   # 아니오가 이긴다
    assert v.step(16, {}) == NO
    v.hear("네", 0.9, 0.1, 17.0)                       # 답은 한 번. 다음 질문 전의 말은 버린다
    assert v.step(17, {}) is None
    v.begin({}, 20.0)
    v.hear("네", 0.9, 0.1, 21.0)
    assert v.step(21, {}) == YES


def test_with_nod():
    v = Voice(lambda: 0.0)
    e = Either(HeadNod(), v)
    e.begin({"angle": [0, 0]}, 1.0)
    v.hear("네", 0.9, 0.1, 2.0)
    assert e.step(2.0, {"head": [0.0, 0.0], "t": 2.0}) == YES
    assert np.isfinite(list(e.progress().values())).all()


NAMES = [["물", "물통", "생수"], ["컵", "물컵"], ["곽티슈", "휴지", "티슈"]]


def test_item_names():
    for t, first in (("휴지 줘", "곽티슈"), ("티슈", "곽티슈"), ("저기 물 좀 주세요", "물"), ("물컵 갖다줘", "컵"), ("컵이요", "컵"), ("휴지조", "곽티슈"), ("컵죠", "컵")):
        assert asked(t, NAMES)[:1] == [first], t
    for t in ("휴지 말고", "휴지 주지 마", "선물 줘", "휴지가 어디 있지", "네", "", "아까 컵을 봤어"):
        assert asked(t, NAMES) == [], t


class Robot(MockRobot):
    enabled = False

    def __init__(self):
        super().__init__()
        self.calls = []

    def fetch(self, name):
        self.calls.append(name)
        return {"accepted": True}


def make(mode, labels=("휴지", "컵")):
    now, said, robot, v = [0.0], [], Robot(), Voice(lambda: 0.0)
    items = [{"label": n, "angle": [10.0 * i, -20.0], "poly": [], "box": [0, 0, 1, 1]} for i, n in enumerate(labels)]
    f = fl.Flow(robot, lambda: (items, [], ""), v, said.append, clock=lambda: now[0], align=[0.0, -20.0])
    f.mode = mode

    def tick(s, gaze=None, face=False):
        for _ in range(int(s / 0.05)):
            now[0] += 0.05
            f.tick(gaze or {"state": "noface", "angle": None}, face, True)
    return f, v, robot, said, now, tick


def test_voice_mode_needs_no_face_and_sends_only_after_yes():
    f, v, robot, said, now, tick = make("voice")
    assert f.start()[0] and f.state == fl.SELECT                # 맞추기를 건너뛴다
    tick(3)                                                     # 얼굴 카메라가 없어도 끊긴 것으로 보지 않는다
    f.ask_name(NAMES[2], now[0])
    assert f.state == fl.CONFIRM and "휴지" in said[-1] and robot.calls == []
    now[0] += 1
    v.hear("네", 0.9, 0.1, now[0])
    tick(0.1)
    assert robot.calls == ["휴지"]


def test_voice_mode_no_missing_and_eyes_do_not_pick():
    f, v, robot, said, now, tick = make("voice")
    f.start()
    tick(6, {"state": "ok", "angle": [0.0, -20.0]}, True)       # 물건을 계속 봐도 눈으로는 고르지 않는다
    assert f.state == fl.SELECT
    f.ask_name(NAMES[0], now[0])
    assert f.state == fl.SELECT and "안 보여요" in said[-1]
    f.ask_name(NAMES[1], now[0] - 1)                             # 안내 전에 시작한 말
    assert f.state == fl.SELECT
    f.ask_name(NAMES[1], now[0])
    now[0] += 1
    v.hear("아니", 0.9, 0.1, now[0])
    tick(0.1)
    assert f.state == fl.SELECT and robot.calls == []


def test_gaze_mode_ignores_names_until_asked():
    f, v, robot, said, now, tick = make("gaze")
    f.align_at = None
    f.start()
    f.ask_name(NAMES[2], now[0])
    assert f.state == fl.SELECT
    f.said_no = fl.MAX_NO                                        # "어느 것인지 이름을 말씀해 주세요" 뒤
    f.ask_name(NAMES[2], now[0])
    assert f.state == fl.CONFIRM and robot.calls == []
