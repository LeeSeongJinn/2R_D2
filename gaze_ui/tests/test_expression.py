"""표정 알림 (gaze/expression.py). 카메라·모델 없이 표정 값을 직접 넣는다. EXPRESSION_PHOTOS=<폴더>를 주면 진짜 모델로도 본다."""
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gaze"))
import expression as ex  # noqa: E402

ALL = [n for pair in ex.PARTS.values() for n in pair] + ["eyeBlinkLeft", "eyeBlinkRight"]


def face(**kw):
    """눈썹=0.8처럼 부위로 준다. 눈감음은 따로."""
    s = dict.fromkeys(ALL, 0.05)
    for k, v in kw.items():
        for n in ("eyeBlinkLeft", "eyeBlinkRight") if k == "감음" else ex.PARTS[k]:
            s[n] = v
    return s


class Cam:
    def __init__(self):
        self.w, self.t = ex.Watch(), 0.0

    def see(self, shapes, seconds, turn=0.0, wobble=0.0):
        hits = 0
        for k in range(round(seconds * ex.FPS)):
            self.t += 1 / ex.FPS
            s = shapes and {n: v + (wobble if k % 2 else -wobble) for n, v in shapes.items()}
            hits += self.w(s, turn, self.t)
        return hits


@pytest.fixture
def cam():
    c = Cam()
    assert c.see(face(), ex.BASE_S + 1) == 0 and c.w.base
    return c


def test_a_lasting_change_is_told_once(cam):
    pain = face(눈썹=0.6, 눈=0.5)
    assert cam.see(pain, ex.HOLD_S - 1) == 0
    assert cam.see(pain, 20) == 1
    assert cam.see(pain, ex.AGAIN_S) == 1                       # 계속되면 1분 뒤에 다시


@pytest.mark.parametrize("shapes,turn", [(None, 0), (face(눈썹=0.9, 눈=0.9), 45), (face(눈=0.9, 감음=0.9), 0), (face(눈=0.8, 윗입술=0.8, 웃음=0.9), 0), (face(눈썹=0.3), 0)])
def test_not_a_change(cam, shapes, turn):
    """얼굴이 없음, 고개를 돌림, 자는 중, 웃음, 조금 찡그림."""
    assert cam.see(shapes, 30, turn) == 0


def test_short_frowns_and_flicker_are_not_told(cam):
    for _ in range(10):
        assert cam.see(face(눈썹=0.9), 1.5) == 0
        assert cam.see(face(), 1.5) == 0


def test_a_face_that_always_frowns_is_the_usual_face():
    c = Cam()
    c.see(face(눈썹=0.8), ex.BASE_S + 1)
    assert c.see(face(눈썹=0.8), 30) == 0
    assert c.see(face(눈썹=0.9, 눈=0.6, 입꼬리=0.4), 30) == 1


def test_a_trembling_usual_face_needs_a_bigger_change():
    c = Cam()
    c.see(face(눈썹=0.5), ex.BASE_S + 1, wobble=0.15)
    assert c.w.wide["눈썹"] > 0.5 and c.see(face(눈썹=0.95), 30) == 0


def test_no_base_without_enough_faces():
    c = Cam()
    c.see(face(), 1)
    c.see(None, ex.BASE_S)
    c.see(face(), 1)
    assert c.w.base is None


def test_a_glimpse_after_a_long_gap_is_not_enough(cam):
    cam.see(face(눈썹=0.9), 1)
    cam.see(None, 60)
    assert cam.see(face(눈썹=0.9), 1) == 0


class Frame:
    def __init__(self, shapes):
        self.shapes = shapes

    def copy(self):
        return self


def test_runner_retries_until_the_nurse_screen_is_there(monkeypatch):
    monkeypatch.setattr(ex, "BASE_S", 5.0)
    monkeypatch.setattr(ex, "BASE_N", 10)
    t, sent, seen = [0.0], [], threading.Event()

    def send(url):
        sent.append(t[0])
        return len(sent) >= 3

    def faces():
        return lambda frame: (seen.set(), (frame.shapes, 0.0))[1]
    r = ex.Runner("http://x", faces, send, lambda: t[0])

    def show(shapes, seconds):
        for _ in range(round(seconds * ex.FPS)):
            t[0] += 1 / ex.FPS + 1e-6
            seen.clear()
            r.feed(Frame(shapes))
            assert seen.wait(2)
            time.sleep(0.001)
    show(face(), 6)
    show(face(눈썹=0.9), 20)
    r.close()
    r.join(2)
    assert len(sent) == 3 and sent[1] - sent[0] >= 5


def test_no_model_does_not_break_the_gaze(capsys):
    def broken():
        raise OSError("모델 없음")
    r = ex.Runner("", broken)
    r.join(2)
    for _ in range(3):
        r.next = 0
        r.feed(Frame(None))                                     # 멈추지 않는다
    assert "켜지 못했어요" in capsys.readouterr().out


@pytest.mark.skipif("EXPRESSION_PHOTOS" not in os.environ, reason="진짜 모델과 사진이 있을 때만")
def test_real_model(monkeypatch):
    """폴더의 lena.jpg(평온한 얼굴)를 평소로 보고 portrait.jpg(찡그리며 웃는 얼굴)로 바뀐다. 다른 사람이라 표정 값이 이어지는지만 본다."""
    cv2 = pytest.importorskip("cv2")
    d = os.environ["EXPRESSION_PHOTOS"]
    faces, w, t = ex.Faces(os.path.join(d, "face_landmarker.task")), ex.Watch(), 0.0
    got = {}
    for name, n in (("lena.jpg", 110), ("portrait.jpg", 25)):
        im = cv2.imread(os.path.join(d, name))
        im = cv2.resize(im, (640, 640 * im.shape[0] // im.shape[1]))
        for _ in range(n):
            t += 1 / ex.FPS
            shapes, turn = faces(im)
            got[name] = got.get(name, 0) + w(shapes, turn, t)
        print(name, turn, w.score)
    faces.close()
    assert got == {"lena.jpg": 0, "portrait.jpg": 1}
