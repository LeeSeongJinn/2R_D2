"""backend/gaze/calib.py: 책상 점 확인과 9점 시선 보정의 진행 (카메라·모델·로봇 없음)."""
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaze"))
import calib as cb  # noqa: E402

GOOD = [[250, 100], [570, 100], [530, 370], [260, 370]]


class Table:
    points = [(x, y) for y in (45, 22.5, 0) for x in (0, 22.5, 45)]

    def angle(self, x, y, z=0.0):
        return np.array([x - 22.5, y - 60.0])

    def px(self, x, y):
        return int(x), int(y)


class Est:
    """특징 = 각도. 배운 만큼 옮겨 준다."""
    shift = None

    def train(self, X, Y):
        self.shift = np.mean(Y - X, axis=0)

    def predict(self, X):
        return X + self.shift


def make(noise=0.0):
    now, said, applied, used = [0.0], [], [], Est()
    c = cb.Calib(lambda a, b: float(np.hypot(*np.subtract(a, b))), said.append, lambda t, e: applied.append((t, e)), clock=lambda: now[0])
    rng = np.random.default_rng(0)

    def run(seconds, feat=True, blink=False):
        for _ in range(int(seconds / 0.1)):
            now[0] += 0.1
            if c.active:
                i = cb.ORDER[c.k]
                c.feed(Table().angle(*Table.points[i]) + 3 + rng.normal(0, noise, 2) if feat else None, blink)
            c.step()
    return types.SimpleNamespace(c=c, run=run, said=said, applied=applied, used=used)


def test_nine_points_then_saved_once():
    t = make()
    t.c.start(Table(), t.used)
    t.run(cb.INTRO_S + 9 * (cb.WAIT_S + cb.STARE_S) + 2)
    assert not t.c.active and len(t.applied) == 1 and t.c.result["good"] and t.c.result["saved"]
    assert t.used.shift is None                                   # 쓰던 보정은 건드리지 않고 복사본을 학습한다
    assert np.allclose(t.applied[0][1].shift, -3)
    assert [s.split("번")[0][-1] for s in t.said[:9]] == [str(i + 1) for i in cb.ORDER]


def test_big_error_waits_for_a_person():
    t = make(noise=60.0)
    t.c.start(Table(), t.used)
    t.run(60)
    assert not t.c.active and not t.applied and t.c.snapshot()["can_keep"]
    assert t.c.keep()[0] and len(t.applied) == 1 and not t.c.keep()[0]


def test_no_eyes_gives_up_and_blinks_do_not_count():
    for kw in ({"feat": False}, {"blink": True}):
        t = make()
        t.c.start(Table(), t.used)
        t.run(60, **kw)
        assert not t.c.active and not t.applied and "눈을 찾지 못했어요" in t.c.message


def test_cancel_keeps_the_old_one():
    t = make()
    t.c.start(Table(), t.used)
    t.run(20)
    assert t.c.cancel() and not t.c.cancel()
    t.run(60)
    assert not t.applied and not t.c.keep()[0]


def test_points():
    ok = lambda c=GOOD, g=(45, 45), e=(55, 60): cb.check_points(c, g, e, (640, 480))   # noqa: E731
    assert ok()[0]["corners"] == GOOD and ok()[1:] == ("", "")
    assert "바뀐" in ok([GOOD[1], GOOD[0], GOOD[3], GOOD[2]])[2]    # 왼쪽·오른쪽 바뀜
    for bad in (ok([GOOD[0], GOOD[2], GOOD[1], GOOD[3]]), ok(GOOD[:3]), ok(None), ok([[1, 1], [5, 1], [5, 5], [1, 5]]), ok([[900, 1], *GOOD[1:]]),
                ok(g=(0, 45)), ok(e=("x", 60)), ok(e=(float("nan"), 60))):
        assert bad[0] is None and bad[1]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)


def center(angle, seconds=60.0, face=True):
    """가운데 점(0, -37.5)을 보라고 한 뒤 angle(시각)을 본다."""
    now, target = [0.0], [0.0, -37.5]
    c = cb.Center(lambda a, b: float(np.hypot(*np.subtract(a, b))), clock=lambda: now[0])
    while now[0] < seconds and c.state not in ("done", "failed"):
        now[0] += 0.05
        c.step(angle(now[0]) if face else None, now[0], target)
    return c, now[0]


def test_one_look_at_the_center_moves_the_gaze():
    c, took = center(lambda t: [4.0, -40.0])
    assert c.state == "done" and np.allclose(c.shift, [-4.0, 2.5]) and took < cb.WAIT_S + cb.STARE_S + 0.3 and c.n == 1
    c.restart()
    assert c.state == "wait" and not c.shift.any()


def test_a_wrong_look_is_asked_again_and_never_used():
    for bad in (lambda t: [20.0, -37.5], lambda t: [6 * np.sin(5 * t), -37.5]):      # 딴 곳, 돌아다닌 눈
        c, _ = center(bad)
        assert c.state == "failed" and not c.shift.any() and c.n == cb.TRIES + 1
    c, _ = center(lambda t: [20.0, -37.5] if t < 6 else [1.0, -37.5])                 # 두 번째에 제대로 봄
    assert c.state == "done" and np.allclose(c.shift, [-1.0, 0.0])
    assert center(None, face=False)[0].state == "wait"                               # 얼굴이 보일 때까지 기다린다
