"""web/calib.py: 책상 점 확인과 9점 시선 보정의 진행 (카메라·모델·로봇 없음)."""
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web"))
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
