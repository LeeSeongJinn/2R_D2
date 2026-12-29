"""먹여주기 동작만 하는 프로그램 (tools/act/feed_motion.py). 가짜 팔만 쓴다."""
import copy
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_feed_pick_trial import home, setup, t, tips

import feed_motion as m


def feeder(approved=True, bite=None, measure=None):
    f0, arm = setup()
    f0.c.update(approved=approved, wait_s=0.05)
    return m.FeedMotion(arm, f0.c, measure or m.made_up(f0.c), scan=True, find=f0.find, bite=bite), arm


def test_without_a_person_it_goes_to_the_mouth_place_and_puts_the_snack_back():
    f, arm = feeder()
    res, msg = f.feed(lambda: "")
    assert res == "missed" and "도로" in msg and arm.grips == ["close", "open"] and home(f, arm)
    assert tips(arm, f)[:, 0].max() > 0.85 and {"scan", "carry", "near"} <= {x["leg"] for x in f.trace}
    ends = np.array([p for _, pts, _ in arm.log for p in t.path.tips(pts, f.c)])
    assert np.linalg.norm(ends - np.array(f.c["mock"]["mouth"]), axis=1).min() > f.c["stop"]["gap"] - 0.01


def test_gives_it_when_pulled():
    f, arm = feeder(bite=lambda s: True)
    assert f.feed(lambda: "")[0] == "handed" and home(f, arm)


def test_does_not_start_before_approval():
    f, arm = feeder(approved=False)
    res, msg = f.feed(lambda: "")
    assert res == "refused" and "승인" in msg and not arm.log


def test_only_empty_moves_far_from_the_person_allow_20N():
    f, _ = feeder(bite=lambda s: True)
    assert f.feed(lambda: "")[0] == "handed"
    got = {}
    for x in f.trace:
        got.setdefault(x["leg"], set()).add(x["limit_n"])
    assert got["scan"] == got["above"] == {20}
    assert all(got[k] == {10} for k in ("down", "up", "carry", "near", "turn"))
    served = next(i for i, x in enumerate(f.trace) if x["leg"] == "near")
    away = [(a["tip"][0], b["tip"][0], b["limit_n"]) for a, b in zip(f.trace[served:], f.trace[served + 1:])]
    gap = f.c["stop"]["run_up"]
    far = max(x for x, _, _ in away)
    assert all(n == 10 for x0, x1, n in away if x0 - x1 < 0.02 or x0 > far - gap + 0.02)      # 손목 돌리기, 입 앞에서 물러나는 첫 10cm
    assert any(n == 20 and x0 > 0.60 for x0, _, n in away) and away[-1][2] == 20                # 그 뒤 홈으로


def test_only_moving_away_from_the_person_is_free():
    f, arm = feeder()
    out = t.path.offer(m.made_up(f.c)().point, m.made_up(f.c)().facing, m.path.rise(m.path.pick(f.c)["up"][-1], f.c)[-1], f.c)
    start, end = out["carry"][0], out["carry"][-1]
    arm.q = np.array(end)
    assert f._force(out["carry"][-2::-1])["total"] == 20                                        # 멀어짐
    assert f._force(out["near"])["total"] == 10                                                  # 다가감
    arm.q = np.array(start)
    assert f._force(out["carry"])["total"] == 10
    arm.q = np.array(end)
    arm.w = 0.010
    assert f._force(out["carry"][-2::-1])["total"] == 10                                        # 과자를 든 채


def test_drift_seen_on_the_robot_does_not_stop_it_but_a_push_does():
    """실물 2026-12-28: 빈손 이동에서 닿은 것 없이 최대 12.3N."""
    for n, stops in ((12.3, False), (25.0, True)):
        f, arm = feeder()
        f.c["loop"]["start_wait_s"], arm.fast = 1.0, 20.0
        arm.force = lambda: np.array([0, 0, n if arm.path is not None and f.leg in ("scan", "above") else 0.0])
        assert (f.feed(lambda: "")[0] == "halted") == stops


@pytest.mark.parametrize("error, res", [(RuntimeError("카메라가 끊겼어요"), "halted"), (t.path.NoWay("얼굴이 안 보여요"), "missed")])
def test_losing_the_camera_stops_and_losing_the_face_backs_away(error, res):
    n = []

    def measure():
        n.append(1)
        if len(n) > 1:
            raise error
        return m.made_up(f.c)()
    f, arm = feeder(measure=measure)
    got, _ = f.feed(lambda: "")
    assert got == res and (arm.stops and arm.grips == ["close"] if res == "halted" else home(f, arm))


def both(monkeypatch, bite: bool, mouths=None):
    """같은 가짜 팔·과자·입으로 (로봇 서버의 실제 팔용 코드, 이 프로그램)을 돌려 보낸 것을 모두 적는다."""
    import fetch_server as fs
    from bedside_robot.feeding import camera, run
    f0, _ = setup()
    f0.c.update(approved=True, wait_s=0.4)
    real_run, out = run.ActRun, []
    monkeypatch.setattr(t.path, "settings", lambda *a: copy.deepcopy(f0.c))
    monkeypatch.setattr(camera, "finder", lambda *a: f0.find)
    monkeypatch.setattr(camera, "follower", lambda *a: m.Pretend(lambda: SimpleNamespace(point=np.array(f0.c["mock"]["mouth"], float) + [0, mouths[-1] if mouths else 0.0, 0])))
    monkeypatch.setattr(camera, "viewer", lambda *a: (_ for _ in ()).throw(RuntimeError("화면 없음")))
    cfg = {"fetch": {"camera_lost_s": 5.0}}
    for server in (True, False):
        arm, seen, n = setup()[1], [], []
        arm.g = SimpleNamespace(g={}, on_width=None)
        point = np.array(f0.c["mock"]["mouth"], float)

        def measure(*_):
            n.append(1)
            d = mouths[min(len(n), len(mouths)) - 1] if mouths else 0.0
            return SimpleNamespace(point=point + [0, d, 0], facing=np.array([-1.0, 0.0, 0.0]))
        monkeypatch.setattr(camera, "measurer", lambda *a: measure)

        def act_run(c, *a):
            seen.append(copy.deepcopy({k: c[k] for k in ("force", "limits", "speed", "loop")}))
            return real_run(c, *a)
        monkeypatch.setattr(run, "ActRun", act_run)
        waiting = []

        def force():                                         # 입 앞에서 기다리기 시작한 뒤 사람 쪽으로 당김
            if not (bite and waiting and arm.path is None and arm.w < 0.05):
                return np.zeros(3)
            waiting.append(1)
            return t.joint_path.frame(arm.q, f0.c["limits"]["links"])[1][:, 2] * (5.0 if len(waiting) > 3 else 0.0)
        arm.force = force
        cam = SimpleNamespace(read=None)
        if server:
            b = object.__new__(fs.RealBackend)
            b.cfg, b.cam, b.arm, b.mouth, b.view, b.heads = cfg, cam, arm, None, None, None
            res = b._snack(lambda: "", lambda text: waiting.append(1) if text == run.ASK else None, lambda state: None, m.NoOne())
        else:
            class Cam:
                def __call__(self):
                    return None, time.monotonic()
            f = m.build(arm, Cam(), t.path.settings(), cfg)
            monkeypatch.setattr("builtins.print", lambda *a, **k: waiting.append(1) if a and a[0] == run.ASK else None)
            res = f.feed(lambda: "")
            monkeypatch.undo()
        out.append((res, arm, seen))
    return out


@pytest.mark.parametrize("bite, mouths, want", [(True, None, "handed"), (False, None, "missed"), (False, [0, 0.08], "missed")])
def test_moves_exactly_like_the_robot_server(monkeypatch, bite, mouths, want):
    """2026-12-28 사용자: 알레르기 검사가 든 실제 코드와 동작이 조금도 다르면 안 된다. 받음 / 안 받음 / 가는 중에 얼굴이 움직임."""
    (r1, a1, c1), (r2, a2, c2) = both(monkeypatch, bite, mouths)
    assert r1 == r2 and r1[0] == want
    assert a1.grips == a2.grips and a1.stops == a2.stops and len(a1.log) == len(a2.log) >= 8
    for (q1, p1, s1), (q2, p2, s2) in zip(a1.log, a2.log):
        assert np.array_equal(q1, q2) and np.array_equal(p1, p2) and s1 == s2
    assert repr(c1) == repr(c2) and a1.speed == a2.speed and a1.g.g["force_n"] == a2.g.g["force_n"]


def test_stops_when_the_wrist_camera_is_lost_on_the_way():
    f, arm = feeder()
    f.blind = lambda: "손목 카메라가 끊겼어요" if len(arm.log) > 3 else ""
    res, msg = f.feed(lambda: "")
    assert res == "halted" and "끊겼" in msg and arm.stops


def test_screen_shows_the_face_picture_and_falls_back_to_the_camera():
    import cv2
    raw, drawn = np.zeros((480, 848, 3), np.uint8), np.full((480, 848, 3), 200, np.uint8)
    view = SimpleNamespace(jpg=lambda: cv2.imencode(".jpg", drawn)[1].tobytes())
    img, at = m.Screen(lambda: (raw, 7.0), view)()
    assert at == 7.0 and img.shape == (480 + m.BAR, 848, 3) and img[m.BAR + 5:].mean() > 190 and img[:m.BAR].max() == 0
    assert m.Screen(lambda: (raw, 7.0), SimpleNamespace(jpg=lambda: None))()[0].max() == 0
    assert m.Screen(lambda: (None, 0.0), None)()[0] is None


@pytest.mark.parametrize("broken", [False, True])
def test_face_screen_never_changes_the_job(monkeypatch, broken):
    from bedside_robot.feeding import camera
    seen = []
    view = SimpleNamespace(start=lambda: None, say=seen.append, checked=lambda x: seen.append("입"), jpg=lambda: None)

    def viewer(*a):
        if broken:
            raise RuntimeError("화면 없음")
        return view
    monkeypatch.setattr(camera, "viewer", viewer)
    f, arm = feeder(bite=lambda s: True)
    m.show(f, lambda: (None, 0.0))
    assert f.feed(lambda: "")[0] == "handed" and home(f, arm)
    assert (not seen) if broken else ("입" in seen and any("과자를 드릴게요" in x for x in seen))


def test_face_screen_never_asks_the_robot_driver():
    """실물 2026-12-28: 그림 스레드가 두산 함수를 불러 먹여주기가 출발 전에 죽었다. 받아 둔 관절값만 써야 한다."""
    from bedside_robot.feeding import camera

    def driver():
        raise AssertionError("그림이 로봇 드라이버를 불렀다")
    q = np.zeros(6)
    arm = SimpleNamespace(joints=driver, _last=(time.monotonic(), q))
    view = camera.viewer(t.ROOT, arm, None, None, 0.05, 0.18, faces=object())
    assert view.joints() is q
    arm._last = (time.monotonic() - 1.0, q)
    with pytest.raises(RuntimeError, match="관절값"):
        view.joints()
