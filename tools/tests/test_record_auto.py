"""record_pick.py --auto: 집어 올린 것을 다른 자리에 내려놓으며 스스로 되풀이한다. 가짜 팔과 만들어 낸 그림만 쓴다."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "act")]
import test_clutter as tc  # noqa: E402

rp = tc.ft.rp


class Watch:
    """창을 띄우지 않는 감시. when(부른 횟수)이 참이면 사람이 누른 것."""

    def __init__(self, when=lambda n: False):
        self.why, self.n, self.when = "", 0, when

    def __call__(self):
        self.n += 1
        if self.when(self.n):
            self.why = "사람이 멈춤"
        return self.why


def station(monkeypatch, tmp_path, when=lambda n: False, thing="cup"):
    monkeypatch.setattr(rp, "wait", lambda text, *_: pytest.fail("물었다: " + text))
    monkeypatch.setattr(rp, "LOG", tmp_path / "pick_trials.jsonl")
    monkeypatch.setattr(rp, "check_episode", lambda d: [])
    st, w, cfg = tc.station(thing, {thing: (0.60, 0.05)}, mode="record")
    st.c["auto"] = {**st.c["auto"], "wait_s": 0.02}
    st.rec.root, st.root, st.spots, st.watch = tmp_path / "vla", tmp_path / "vla", [], Watch(when)
    return st, w, cfg


def test_it_moves_the_cup_to_a_new_place_every_time(monkeypatch, tmp_path):
    st, w, cfg = station(monkeypatch, tmp_path)
    assert st.auto(4, np.random.default_rng(0)) == 0
    xy = np.array(st.spots) / 1000
    assert len(xy) == 4 and rp.rt.at_home(st.arm, cfg) and st.arm.width() > 0.09
    far = np.linalg.norm(xy[:, None] - xy[None], axis=2)[np.triu_indices(4, 1)]
    assert far.min() > 0.06, xy
    a = st.c["auto"]
    assert ((xy[1:] >= [a["x"][0] - 0.01, a["y"][0] - 0.01]) & (xy[1:] <= [a["x"][1] + 0.01, a["y"][1] + 0.01])).all(), xy


def test_a_stop_while_it_is_planning_is_not_forgotten(monkeypatch, tmp_path):
    st, w, cfg = station(monkeypatch, tmp_path)
    real = st._next

    def late(rng):
        st.watch.why = "사람이 멈춤"
        return real(rng)
    st._next = late
    monkeypatch.setattr(st, "once", lambda *a: pytest.fail("출발했다"))
    assert st.auto(3, np.random.default_rng(0)) == 0 and rp.rt.at_home(st.arm, cfg)


def test_it_stops_for_good_when_the_arm_was_stopped(monkeypatch, tmp_path):
    st, w, cfg = station(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(st, "once", lambda *a: calls.append(1) or "무언가에 닿은 것 같아요")
    assert st.auto(3, np.random.default_rng(0)) == 1 and len(calls) == 1


def test_it_gives_up_after_missing_twice(monkeypatch, tmp_path):
    st, w, cfg = station(monkeypatch, tmp_path)
    calls = []

    def once(*a):
        calls.append(1)
        st.last = (False, "빈손이에요", True)
        return ""
    monkeypatch.setattr(st, "once", once)
    assert st.auto(3, np.random.default_rng(0)) == 1 and len(calls) == st.c["auto"]["misses"]


def test_the_bottle_too_and_in_the_middle(monkeypatch, tmp_path):
    st, w, cfg = station(monkeypatch, tmp_path, thing="bottle")
    seen, real = [], st.once
    monkeypatch.setattr(st, "once", lambda spot, plan, goal: seen.append((spot, plan)) or real(spot, plan, goal))
    assert st.auto(2, np.random.default_rng(0)) == 0 and len(seen) == 2
    for spot, plan in seen:
        assert spot.z - spot.table == pytest.approx((spot.top - spot.table) / 2, abs=0.004) and plan.tilt > np.radians(14.9)


def test_one_bad_measurement_is_measured_again(monkeypatch, tmp_path):
    st, w, cfg = station(monkeypatch, tmp_path)
    real, n = rp.sp.look, []

    def jumpy(*a, **k):
        n.append(1)
        s = real(*a, **k)
        return replace(s, x=s.x + (0.009 if bad(len(n)) else 0.0))
    monkeypatch.setattr(rp.sp, "look", jumpy)
    bad = lambda i: i == 2  # noqa: E731
    assert st.look().x == pytest.approx(0.60, abs=0.004) and len(n) == 5         # 3, 4, 5번째가 맞는다
    n.clear()
    bad = lambda i: i % 2  # noqa: E731
    with pytest.raises(rp.sp.NotYet, match="자리가 달라요"):                      # 계속 흔들리면 출발하지 않는다
        st.look()
    assert len(n) == st.c["most_frames"]


def test_missing_it_in_one_near_picture_does_not_send_the_arm_home(monkeypatch, tmp_path):
    """실물 2026-12-27 15:19: 가까이에서 병 점수가 기준에 걸쳐 한 장 놓쳤고, 팔이 돌아왔다."""
    st, w, cfg = station(monkeypatch, tmp_path)
    st.spot, real, n = st.look(), rp.sp.again, []

    def blink(*a, **k):
        n.append(1)
        if gone(len(n)):
            raise rp.sp.NotYet("컵이 안 보여요")
        return real(*a, **k)
    monkeypatch.setattr(rp.sp, "again", blink)
    q = np.array(st.arm.joints())
    gone = lambda i: i in (1, 3)  # noqa: E731
    assert st.again(q).x == pytest.approx(0.60, abs=0.006) and len(n) == 5
    n.clear()
    gone = lambda i: True  # noqa: E731
    with pytest.raises(rp.sp.NotYet, match="안 보여요"):
        st.again(q)
    assert len(n) == st.c["most_frames"]


def test_it_finds_another_place_when_the_first_is_out_of_reach_in_the_hand(monkeypatch, tmp_path):
    """실물 2026-12-27 15:42: 든 뒤에 구석에 안 닿아 병을 7번 이어서 제자리에 놓았다."""
    st, w, cfg = station(monkeypatch, tmp_path, thing="bottle")
    real, first, holding = rp.put_back.plan, [], []
    pick = rp.side_pick.SideRun.pick
    monkeypatch.setattr(rp.side_pick.SideRun, "pick", lambda run: (pick(run), holding.append(1))[0])

    def plan(now, tilt, goal, *a, **k):
        if holding and (not first or np.hypot(goal.x - first[0].x, goal.y - first[0].y) < 0.03):
            first.append(goal)
            raise rp.side_pick.NoWay("팔이 닿지 않아요")
        return real(now, tilt, goal, *a, **k)
    monkeypatch.setattr(rp.put_back, "plan", plan)
    assert st.auto(1, np.random.default_rng(0)) == 0 and len(first) == 1
    b = w.things[0] if hasattr(w, "things") else w.bodies[0]
    assert np.hypot(b.x - 0.60, b.y - 0.05) > 0.05 and np.hypot(b.x - first[0].x, b.y - first[0].y) >= 0.03


def test_it_is_put_down_from_the_height_it_was_held_at(monkeypatch, tmp_path):
    """실물 2026-12-27 15:55: 홈에서 잰 높이가 8mm 낮아 병으로 책상을 눌렀고, 로봇이 충돌로 멈췄다."""
    st, w, cfg = station(monkeypatch, tmp_path, thing="bottle")
    real, low, seen, pick = rp.put_back.plan, 0.008, [], rp.side_pick.SideRun.pick
    goals = st.goals
    monkeypatch.setattr(st, "goals", lambda *a: [replace(g, z=g.z - low, top=g.top - low, table=g.table - low) for g in goals(*a)])
    held = []
    monkeypatch.setattr(rp.side_pick.SideRun, "pick", lambda run: (pick(run), held.append(run.spot.z))[0])
    monkeypatch.setattr(rp.put_back, "plan", lambda now, tilt, goal, *a, **k: (held and seen.append(goal.z), real(now, tilt, goal, *a, **k))[1])
    assert st.auto(1, np.random.default_rng(0)) == 0
    assert seen and all(z == pytest.approx(held[0] + st.c["auto"]["drop"]) for z in seen)
