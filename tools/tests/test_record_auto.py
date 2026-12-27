"""record_pick.py --auto: 집어 올린 것을 다른 자리에 내려놓으며 스스로 되풀이한다. 가짜 팔과 만들어 낸 그림만 쓴다."""
import sys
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


def station(monkeypatch, tmp_path, when=lambda n: False):
    monkeypatch.setattr(rp, "wait", lambda text, *_: pytest.fail("물었다: " + text))
    monkeypatch.setattr(rp, "LOG", tmp_path / "pick_trials.jsonl")
    monkeypatch.setattr(rp, "check_episode", lambda d: [])
    st, w, cfg = tc.station("cup", {"cup": (0.60, 0.05)}, mode="record")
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
