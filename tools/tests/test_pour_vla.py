"""tools/act/pour_trial.py --vla-carry: 모델이 병까지 가고, 컵 옆으로 옮기고, 기울이고, 세운다. 모델과 팔은 가짜, 로봇을 움직이지 않는다."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import pour_trial as pt  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot import side_pick, vla_pour  # noqa: E402
from fake_pour_model import FakeModel  # noqa: E402


POUR = ("carry", "tilt", "upright")          # 붓기의 세 단계. 가짜 모델에 이 이름으로 묻는다


def make(tmp_path, ask=lambda text: "", **model):
    cfg = pt.config("mock", None, True)
    st, w = pt.mock_station(cfg)
    st.watch = type("W", (), {"why": "", "__call__": lambda self: self.why})()
    t = pt.Trial(st, ask, say=lambda s: None, out=tmp_path)
    return t, st, w, FakeModel(t, **model).use()


def home(st, w) -> bool:
    return np.abs(w.joints() - st.cfg["start_joints"]).max() < 0.01


@pytest.mark.parametrize("off", [0.0, math.radians(1.0)])
def test_the_model_carries_tilts_and_rights(tmp_path, off):
    steps = []
    t, st, w, m = make(tmp_path, lambda text: steps.append(text) or "", off=off)
    assert t.once() == ("poured", "붓고 병을 제자리에 두었어요")
    assert list(dict.fromkeys(m.asked)) == ["grasp", "carry", "tilt", "upright"] and home(st, w) and w.width() == 0.1
    assert np.hypot(w.bodies[0].x - 0.60, w.bodies[0].y) < 0.006                    # 병은 제자리에
    assert [e["event"] for e in t.events] == ["model_done", "pour_tilt", "model_tilt", "pour_upright", "model_upright", "pour_done"]
    assert "컵 옆으로 옮기기 (모델)" in steps and "병 기울이기 (모델)" in steps and "병 세우기 (모델)" in steps              # 모델이 움직이기 전마다 묻는다
    assert all(e["did"] >= 0.9 and not e["why"] for e in t.events if e["event"].startswith("model_") and "did" in e)


def opens(name, path, grip):
    return path, grip * 0 + 1


def nan(name, path, grip):
    return (path * np.nan if name in POUR else path), grip


def wrong_place(name, path, grip):
    if name in POUR:
        path = path[:1].repeat(50, 0)
        path[1:, 5] += np.linspace(0.1, 1.5, 49)                                     # 들어 올린 자리에서 바로 기울이려 한다
    return path, grip


def stays(name, path, grip):
    return (path[:1] * 0 + stays.at() if name in POUR else path), grip


@pytest.mark.parametrize("bend,said", [(opens, "그리퍼를 열려"), (nan, ""), (wrong_place, "떨어진 곳에서 기울이려"), (stays, "움직이지 않으려")])
def test_a_bad_answer_never_tilts_the_bottle_and_can_be_taken_back(tmp_path, bend, said):
    t, st, w, m = make(tmp_path, bend=bend)
    stays.at = w.joints
    result, why = t.once()
    assert result == "halted" and said in why
    assert "pour_tilt" not in [e["event"] for e in t.pouring.rec.events] and t.run.held
    assert t.back() == "" and home(st, w) and np.hypot(w.bodies[0].x - 0.60, w.bodies[0].y) < 0.006


def test_stopped_while_the_model_carries_it_goes_back_the_way_it_came(tmp_path):
    t, st, w, m = make(tmp_path)

    def bend(name, path, grip):
        if name == "carry" and m.asked.count("carry") == 2:
            st.watch.why = "사람이 멈춤"
        return path, grip
    m.bend = bend
    result, why = t.once()
    assert result == "halted" and "사람이 멈춤" in why
    assert t.back() == "" and home(st, w)


@pytest.mark.parametrize("dip,goes", [(0.05, True), (0.2, False)])
def test_a_small_step_back_before_going_is_skipped(tmp_path, dip, goes):
    """진짜 모델은 조금 되돌았다가 나아간다. 많이 되도는 것은 반대쪽으로 가려는 것이다."""
    t, st, w, m = make(tmp_path)
    q = np.zeros((2, 6)) + st.cfg["start_joints"]
    q[1, 5] -= 2.0
    p = pt.pour.Pour([], list(q), 0.0, 1, None, -2.0, 0.0)
    f = np.r_[0.5 - np.linspace(0, dip, 10), np.linspace(0.5 - dip, 0.9, 30)]
    path = q[0] + f[:, None] * (q[1] - q[0])
    got = vla_pour.turn(path, np.zeros(40), vla_pour.planned(0.5, p), p, False, st.cfg)
    assert bool(got) == goes
    if goes:
        f = [vla_pour.part(x, p) for x in got]
        assert min(f) > 0.5 and f == sorted(f) and abs(f[-1] - 0.9) < 0.01


def turning(m, up):
    """지금 기울이는(up이면 세우는) 중에 물은 것인지."""
    return m.trial.pouring and len(m.trial.pouring.path) and hasattr(m.trial.pouring, "base") and m.up == up


@pytest.mark.parametrize("up", [False, True])
@pytest.mark.parametrize("how", ["back", "away", "open", "nan", "still"])
def test_the_code_finishes_when_the_model_cannot(tmp_path, up, how):
    t, st, w, m = make(tmp_path)

    def bend(name, path, grip):
        if name not in POUR or not turning(m, up):
            return path, grip
        path, now, d = path.copy(), w.joints(), t.pouring.p.turn6
        if how == "back":                                                            # 거꾸로 돈다
            path[:] = now
            path[:, 5] += np.linspace(0, 0.8, 50) * np.sign(d) * (1 if up else -1)
        if how == "away":                                                            # 옆으로 새면서 돈다
            path[:, 0] += np.linspace(0.1, 0.4, 50)
        if how == "still":
            path[:] = now
        return path * np.nan if how == "nan" else path, np.ones(50) if how == "open" else grip
    m.bend = bend
    most = []
    st.watch.__class__.__call__ = lambda self: most.append(vla_pour.part(w.joints(), t.pouring.p) if t.pouring else 0) or self.why
    assert t.once() == ("poured", "붓고 병을 제자리에 두었어요")
    e = [e for e in t.events if e["event"] == ("model_upright" if up else "model_tilt")][0]
    assert e["why"] and e["did"] < 0.1 and max(most) < 1.01 and home(st, w)


@pytest.mark.parametrize("up", [False, True])
def test_stopped_half_way_it_only_rights_the_bottle(tmp_path, up):
    """기울이다가, 또는 세우다가 멈춘 뒤 되돌아올 때 더 기울이지 않는다."""
    t, st, w, m = make(tmp_path)
    at = lambda: vla_pour.part(w.joints(), t.pouring.p)  # noqa: E731

    def look(self):
        if t.pouring and turning(m, up) and 0.3 < at() < 0.7:
            self.why = "사람이 멈춤"
        return self.why
    st.watch.__class__.__call__ = look
    result, why = t.once()
    assert result == "halted" and "사람이 멈춤" in why
    began, seen = at(), []
    assert 0.2 < began < 0.8
    st.watch.__class__.__call__ = lambda self: seen.append(at()) or self.why
    assert t.back() == "" and home(st, w)
    assert max(seen[:len(seen) // 4]) < began + 0.05


def test_the_cup_is_always_in_the_way(tmp_path):
    t, st, w, m = make(tmp_path)
    assert t.once()[0] == "poured"
    v = t.pouring
    low = joint_path.line(v.p.tilt[-1], joint_path.frame(v.p.tilt[-1], st.links)[0] - [0, 0, 0.05], st.links)      # 기울인 채 컵 쪽으로 5cm
    v.run.c = {**v.run.c, "others": []}
    v.run.load = side_pick.held_by(v.run.p, v.run.spot, st.thing, st.links)
    assert low is not None and v._blocked(v.p.tilt[-1], low)


def test_no_model_file_no_start():
    cfg = pt.config("mock", None, True)
    cfg["smolvla_pour"]["sha256"] = ""
    with pytest.raises(SystemExit, match="정해지지 않았습니다"):
        pt.model(cfg)


@pytest.mark.parametrize("tasks,want", [({"grasp": "g", "pour": "p"}, ["g", "p", "p", "p"]), ({"grasp": "g", "carry": "c", "tilt": "t", "upright": "u"}, ["g", "c", "t", "u"])])
def test_each_step_is_asked_in_the_words_the_model_learned(tasks, want):
    """붓기를 한 글로 배운 모델(v1)과 네 단계로 배운 모델 모두 (2026-12-30)."""
    said = []

    class Client:
        m = {}

        def ask(self, *a):
            said.append(self.m["task"])
    model = pt.Tasks(Client(), tasks)
    for name in ("grasp", "carry", "tilt", "upright"):
        model.at(name).ask(None, None, None)
    assert said == want
    with pytest.raises(KeyError):
        model.at("없는 일").ask(None, None, None)


def test_picking_steps_change_the_words_and_the_old_model_keeps_one():
    said = []

    class Client:
        m = {}

        def ask(self, *a):
            said.append(self.m["task"])
    new = pt.Tasks(Client(), {"cup": "all", "cup_reach": "r", "cup_close": "c", "cup_lift": "l"})
    for tasks in (new, pt.Tasks(Client(), {"cup": "all"})):
        for step in ("reach", "close", "lift"):
            tasks.at("cup").step(step).ask(None, None, None)
    assert said == ["r", "c", "l", "all", "all", "all"]
