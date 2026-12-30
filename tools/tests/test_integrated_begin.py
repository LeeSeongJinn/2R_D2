"""켤 때 물건 자리를 한 번 재는 일 (integrated/session.py begin). 가짜 팔이고, 이때 팔은 움직이지 않아야 한다."""
from types import SimpleNamespace as N

import numpy as np
import pytest

from test_integrated import SPOTS, rig  # noqa: F401  (integrated를 찾게 먼저)
from integrated import session


def begin(r, monkeypatch, capsys, blocked=""):
    saved, surveys, survey = [], [], r.table.survey
    monkeypatch.setattr(r.table, "survey", lambda *a, **kw: surveys.append(a) or survey(*a, **kw))
    monkeypatch.setattr(session.tables, "say_table", lambda *a: "표")
    store = N(clock=lambda: N(replace=lambda **kw: None), save=lambda name, got: saved.extend(got))
    s = session.Session(r.w, r.do.act, {**r.do.cfgs, "charger": {**r.do.cfgs["charger"], "blocked": blocked}}, r.table, r.do, r.do.watch, r.said.append, lambda t: "", 20, store=store, card=None)
    for st in (r.table.bottle, r.table.cup, r.table.charger):
        st.search = True                                          # run.py가 켜 두는 그대로
    was = np.array(r.w.joints())
    s.begin()
    assert not r.w.log and np.allclose(r.w.joints(), was)         # 안 보이는 물건이 있어도 둘러보지 않는다
    assert all(st.search for st in (r.table.bottle, r.table.cup, r.table.charger)) and len(surveys) == 1
    return {o["label"] for o in saved}, capsys.readouterr().out


def test_it_measures_once_and_remembers(rig, monkeypatch, capsys):  # noqa: F811
    kept, out = begin(rig({**SPOTS, "charger": (0.38, 0.0, 0.4)}), monkeypatch, capsys)
    assert kept == {"cup", "bottle"} and "모두 할 수 있는 자리" in out


@pytest.mark.parametrize("blocked", ["", "승인 전이에요"])
def test_what_is_missing_is_told_without_moving(rig, monkeypatch, capsys, blocked):  # noqa: F811
    r = rig()
    r.w.bodies.remove(r.bodies["cup"])
    kept, out = begin(r, monkeypatch, capsys, blocked)
    assert kept == {"bottle"} and "할 수 없는 것" in out and "컵:" in out and "충전기:" in out and (blocked in out)


def away(r, link=None, width=None):
    """홈에서 8도 벗어나 선 팔로 켠 것."""
    r.do.act["go_wait_s"] = 999                                   # 기다리지 않는다
    r.w.q = np.asarray(r.w.joints()) + np.radians([8, 0, 0, 0, 0, 0])
    if width is not None:
        r.w.width = lambda: width
    return session.Session(r.w, r.do.act, r.do.cfgs, r.table, r.do, r.do.watch, r.said.append, lambda t: "", 20, link, card=None)


def link():
    said = []
    return N(said=said, speak=said.append, mark=lambda: said.append("표시"), why=lambda: "", busy=False)


def test_it_goes_home_when_turned_on_away_from_home(rig):  # noqa: F811
    r, ear = rig(), link()
    s = away(r, ear)
    assert s.homeward() and session.rt.at_home(r.w, r.do.act) and not ear.busy
    assert ear.said[0] == "표시" and "홈으로 가요" in ear.said[1]


def test_at_home_nothing_moves(rig):  # noqa: F811
    r = rig()
    s = session.Session(r.w, r.do.act, r.do.cfgs, r.table, r.do, r.do.watch, r.said.append, lambda t: "", 20, card=None)
    assert s.homeward() and not r.w.log


def test_a_held_bottle_is_not_carried_home(rig):  # noqa: F811
    r = rig()
    s, was = away(r, width=0.062), np.array(r.w.joints())
    assert s.homeward() and np.allclose(r.w.joints(), was)


def test_a_stop_before_leaving_keeps_the_arm_where_it_is(rig):  # noqa: F811
    r = rig(stop=lambda w: "사람이 말로 멈춤")
    s, was = away(r), np.array(r.w.joints())
    assert s.homeward() and np.allclose(r.w.joints(), was)


def test_a_way_that_is_not_safe_ends_it(rig, monkeypatch, capsys):  # noqa: F811
    r = rig()
    s, was = away(r), np.array(r.w.joints())
    monkeypatch.setattr(r.do, "home", lambda: "길이 막힘")
    assert not s.homeward() and np.allclose(r.w.joints(), was) and "길이 막힘" in capsys.readouterr().out
