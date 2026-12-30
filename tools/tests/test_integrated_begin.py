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
