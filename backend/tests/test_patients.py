import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "ros2_ws/src/bedside_core")]

from backend.app.patients import Patients  # noqa: E402
from backend.app.state import State  # noqa: E402
from bedside_core.safety.patient import Card, Item  # noqa: E402
from bedside_core.store.who import Who  # noqa: E402

NOW = datetime(2026, 12, 29, 12, 0)
CFG = {"tiles": ["water"], "fresh_s": 1.5, "result_show_s": 8.0, "call_show_s": 15.0}

ITEMS = {"water": Item("water", ("물",), "drink", 200, ()), "tissue": Item("tissue", ("휴지",), "none", 0, ())}


def card(**kw):
    return Card(**{"patient": "a", "npo": False, "swallow": "normal", "head_up": True, "fluid_limit_ml": 400, "allergies": (), "updated_at": NOW, "forbidden": (), **kw})


@pytest.fixture
def made(tmp_path):
    np.savez(tmp_path / "v.npz", prints=np.eye(2), model="m", names=np.array(["가", "가"]))
    store = SimpleNamespace(card=lambda: store.now, now=card(), items=lambda: ITEMS, used_ml=lambda now: store.used, used=0)
    return Patients(Who(tmp_path / "who.json", [{"id": "a", "name": "가"}, {"id": "b", "name": "나"}]), store, tmp_path / "v.npz", 12, lambda: NOW), store, tmp_path


def test_choosing_shows_the_name_and_what_is_missing(made):
    p, store, _ = made
    assert p.view()["id"] == "" and p.view()["problem"] == "" and [q["voice"] for q in p.view()["people"]] == [True, False]
    assert p.choose("a", True) == 200 and (p.view()["name"], p.view()["problem"]) == ("가", "")
    store.now = card(updated_at=NOW - timedelta(hours=13))
    assert "오래" in p.view()["problem"]
    store.now = None
    p.choose("b", True)
    assert "카드가 없어서" in p.view()["problem"] and "목소리가" in p.view()["problem"]


def test_unknown_or_busy_changes_nothing(made):
    p, _, root = made
    assert [p.choose(x, True) for x in ("c", None, ["a"], 1)] == [400] * 4 and p.choose("a", False) == 409 and p.view()["id"] == ""
    (root / "who.json").write_text("{", encoding="utf-8")
    assert "다시 골라" in p.view()["problem"]


def test_only_while_the_robot_rests():
    t = [0.0]
    s = State(CFG, {"water": ("물",)}, lambda: t[0])
    task = lambda result, step="": s.on_task(request_id="1", step=step, result=result, item="water", reason="")
    assert s.resting()                                    # 둘 다 꺼져 있다
    task("idle")
    assert not s.resting()                                # robot 소식만 없다: 모르면 안 된다
    s.on_robot(False, False, "")
    assert s.resting()
    for step in ("find", "confirm", "grasp"):
        task("running", step)
        assert not s.resting()
    task("cancelled")
    s.on_robot(False, False, "이동")                       # 취소했지만 팔은 아직 움직인다
    assert not s.resting()
    s.on_robot(True, True, "")
    assert not s.resting()
    s.on_robot(False, False, "")
    assert s.resting()


def test_what_cannot_be_given(made):
    p, store, _ = made
    p.choose("a", True)
    see = lambda: p.view()["cannot"]
    assert see() == {}
    store.used = 400
    assert see() == {"water": "오늘 한도 넘음"}
    store.now, store.used = card(npo=True), 0
    assert see() == {"water": "금식 중"}
    store.now = card(swallow="impaired", fluid_limit_ml="unlimited")
    assert see() == {"water": "삼키기 어려움"}
    store.now, store.used = card(), None                   # 마신 양을 못 읽었다
    assert see() == {"water": "확인 필요"}
    store.now = None
    assert see() == {}
