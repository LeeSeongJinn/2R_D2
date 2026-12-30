"""성분을 적지 않은 과자: 통합 프로그램에서는 거절하지 않고 옆 사람에게 알린다 (2026-12-30 사용자 결정). 로봇과 DB 없이 돈다."""
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as N

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools/act"), str(ROOT / "ros2_ws/src/bedside_core"), str(ROOT / "ros2_ws/src/bedside_robot")]
from bedside_core.safety.patient import Card as Patient, Item  # noqa: E402
from card_gate import CardGate  # noqa: E402
from tools.integrated import card as cards  # noqa: E402

SNACK = Item("snack", ("과자",), "food", 0, None)


def make(items, kind=cards.Card, **kw):
    patient = Patient("demo-01", **{"npo": False, "swallow": "normal", "head_up": True, "fluid_limit_ml": 1500, "allergies": ("milk",), "updated_at": datetime.now(), **kw})
    c = kind(N(card=lambda: patient, items=lambda: items, used_ml=lambda now: 0), None, 1.0, cards.LABELS)
    c.spare = {"snack": SNACK, "water": Item("water", ("물",), "drink", 200, None)}
    return c


@pytest.mark.parametrize("items", [{"snack": SNACK}, {"tissue": Item("tissue", ("휴지",), "none", 0, ())}])      # 뒤의 것: DB에 과자가 없다
def test_the_helper_is_told_instead_of_refusing(items):
    c = make(items)
    assert c.refuse("과자") == "" and "milk" in c.note("과자")


def test_everything_else_on_the_card_still_refuses():
    for kw in ({"npo": True}, {"swallow": "impaired"}, {"head_up": False}, {"allergies": None}):
        assert make({"snack": SNACK}, **kw).refuse("과자"), kw


def test_written_ingredients_are_compared_again():
    c = make({"snack": Item("snack", ("과자",), "food", 0, ("milk",))})
    assert "알레르기" in c.refuse("과자") and c.note("과자") == ""


def test_only_the_snack_and_only_here(monkeypatch):
    monkeypatch.setattr(cards, "WAIT_S", 0)
    assert make({"cup": SNACK}).refuse("물") and "성분" in make({"water": Item("water", ("물",), "drink", 200, None)}).refuse("물")
    assert "성분" in make({"snack": SNACK}, CardGate).refuse("과자")             # 로봇 서버는 전처럼
