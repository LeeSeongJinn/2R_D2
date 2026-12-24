from datetime import datetime, timedelta

import pytest

from bedside_core.dialog.emergency_words import classify
from bedside_core.safety.patient import Card, Item, check_delivery

NOW = datetime(2026, 12, 23, 12, 0)
WATER = Item("water", ("물",), "drink", 100, ())
MILK = Item("milk", ("우유",), "drink", 100, ("우유",))
TISSUE = Item("tissue", ("휴지",), "none", 0, ())
RICE = Item("rice", ("밥",), "food", 0, ())


def card(**kw):
    base = dict(patient="P1", npo=False, swallow="normal", head_up=True,
                fluid_limit_ml=1500, allergies=(), updated_at=NOW)
    return Card(**{**base, **kw})


def ok(c, item=WATER, used=0):
    return check_delivery(c, item, used, NOW, 12).allowed


def test_allowed():
    assert ok(card())


@pytest.mark.parametrize("c", [
    None, card(npo=True), card(npo="false"), card(npo=None), card(swallow="impaired"), card(swallow=None),
    card(updated_at=NOW - timedelta(hours=13)), card(updated_at=NOW + timedelta(hours=1)), card(updated_at=None),
    card(fluid_limit_ml=None), card(fluid_limit_ml=True), card(fluid_limit_ml=50),
])
def test_water_refused(c):
    v = check_delivery(c, WATER, 0, NOW, 12)
    assert not v.allowed and v.reason


def test_fluid_limit_counts_used():
    assert not ok(card(fluid_limit_ml=150), used=100)
    assert ok(card(fluid_limit_ml="unlimited"), used=None)
    assert not ok(card(), used=None)


def test_tissue_ok_when_npo():
    assert ok(card(npo=True), TISSUE)


def test_allergy():
    assert not ok(card(allergies=("우유",)), MILK)
    assert not ok(card(allergies=None), MILK)
    assert ok(card(), MILK)


def test_food_needs_head_up():
    assert not ok(card(head_up=False), RICE)


def test_refusal_reasons_have_no_trigger_words():
    """거부 이유는 소리 내어 읽으므로 정지어·긴급어가 있으면 로봇이 자기 말에 멈춘다."""
    cards = [None, card(npo=True), card(npo=None), card(swallow="impaired"), card(swallow=None),
             card(updated_at=None), card(fluid_limit_ml=None), card(fluid_limit_ml=50), card(allergies=None),
             card(allergies=("우유",)), card(head_up=False)]
    reasons = [check_delivery(c, i, u, NOW, 12).reason
               for c in cards for i in (WATER, MILK, RICE) for u in (0, None)]
    assert any(reasons) and not [r for r in reasons if classify(r)]


def test_unchecked_allergies_refuse_even_plain_water():
    assert not ok(card(allergies=None), WATER)
    assert ok(card(allergies=None), TISSUE)


def test_unchecked_item_ingredients_refuse_food_and_drink_only():
    assert not ok(card(), Item("tea", ("차",), "drink", 100, None))
    assert ok(card(), Item("tissue", ("휴지",), "none", 0, None))


def test_forbidden_by_condition_or_medication_has_its_own_reason():
    v = check_delivery(card(forbidden=("sugar",)), Item("juice", ("주스",), "drink", 100, ("sugar",)), 0, NOW, 12)
    assert not v.allowed and "질환" in v.reason and not classify(v.reason)


@pytest.mark.parametrize("kw,item,word", [
    (dict(npo=True), WATER, "금식 중"), (dict(npo=None), WATER, "입력되지"), (dict(swallow="impaired"), WATER, "삼키기 어려운"),
    (dict(swallow=None), WATER, "입력되지"), (dict(fluid_limit_ml=float("nan")), WATER, "입력되지"), (dict(fluid_limit_ml=-1), WATER, "입력되지"),
    (dict(fluid_limit_ml=True), WATER, "입력되지"), (dict(head_up=None), RICE, "상체"), (dict(), Item("x", (), "gas", 0, ()), "물건 정보"),
    (dict(allergies=None), Item("patch", (), "none", 0, ("라텍스",)), "알레르기 정보"),
])
def test_each_refusal_says_its_own_reason(kw, item, word):
    """이유가 바뀌면 간호사가 엉뚱한 것을 확인한다. nan 한도는 어떤 양과 비교해도 넘지 않아 그냥 통과할 뻔한 값이다."""
    v = check_delivery(card(**kw), item, 0, NOW, 12)
    assert not v.allowed and word in v.reason


def test_food_is_given_when_sitting_up_and_exactly_the_limit_is_fine():
    assert ok(card(head_up=True), RICE)
    assert ok(card(fluid_limit_ml=200), used=100) and not ok(card(fluid_limit_ml=200), used=101)
