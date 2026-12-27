import pytest
from datetime import datetime

from bedside_core.config import load_config
from bedside_core.store.file_store import FileStore

NOW = datetime(2026, 12, 23, 12, 0)
CARD = """patient: P1
npo: false
swallow: normal
head_up: true
fluid_limit_ml: 1500
allergies: []
updated_at: 2026-12-23T11:00:00
"""
ITEMS = "water: {names: [물, 물통], intake: drink, ml: 200, ingredients: []}\n"


def store(tmp_path, card=CARD):
    (tmp_path / "card.yaml").write_text(card, encoding="utf-8")
    (tmp_path / "items.yaml").write_text(ITEMS, encoding="utf-8")
    return FileStore(tmp_path / "card.yaml", tmp_path / "items.yaml", tmp_path / "log" / "intakes.jsonl")


def test_card_is_reread(tmp_path):
    s = store(tmp_path)
    assert s.card().npo is False
    (tmp_path / "card.yaml").write_text(CARD.replace("npo: false", "npo: true"), encoding="utf-8")
    assert s.card().npo is True


def test_broken_or_missing_card(tmp_path):
    for text in ("npo: [", "just text", "", CARD.replace("2026-12-23T11:00:00", "어제")):
        assert store(tmp_path, text).card() is None
    s = store(tmp_path)
    (tmp_path / "card.yaml").unlink()
    assert s.card() is None


def test_intake(tmp_path):
    s = store(tmp_path)
    assert s.used_ml(NOW) == 0
    s.record_intake("water", 200, NOW)
    assert s.used_ml(NOW) == 200
    assert s.used_ml(datetime(2026, 12, 24, 1, 0)) == 0
    (tmp_path / "log" / "intakes.jsonl").write_text("깨짐\n", encoding="utf-8")
    assert s.used_ml(NOW) is None
    assert s.items()["water"].ml == 200


def test_config_merge(tmp_path):
    (tmp_path / "a.yaml").write_text("x: {y: 1, z: 2}\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("x: {z: 3}\n", encoding="utf-8")
    assert load_config(tmp_path / "a.yaml", tmp_path / "b.yaml") == {"x": {"y": 1, "z": 3}}


@pytest.mark.parametrize("content", [None, "a: [", "- 목록", "water: {names: [물]}"])
def test_broken_items_file_is_empty_not_crash(tmp_path, content):
    path = tmp_path / "items.yaml"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert FileStore(tmp_path / "card.yaml", path, tmp_path / "i.jsonl").items() == {}


def test_unchecked_ingredients_block_only_that_item(tmp_path):
    """성분을 모르는(null) 물건 하나 때문에 목록 전체가 비면 물도 휴지도 거부된다."""
    path = tmp_path / "items.yaml"
    path.write_text("water: {names: [물], intake: drink, ml: 200, ingredients: []}\nsnack: {names: [과자], intake: food, ml: 0, ingredients: null}\n", encoding="utf-8")
    items = FileStore(tmp_path / "card.yaml", path, tmp_path / "i.jsonl").items()
    assert items["water"].ingredients == () and items["snack"].ingredients is None
