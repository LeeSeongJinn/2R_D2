"""환자 카드 고치기 (store/card_book.py). 읽는 쪽(FileStore, check_delivery)과 맞는지까지 본다."""
from datetime import datetime, timedelta

import pytest
import yaml

from bedside_core.safety.patient import Item, check_delivery
from bedside_core.store.card_book import CardBook, problem
from bedside_core.store.file_store import FileStore

WATER = Item("water", ("물",), "drink", 200, ())
FORM = {"patient": "demo-01", "npo": False, "swallow": "normal", "head_up": True, "fluid_limit_ml": 1500, "allergies": []}


class Clock:
    t = datetime(2026, 12, 25, 9, 0)

    def __call__(self):
        self.t += timedelta(seconds=10)
        return self.t


@pytest.fixture
def book(tmp_path):
    return CardBook(tmp_path / "p/card.yaml", tmp_path / "p/history.jsonl", Clock())


def verdict(book, **kw):
    card = FileStore(book.card_path, book.card_path, book.card_path.with_name("in.jsonl")).card()
    return check_delivery(card, WATER, 0, book.clock.t, **kw)


def test_no_card_then_filled_then_fasting(book):
    assert not verdict(book).allowed and book.read()["updated_at"] == ""
    assert book.save(FORM, "간호사A", "") == ""
    assert verdict(book).allowed
    assert book.save({**FORM, "npo": True}, "간호사B", book.read()["updated_at"]) == ""
    assert "금식" in verdict(book).reason
    last = book.history()[0]
    assert last["by"] == "간호사B" and last["changed"] == {"npo": [False, True]}


@pytest.mark.parametrize("key", ["npo", "swallow", "fluid_limit_ml", "allergies"])
def test_empty_value_stays_empty_and_is_refused(book, key):
    assert book.save({**FORM, key: None}, "A", "") == ""
    assert book.read()[key] is None and not verdict(book).allowed


def test_someone_else_saved_first(book):
    book.save(FORM, "A", "")
    seen = book.read()["updated_at"]
    assert book.save({**FORM, "npo": True}, "B", seen) == ""
    assert "다른 사람" in book.save({**FORM, "npo": False}, "C", seen) and book.read()["npo"] is True


def test_saving_the_same_values_confirms_the_card(book):
    book.save(FORM, "A", "")
    book.clock.t += timedelta(hours=13)
    assert "오래" in verdict(book).reason
    assert book.save(FORM, "A", book.read()["updated_at"]) == "" and verdict(book).allowed and book.history()[0]["changed"] == {}


@pytest.mark.parametrize("key,value", [("patient", " "), ("npo", 1), ("npo", "false"), ("head_up", 0), ("swallow", "ok"), ("fluid_limit_ml", True), ("fluid_limit_ml", "1500"),
                                       ("fluid_limit_ml", -1), ("fluid_limit_ml", float("nan")), ("fluid_limit_ml", 1e9), ("allergies", "우유"), ("allergies", [""])])
def test_wrong_values_are_not_saved(book, key, value):
    assert problem({**FORM, key: value}) and book.save({**FORM, key: value}, "A", "") and not book.card_path.exists()


def test_name_of_the_nurse_is_needed_and_broken_card_can_be_fixed(book):
    assert "고친 사람" in book.save(FORM, " ", "")
    book.card_path.parent.mkdir(parents=True)
    book.card_path.write_text("npo: [", encoding="utf-8")
    assert book.read()["updated_at"] == "" and book.save(FORM, "A", "") == "" and verdict(book).allowed
    assert yaml.safe_load(book.card_path.read_text(encoding="utf-8"))["updated_by"] == "A"


def test_when_it_cannot_be_written_the_old_card_stays(book, monkeypatch):
    book.save(FORM, "A", "")

    def full(*_):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr("bedside_core.store.card_book.os.replace", full)
    assert "이전 카드" in book.save({**FORM, "npo": True}, "A", book.read()["updated_at"]) and book.read()["npo"] is False
