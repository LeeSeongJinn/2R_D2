"""DB가 끊기면 이 PC에 저장한 환자 데이터를 쓴다."""
import time
from datetime import datetime, timedelta
from types import SimpleNamespace as O

from bedside_core.safety.patient import Card, check_delivery
from bedside_core.store.file_store import FileStore
from bedside_core.store.local_copy import LocalCopy

NOW = datetime.now()
UP = NOW - timedelta(hours=1)


class Db:
    timeout_s = 1.0

    def __init__(self, who):
        self.who, self.sent = who, []
        self.say("p1", None, None)

    patient_id = property(lambda self: self.who.id())

    def say(self, whose, card, used):
        """DB가 답했다. whose가 None이면 끊긴 것."""
        at = time.monotonic() if whose else 0.0
        self._card, self._used = (at, whose, card), (at, whose, NOW.date(), used)

    def card(self):
        return self._card[2] if self._card[1] == self.patient_id else None

    def used_ml(self, now):
        return self._used[3] if self._used[1] == self.patient_id else None

    def items(self):
        return {}

    def record_intake(self, *a):
        self.sent.append(a)
        self._used = (0.0, None, None, None)


def make(tmp_path):
    who = O(now="p1")
    who.id = lambda: who.now
    (tmp_path / "items.yaml").write_text("water: {names: [물], intake: drink, ml: 200, ingredients: []}\nmilk: {names: [우유], intake: drink, ml: 200, ingredients: [milk]}\n", encoding="utf-8")
    for p, limit in (("p1", 400), ("p2", 900)):
        (tmp_path / p).mkdir()
        (tmp_path / p / "card.yaml").write_text(f"{{patient: {p}, npo: false, swallow: normal, head_up: true, fluid_limit_ml: {limit}, allergies: [], updated_at: 2026-01-01 00:00:00}}", encoding="utf-8")
    db = Db(who)
    return who, db, LocalCopy(db, FileStore(tmp_path / "card.yaml", tmp_path / "items.yaml", tmp_path / "in.jsonl", who, str(tmp_path / "{id}")))


def test_the_saved_file_is_used_when_the_db_was_never_read(tmp_path):
    _, db, s = make(tmp_path)
    db.say(None, None, None)
    assert s.card().fluid_limit_ml == 400 and s.used_ml(NOW) == 0 and check_delivery(s.card(), s.items()["water"], 0, NOW, None).allowed


def test_the_last_card_from_the_db_comes_first_with_what_it_forbids(tmp_path):
    _, db, s = make(tmp_path)
    db.say("p1", Card("p1", False, "normal", True, 1500, (), UP, ("milk",)), 300)
    assert s.card().fluid_limit_ml == 1500 and s.used_ml(NOW) == 300
    db.say(None, None, None)
    assert s.card() == Card("p1", False, "normal", True, 1500, (), UP, ("milk",))
    assert not check_delivery(s.card(), s.items()["milk"], 0, NOW, None).allowed


def test_drinks_while_the_db_is_down_are_counted(tmp_path):
    _, db, s = make(tmp_path)
    db.say("p1", None, 300)
    s.used_ml(NOW)
    db.say(None, None, None)
    s.record_intake("water", 200, NOW + timedelta(milliseconds=5))
    assert s.used_ml(NOW) == 500 and len(db.sent) == 1


def test_a_db_that_answers_without_a_card_is_still_refused(tmp_path):
    who, db, s = make(tmp_path)
    assert s.card() is None                                   # 답은 왔고 카드가 없다
    who.now = "p2"
    assert s.card() is None and s.used_ml(NOW) is None        # 환자를 막 바꿨다. 새로 읽을 때까지 기다린다
    db.say(None, None, None)
    assert s.card().patient == "p2" and s.card().fluid_limit_ml == 900          # 다른 환자의 것을 쓰지 않는다
    who.now = None
    assert s.card() is None
