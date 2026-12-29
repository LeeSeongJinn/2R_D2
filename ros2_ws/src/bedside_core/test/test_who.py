"""화면에서 고른 환자를 따라 카드와 섭취 기록이 바뀐다. 모르면 거부한다."""
import time
from datetime import datetime

import pytest
import yaml

from bedside_core.store.file_store import FileStore
from bedside_core.store.neo4j_store import Neo4jStore
from bedside_core.store.who import Who

PEOPLE = [{"id": "demo-01", "name": "가"}, {"id": "demo-02", "name": "나"}]
NOW = datetime.now().replace(microsecond=0)


def card(path, patient, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"patient": patient, "npo": False, "swallow": "normal", "head_up": True, "fluid_limit_ml": 400,
                                    "allergies": [], "updated_at": NOW, **kw}), encoding="utf-8")


@pytest.fixture
def files(tmp_path):
    who = Who(tmp_path / "who.json", PEOPLE)
    card(tmp_path / "card.yaml", "old")
    card(tmp_path / "demo-01/card.yaml", "demo-01", npo=True)
    return who, FileStore(tmp_path / "card.yaml", tmp_path / "items.yaml", tmp_path / "intakes.jsonl", who, str(tmp_path / "{id}")), tmp_path


def test_nobody_chosen_is_as_before(files):
    who, store, _ = files
    assert who.id() == "" and who.id("demo-09") == "demo-09" and who.name() == "" and store.card().patient == "old"


def test_card_and_intakes_follow_the_choice(files):
    who, store, _ = files
    who.choose("demo-01")
    assert who.name() == "가" and store.card().npo is True
    store.record_intake("water", 200, NOW)
    assert store.used_ml(NOW) == 200
    who.choose("demo-02")
    assert store.card() is None and store.used_ml(NOW) == 0          # 카드가 없는 환자: 다른 사람 카드로 대신하지 않는다


def test_someone_elses_card_in_the_folder_is_refused(files):
    who, store, root = files
    card(root / "demo-02/card.yaml", "demo-01")
    who.choose("demo-02")
    assert store.card() is None


@pytest.mark.parametrize("text", ["", "{", "[]", '{"id": "demo-09"}', '{"id": ["demo-01"]}', '{"id": null}'])
def test_broken_choice_refuses_instead_of_guessing(files, text):
    who, store, root = files
    (root / "who.json").write_text(text, encoding="utf-8")
    assert who.id("demo-01") is None and who.name() is None and store.card() is None and store.used_ml(NOW) is None
    with pytest.raises(OSError):
        store.record_intake("water", 200, NOW)


def test_age_is_not_checked_when_the_limit_is_off(files):
    """card_max_age_h: null (2026-12-29 사용자 결정). 나이만 안 보고, 나머지 검사는 그대로다."""
    from datetime import timedelta
    from bedside_core.safety.patient import Item, check_delivery
    who, store, root = files
    water, late = Item("water", ("물",), "drink", 200, ()), NOW + timedelta(days=30)
    old = store.card()
    assert check_delivery(old, water, 0, late, None).allowed and not check_delivery(old, water, 0, late, 12).allowed
    assert not check_delivery(old, water, 0, NOW - timedelta(hours=1), None).allowed      # 앞날에 적힌 카드
    assert not check_delivery(None, water, 0, late, None).allowed
    who.choose("demo-01")
    assert "금식" in check_delivery(store.card(), water, 0, late, None).reason


def test_unknown_patient_is_not_written(files):
    with pytest.raises(KeyError):
        files[0].choose("demo-09")
    assert files[0].id() == ""


def test_neo4j_never_shows_the_last_patients_card(tmp_path):
    who = Who(tmp_path / "who.json", PEOPLE)
    rows = {}

    class Graph:
        slow = 0.0

        def read(self, pid):
            time.sleep(self.slow)
            return [{"p": dict(npo=pid == "demo-02", swallow="normal", head_up=True, fluid_limit_ml=1500, allergy_checked=True, updated_at=NOW),
                     "allergies": [], "by_condition": [], "by_medication": []}], []

    class Records:
        def used_ml(self, pid, day):
            return sum(ml for p, ml in rows.values() if p == pid)

        def add_intake(self, rid, pid, item, ml, ts):
            rows[rid] = (pid, ml)

    s = Neo4jStore(Graph(), Records(), "demo-01", 1.0, 0.02, who)
    s.start()
    try:
        assert s.card().patient == "demo-01"
        s.graph.slow = 0.2
        time.sleep(0.25)
        s.record_intake("water", 200, NOW)
        who.choose("demo-02")
        assert s.card() is None and s.used_ml(NOW) is None           # 새로 읽기 전에는 앞 환자의 것을 쓰지 않는다
        end = time.monotonic() + 3
        while time.monotonic() < end and (s.card() is None or s.used_ml(NOW) is None):
            time.sleep(0.01)
        assert s.card().patient == "demo-02" and s.card().npo is True and s.used_ml(NOW) == 0
        assert list(rows.values()) == [("demo-01", 200)]             # 드신 사람 앞으로 적힌다
    finally:
        s.close()
