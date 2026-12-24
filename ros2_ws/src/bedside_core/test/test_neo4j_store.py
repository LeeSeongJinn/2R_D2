"""DB 없이: 조회 함수를 가짜로 바꿔 넣는다."""
import socket
import threading
import time
from datetime import datetime, timedelta

import pytest

from bedside_core.safety.patient import check_delivery
from bedside_core.store.neo4j_store import BoltGraph, Neo4jStore, PgRecords, parse_card, parse_items

NOW = datetime.now()


def row(**kw):
    p = dict(npo=False, swallow="normal", head_up=True, fluid_limit_ml=1500, allergy_checked=True,
             updated_at=NOW)
    p.update(kw.pop("p", {}))
    return {"p": p, "allergies": [], "by_condition": [], "by_medication": [], **kw}


def product(**kw):
    return {"id": "water", "names": ["물"], "intake": "drink", "ml": 200, "info_checked": True,
            "ingredients": [], **kw}


class Graph:
    def __init__(self, cards=None, products=None):
        self.cards = [row()] if cards is None else cards
        self.products = [product()] if products is None else products
        self.block, self.fail = threading.Event(), False
        self.block.set()

    def read(self, patient_id):
        self.block.wait()
        if self.fail:
            raise OSError("down")
        return self.cards, self.products


class Records:
    def __init__(self):
        self.rows, self.fail_write, self.fail_read = {}, False, False
        self.block = threading.Event()
        self.block.set()

    def used_ml(self, patient_id, day):
        self.block.wait()
        if self.fail_read:
            raise OSError("down")
        return sum(r[2] for r in self.rows.values() if r[0] == patient_id and r[3].date() == day)

    def add_intake(self, rid, patient_id, item_id, ml, ts):
        self.block.wait()
        if self.fail_write:
            raise OSError("down")
        self.rows[rid] = (patient_id, item_id, ml, ts)


def wait(cond, sec=2.0):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def make():
    stores, blockers = [], []

    def build(graph=None, records=None, timeout_s=0.3):
        graph, records = graph or Graph(), records or Records()
        s = Neo4jStore(graph, records, "demo-01", timeout_s, 0.02)
        stores.append(s)
        blockers.extend((graph.block, records.block))
        s.start()
        return s, graph, records

    yield build
    for b in blockers:
        b.set()
    for s in stores:
        s.close()


def test_reads(make):
    s, _, _ = make()
    assert s.card().patient == "demo-01" and s.items()["water"].ml == 200 and s.used_ml(datetime.now()) == 0


@pytest.mark.parametrize("cards", [[], [row(), row()], [row(allergies=[None])]])
def test_card_must_be_exactly_one_complete_patient(cards):
    assert parse_card(cards, "demo-01") is None


def test_missing_values_refuse():
    water = parse_items([product()])["water"]
    for key in ("npo", "swallow", "fluid_limit_ml", "updated_at"):
        card = parse_card([row(p={key: None})], "demo-01")
        assert not check_delivery(card, water, 0, datetime.now()).allowed, key
    assert parse_card([row(p={"allergy_checked": None})], "demo-01").allergies is None


def test_condition_and_medication_ingredients_are_forbidden():
    card = parse_card([row(by_condition=["sugar"], by_medication=["grapefruit"])], "demo-01")
    assert set(card.forbidden) == {"sugar", "grapefruit"}


def test_bad_or_unchecked_product():
    items = parse_items([product(id="a", info_checked=None), product(id="b", ml=None),
                         product(id="c", ml=-1), product(id="d", names=None), product(id=None)])
    assert items["a"].ingredients is None
    assert items["b"].intake == items["c"].intake == "invalid"
    assert set(items) == {"a", "b", "c"}


def test_slow_graph_expires_card_and_calls_stay_instant(make):
    s, graph, _ = make()
    graph.block.clear()
    time.sleep(0.5)
    t = time.monotonic()
    assert s.card() is None and s.used_ml(datetime.now()) == 0 and "water" in s.items()
    assert time.monotonic() - t < 0.05
    graph.block.set()
    assert wait(lambda: s.card() is not None)


def test_graph_error_expires_card(make):
    s, graph, _ = make()
    graph.fail = True
    assert wait(lambda: s.card() is None)


def test_records_down_only_hides_used_ml(make):
    s, _, records = make()
    records.fail_read = True
    assert wait(lambda: s.used_ml(datetime.now()) is None) and s.card() is not None


def test_recorded_intake_is_summed_and_unknown_until_reread(make):
    s, _, records = make()
    records.block.clear()
    t = time.monotonic()
    s.record_intake("water", 200, datetime.now())
    assert time.monotonic() - t < 0.05 and s.used_ml(datetime.now()) is None
    records.block.set()
    assert wait(lambda: s.used_ml(datetime.now()) == 200) and not s.record_failed


def test_failed_write_is_remembered_and_retried(make):
    s, _, records = make()
    records.fail_write = True
    s.record_intake("water", 200, datetime.now())
    assert wait(lambda: s.record_failed) and s.used_ml(datetime.now()) is None
    records.fail_write = False
    assert wait(lambda: s.used_ml(datetime.now()) == 200) and s.record_failed and len(records.rows) == 1


def test_total_of_another_day_is_not_used(make):
    s, _, _ = make()
    assert s.used_ml(datetime.now() + timedelta(days=1)) is None


def test_down_at_start(make):
    graph, records = Graph(), Records()
    graph.fail = records.fail_read = True
    s, _, _ = make(graph, records)
    assert s.card() is None and s.items() == {} and s.used_ml(datetime.now()) is None


def test_postgres_that_never_answers_does_not_block_callers():
    pytest.importorskip("psycopg2")
    server = socket.socket()                        # 연결은 받지만 답하지 않는다
    server.bind(("127.0.0.1", 0))
    server.listen(8)
    records = PgRecords(0.3, host="127.0.0.1", port=server.getsockname()[1], dbname="x", user="x", password="x")
    s = Neo4jStore(Graph(), records, "demo-01", 0.3, 0.02)
    try:
        t = time.monotonic()
        s.start()
        s.record_intake("water", 200, datetime.now())
        assert s.used_ml(datetime.now()) is None and time.monotonic() - t < 0.5
        assert s.card() is not None                 # Neo4j 쪽은 영향이 없다
        assert wait(lambda: s.record_failed, 5.0)
    finally:
        s.close()
        server.close()


def test_bolt_read_that_never_returns_is_abandoned_and_the_next_one_reconnects(monkeypatch):
    pytest.importorskip("neo4j")
    release, drivers = threading.Event(), []

    def read_once(self, driver, patient_id):
        drivers.append(driver)
        if len(drivers) == 1:
            release.wait()
        return ["card"], ["item"]

    monkeypatch.setattr(BoltGraph, "_read_once", read_once)
    graph = BoltGraph("bolt://127.0.0.1:1", "neo4j", "x", 0.1)      # 접속은 하지 않는다
    try:
        t = time.monotonic()
        with pytest.raises(TimeoutError):
            graph.read("demo-01")
        assert time.monotonic() - t < 1.0
        assert graph.read("demo-01") == (["card"], ["item"]) and drivers[0] is not drivers[1]
    finally:
        release.set()


def test_postgres_query_that_never_returns_is_abandoned_and_the_next_one_reconnects(monkeypatch):
    pytest.importorskip("psycopg2")
    release, used = threading.Event(), []

    def execute(self, conn, sql, params):
        used.append(conn)
        if len(used) == 1:
            release.wait()
        return (0,)

    class Conn:
        def close(self):
            pass

    monkeypatch.setattr(PgRecords, "_open", lambda self: Conn())
    monkeypatch.setattr(PgRecords, "_execute", execute)
    records = PgRecords(0.1)
    try:
        with pytest.raises(TimeoutError):
            records.used_ml("demo-01", datetime.now().date())
        assert records.used_ml("demo-01", datetime.now().date()) == 0 and used[0] is not used[1]
    finally:
        release.set()
