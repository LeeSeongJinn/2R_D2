"""환자·물건은 Neo4j, 섭취 기록은 PostgreSQL. FileStore와 같은 메서드 (구조는 docs/DB.md).

DB는 배경 스레드가 읽는다. card()·used_ml()은 메모리의 최근 값만 돌려주므로 DB가 느려도 부른 쪽이 멈추지 않는다.
마지막으로 성공한 조회를 '시작한' 때부터 timeout_s가 지나면 None이다 → 판정이 거부한다.
조회문은 여기 적힌 것만 쓴다. 드라이버는 연결할 때만 import한다.
"""
from __future__ import annotations

import logging
import math
import os
import queue
import threading
import time
import uuid
from datetime import date, datetime, timedelta
from typing import Optional

from ..safety.patient import Card, Item

log = logging.getLogger(__name__)

CARD_QUERY = """
MATCH (p:Patient {id: $id})
RETURN p {.npo, .swallow, .head_up, .fluid_limit_ml, .allergy_checked, .updated_at} AS p,
  [(p)-[:ALLERGIC_TO]->(i:Ingredient) | i.id] AS allergies,
  [(p)-[:HAS_CONDITION]->(:Condition)-[:FORBIDS_INGREDIENT]->(i:Ingredient) | i.id] AS by_condition,
  [(p)-[:TAKES]->(:Medication)-[:FORBIDS_INGREDIENT]->(i:Ingredient) | i.id] AS by_medication
"""

ITEMS_QUERY = """
MATCH (x:Product)
RETURN x.id AS id, x.names AS names, x.intake AS intake, x.ml AS ml, x.info_checked AS info_checked,
  [(x)-[:CONTAINS]->(i:Ingredient) | i.id] AS ingredients
"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
  id text PRIMARY KEY, patient_id text NOT NULL, ts timestamp NOT NULL, said text, intent text,
  item_id text, allowed boolean, reason text, result text, model text, took_ms integer);
CREATE TABLE IF NOT EXISTS intakes (
  id text PRIMARY KEY, patient_id text NOT NULL, item_id text NOT NULL, request_id text,
  ml real NOT NULL CHECK (ml >= 0), ts timestamp NOT NULL);
CREATE INDEX IF NOT EXISTS intakes_patient_ts ON intakes (patient_id, ts);
CREATE TABLE IF NOT EXISTS nurse_calls (
  call_id text PRIMARY KEY, request_id text, patient_id text NOT NULL, reason text NOT NULL,
  urgent boolean NOT NULL, ts timestamp NOT NULL, acked_at timestamp);
"""


def parse_card(rows: list, patient_id: str) -> Optional[Card]:
    """환자가 정확히 한 명이 아니거나 읽을 수 없는 값이 있으면 None."""
    try:
        if len(rows) != 1:
            return None
        row = rows[0]
        p = row["p"]
        lists = [row["allergies"], row["by_condition"], row["by_medication"]]
        if any(x is None for xs in lists for x in xs):          # id 없는 성분: 금지를 놓칠 수 있다
            return None
        at = p.get("updated_at")
        if at is not None and hasattr(at, "to_native"):
            at = at.to_native()
        if isinstance(at, datetime) and at.tzinfo is not None:
            at = at.astimezone().replace(tzinfo=None)
        checked = p.get("allergy_checked") is True
        return Card(patient_id, p.get("npo"), p.get("swallow"), p.get("head_up"), p.get("fluid_limit_ml"),
                    tuple(lists[0]) if checked else None, at if isinstance(at, datetime) else None,
                    tuple(sorted(set(lists[1]) | set(lists[2]))))
    except Exception:
        return None


def parse_items(rows: list) -> dict:
    out = {}
    for r in rows:
        label, names = r.get("id"), r.get("names")
        if not label or not names:
            continue
        intake, ml = r.get("intake"), r.get("ml")
        if intake == "none":
            ml = 0
        elif isinstance(ml, bool) or not isinstance(ml, (int, float)) or not (ml >= 0 and math.isfinite(ml)):
            intake, ml = "invalid", 0
        ingredients = r.get("ingredients")
        if r.get("info_checked") is not True or ingredients is None or None in ingredients:
            ingredients = None
        else:
            ingredients = tuple(ingredients)
        out[label] = Item(label, tuple(names), intake, ml, ingredients)
    return out


def _within(seconds: float, fn, close):
    """fn()을 seconds까지만 기다린다. 드라이버에는 응답 대기 제한이 없어서, 넘기면 그 연결을 버려야 복구된다."""
    out = []

    def work():
        try:
            out.append((fn(), None))
        except Exception as e:
            out.append((None, e))

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        threading.Thread(target=close, daemon=True).start()     # 닫기도 막힐 수 있다
        raise TimeoutError("DB 응답 없음")
    result, error = out[0]
    if error is not None:
        raise error
    return result


class Neo4jStore:
    def __init__(self, graph, records, patient_id: str, timeout_s: float, refresh_s: float, who=None):
        """graph.read(patient_id) -> (환자 행, 물건 행). records: used_ml(), add_intake(). who: 화면에서 고른 환자. 안 골랐으면 patient_id."""
        self.graph, self.records, self.default_id, self.who = graph, records, patient_id, who
        self.timeout_s, self.refresh_s = timeout_s, refresh_s
        self.record_failed = False
        self._card = (0.0, None, None)              # (조회를 시작한 시각, 환자, 값). 환자를 바꾸면 새로 읽을 때까지 없는 것이다
        self._items: dict = {}
        self._used = (0.0, None, None, None)        # (조회를 시작한 시각, 환자, 날짜, 합)
        self._writes: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._unwritten = 0
        self._closed = threading.Event()
        self._wake = threading.Event()
        self._tried = [threading.Event(), threading.Event()]

    @property
    def patient_id(self) -> Optional[str]:
        """지금 환자. 알 수 없으면 None."""
        return self.who.id(self.default_id) if self.who else self.default_id

    def start(self) -> None:
        """첫 조회를 timeout_s까지만 기다린다."""
        for target in (self._graph_loop, self._records_loop):
            threading.Thread(target=target, daemon=True).start()
        end = time.monotonic() + self.timeout_s
        for tried in self._tried:
            tried.wait(max(0.0, end - time.monotonic()))

    def close(self) -> None:
        self._closed.set()
        self._wake.set()

    # ── FileStore와 같은 메서드 ──
    def card(self) -> Optional[Card]:
        at, whose, card = self._card
        return card if whose is not None and whose == self.patient_id and time.monotonic() - at <= self.timeout_s else None

    def items(self) -> dict:
        """이름을 알아들어야 하므로 마지막으로 읽은 것을 둔다. 끊기면 card()가 None이라 전달은 거부된다."""
        return dict(self._items)

    def used_ml(self, now: datetime) -> Optional[float]:
        now_id = self.patient_id
        with self._lock:
            at, whose, day, total = self._used
            if self._unwritten or whose is None or whose != now_id or day != now.date() or time.monotonic() - at > self.timeout_s:
                return None
            return total

    def record_intake(self, label: str, ml: float, now: datetime) -> None:
        whose = self.patient_id
        if whose is None:
            raise OSError("지금 환자를 알 수 없어 섭취를 적지 못했어요")
        with self._lock:
            self._unwritten += 1                    # 다시 읽을 때까지 합을 모른다
            self._used = (0.0, None, None, None)
        self._writes.put((uuid.uuid4().hex, whose, label, ml, now))
        self._wake.set()

    # ── 배경 스레드 ──
    def _graph_loop(self) -> None:
        ok = True
        while not self._closed.is_set():
            at = time.monotonic()
            try:
                whose = self.patient_id
                cards, products = self.graph.read(whose or "")
                self._items = parse_items(products)
                self._card = (at, whose, parse_card(cards, whose) if whose else None)
                ok = True
            except Exception as e:
                if ok:                              # 끊길 때 한 번만 알린다. 오류 내용은 적지 않는다
                    log.warning("Neo4j를 읽지 못했어요: %s", type(e).__name__)
                ok, self._card = False, (0.0, None, None)
            self._tried[0].set()
            self._closed.wait(self.refresh_s)

    def _records_loop(self) -> None:
        pending, ok = None, True
        while not self._closed.is_set():
            self._wake.clear()
            try:
                while True:
                    if pending is None:
                        pending = self._writes.get_nowait()
                    rid, whose, label, ml, ts = pending
                    self.records.add_intake(rid, whose, label, ml, ts)    # 같은 id는 한 번만
                    pending = None
                    with self._lock:
                        self._unwritten -= 1
            except queue.Empty:
                pass
            except Exception as e:
                if not self.record_failed:
                    log.warning("섭취 기록을 쓰지 못했어요: %s", type(e).__name__)
                self.record_failed = True           # 이 실행 동안 마실 것을 거부한다. 쓰기는 다시 시도
            try:
                at, whose, day = time.monotonic(), self.patient_id, date.today()
                total = self.records.used_ml(whose, day) if whose else None
                with self._lock:
                    if not self._unwritten:
                        self._used = (at, whose, day, total)
                ok = True
            except Exception as e:
                if ok:
                    log.warning("PostgreSQL을 읽지 못했어요: %s", type(e).__name__)
                ok = False
                with self._lock:
                    self._used = (0.0, None, None, None)
            self._tried[1].set()
            self._wake.wait(self.refresh_s)


class BoltGraph:
    """한 스레드에서만 부른다. 읽기가 timeout_s의 3배를 넘기면 드라이버를 버리고 다음에 새로 만든다."""

    def __init__(self, uri: str, user: str, password: str, timeout_s: float):
        import neo4j
        self.timeout_s, self._query = timeout_s, neo4j.Query
        # 시드에 없는 라벨(Medication 등)을 조회마다 경고하지 않게 알림을 끈다
        self._new = lambda: neo4j.GraphDatabase.driver(
            uri, auth=(user, password), connection_timeout=timeout_s, connection_acquisition_timeout=timeout_s,
            notifications_min_severity="OFF")
        self.driver = None

    def read(self, patient_id: str):
        if self.driver is None:
            self.driver = self._new()
        driver = self.driver
        try:
            return _within(3 * self.timeout_s, lambda: self._read_once(driver, patient_id), driver.close)
        except TimeoutError:
            self.driver = None
            raise

    def _read_once(self, driver, patient_id: str):
        with driver.session(default_access_mode="READ") as s:    # 자동 재시도 없는 실행
            cards = s.run(self._query(CARD_QUERY, timeout=self.timeout_s), id=patient_id).data()
            items = s.run(self._query(ITEMS_QUERY, timeout=self.timeout_s)).data()
        return cards, items


class PgRecords:
    """연결이 끊기거나 답이 없으면 버리고 다음 호출에서 다시 연결한다. 한 스레드에서만 부른다."""

    def __init__(self, timeout_s: float, **connect):
        import psycopg2
        self.timeout_s = timeout_s
        self._connect = lambda: psycopg2.connect(
            connect_timeout=max(2, math.ceil(timeout_s)), keepalives=1, keepalives_idle=5,
            keepalives_interval=2, keepalives_count=2, tcp_user_timeout=int(timeout_s * 3000),
            options=f"-c statement_timeout={int(timeout_s * 1000)}", **connect)
        self.conn = None

    def _open(self):
        conn = self._connect()
        with conn, conn.cursor() as cur:
            cur.execute(SCHEMA)
        return conn

    def _execute(self, conn, sql: str, params):
        with conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchone() if cur.description else None

    def _run(self, sql: str, params=()):
        held = [self.conn]

        def work():
            if held[0] is None:
                held[0] = self._open()
            return self._execute(held[0], sql, params)

        def close():
            if held[0] is not None:
                held[0].close()

        try:
            result = _within(3 * self.timeout_s, work, close)
        except TimeoutError:
            self.conn = None
            raise
        except Exception:
            close()
            self.conn = None
            raise
        self.conn = held[0]
        return result

    def used_ml(self, patient_id: str, day: date) -> float:
        start = datetime.combine(day, datetime.min.time())
        row = self._run("SELECT COALESCE(SUM(ml), 0) FROM intakes WHERE patient_id = %s AND ts >= %s AND ts < %s",
                        (patient_id, start, start + timedelta(days=1)))
        return float(row[0])

    def add_intake(self, rid: str, patient_id: str, item_id: str, ml: float, ts: datetime) -> None:
        self._run("INSERT INTO intakes (id, patient_id, item_id, ml, ts) VALUES (%s, %s, %s, %s, %s) "
                  "ON CONFLICT (id) DO NOTHING", (rid, patient_id, item_id, ml, ts))


def connect(db: dict, who=None) -> Neo4jStore:
    """db: common.yaml의 db 항목. 주소와 비밀번호는 환경변수(.env)가 앞선다."""
    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        raise SystemExit(".env에 NEO4J_PASSWORD가 없어요")
    pg = db["postgres"]
    graph = BoltGraph(os.environ.get("NEO4J_URI", db["neo4j_uri"]), os.environ.get("NEO4J_USER", "neo4j"),
                      password, db["timeout_s"])
    records = PgRecords(db["timeout_s"], host=os.environ.get("POSTGRES_HOST", pg["host"]),
                        port=int(os.environ.get("POSTGRES_PORT", pg["port"])), dbname=pg["dbname"],
                        user=os.environ.get("POSTGRES_USER", pg["user"]),
                        password=os.environ.get("POSTGRES_PASSWORD") or password)
    store = Neo4jStore(graph, records, db["patient_id"], db["timeout_s"], db["refresh_s"], who)
    store.start()
    return store
