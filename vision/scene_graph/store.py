"""Neo4j에 넣고 조회한다. 조회문은 여기 적힌 것만 쓴다 (LLM이 만든 조회문을 받지 않는다)."""
from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import neo4j
from neo4j.exceptions import DriverError, Neo4jError

from .knowledge import Graph, Plan, decide, norm

LABELS = ("Item", "Use", "Property", "Part", "State", "Action", "Device")
DOWN = (DriverError, Neo4jError, OSError)


def password(env_file) -> str:
    """환경변수가 먼저, 없으면 .env. 값은 출력하지 않는다."""
    if os.environ.get("NEO4J_PASSWORD"):
        return os.environ["NEO4J_PASSWORD"]
    p = Path(env_file)
    for line in p.read_text(encoding="utf-8").splitlines() if p.exists() else []:
        key, _, value = line.partition("=")
        if key.strip() == "NEO4J_PASSWORD" and value.strip():
            return value.strip().strip("'\"")
    raise OSError("NEO4J_PASSWORD가 없음")


# --- 트랜잭션 안에서 도는 함수 (시험은 끝에 되돌린다) ---

def write(tx, g: Graph, at: datetime) -> None:
    """이 모듈의 점만 지우고 다시 만든다. 기록된 지금 상태는 남긴다."""
    kept = tx.run("MATCH (i:Item)-[n:NOW]->(s:State) "
                  "RETURN i.id AS item, s.id AS state, s.kind AS kind, n.at AS at, n.source AS source").data()
    for label in LABELS:
        tx.run(f"MATCH (n:{label}) DETACH DELETE n").consume()
        tx.run(f"UNWIND $rows AS r CREATE (n:{label}) SET n = r", rows=list(g.nodes.get(label, {}).values())).consume()
    for a, a_id, rel, b, b_id in g.edges:
        tx.run(f"MATCH (a:{a} {{id: $a}}), (b:{b} {{id: $b}}) CREATE (a)-[:{rel}]->(b)", a=a_id, b=b_id).consume()
    possible = {(a_id, b_id) for _, a_id, rel, _, b_id in g.edges if rel == "CAN_BE"}
    kept = [k for k in kept if (k["item"], k["state"]) in possible]
    have = {(k["item"], k["kind"]) for k in kept}
    for item, state in g.defaults:
        if (item, state.split(".")[0]) not in have:
            kept.append({"item": item, "state": state, "at": at.isoformat(), "source": "knowledge.yaml"})
    for k in kept:
        _now(tx, k["item"], k["state"], k["at"], k["source"])


def _now(tx, item: str, state: str, at: str, source: str) -> bool:
    return tx.run("MATCH (i:Item {id: $item})-[:CAN_BE]->(s:State {id: $state}) "
                  "OPTIONAL MATCH (i)-[old:NOW]->(:State {kind: s.kind}) DELETE old "
                  "WITH DISTINCT i, s CREATE (i)-[:NOW {at: $at, source: $source}]->(s) RETURN s.id",
                  item=item, state=state, at=at, source=source).single() is not None


def find_item(tx, name: str):
    r = tx.run("MATCH (i:Item) WHERE $key IN i.keys RETURN i.id AS id, i.name AS name", key=norm(name)).single()
    return r and r.data()


def items_for(tx, use: str) -> list:
    return tx.run("MATCH (i:Item)-[:USED_FOR]->(u:Use) WHERE $key IN u.keys "
                  "RETURN i.id AS id, i.name AS name ORDER BY id", key=norm(use)).data()


def set_state(tx, name: str, kind: str, value: str, at: datetime, source: str) -> bool:
    """등록 안 된 물체이거나 가질 수 없는 상태면 False."""
    item = find_item(tx, name)
    return bool(item) and _now(tx, item["id"], f"{kind}.{value}", at.isoformat(), source)


def plan(tx, name: str, max_age_h: dict, at: datetime) -> Plan:
    item = find_item(tx, name)
    if item is None:
        return Plan("unknown_item", message=f"정보 없음: {name}")
    i = item["id"]
    kinds = tx.run("MATCH (:Item {id: $i})-[:CAN_BE]->(s) RETURN DISTINCT s.kind AS k, s.kind_name AS n", i=i).data()
    now = tx.run("MATCH (:Item {id: $i})-[n:NOW]->(s) RETURN s.kind AS kind, n.at AS at", i=i).data()
    paths = tx.run("MATCH p = (:Item {id: $i})-[:HAS_PART|NOW|HAS_PROPERTY*1..2]->(:Property)"
                   "-[r:REQUIRES|FORBIDS]->(a:Action) "
                   "RETURN [n IN nodes(p) | n.name] AS names, type(r) AS rel, a.id AS action", i=i).data()
    return decide(i, {k["k"]: k["n"] for k in kinds}, now, paths, max_age_h, at)


class Store:
    """plan과 find는 Neo4j가 꺼져 있어도 예외를 던지지 않는다."""

    def __init__(self, cfg: dict, env_file):
        self.cfg, self.driver, self.error = cfg, None, ""
        try:
            t = cfg["timeout_s"]
            self.driver = neo4j.GraphDatabase.driver(
                os.environ.get("NEO4J_URI", cfg["uri"]), auth=("neo4j", password(env_file)),
                connection_timeout=t, connection_acquisition_timeout=t, max_transaction_retry_time=0,   # 다시 시도하지 않고 바로 "정보 없음"
                notifications_min_severity="OFF")   # 첫 실행의 "아직 없는 이름" 경고를 끈다
        except DOWN as e:
            self.error = str(e)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.driver:
            self.driver.close()

    def _run(self, mode, fn, *args):
        if self.driver is None:
            raise OSError(self.error)
        with self.driver.session(default_access_mode=mode) as s:
            work = neo4j.unit_of_work(timeout=self.cfg["timeout_s"])(fn)
            return (s.execute_read if mode == neo4j.READ_ACCESS else s.execute_write)(work, *args)

    def load(self, g: Graph) -> None:
        if self.driver is None:
            raise OSError(self.error)
        with self.driver.session() as s:
            for label in LABELS:
                s.run(f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS "
                      f"FOR (n:{label}) REQUIRE n.id IS UNIQUE").consume()
        self._run(neo4j.WRITE_ACCESS, write, g, _utc())

    def set_state(self, name: str, kind: str, value: str, source: str) -> bool:
        return self._run(neo4j.WRITE_ACCESS, set_state, name, kind, value, _utc(), source)

    def plan(self, name: str) -> Plan:
        try:
            return self._run(neo4j.READ_ACCESS, plan, name, self.cfg["state_max_age_h"], _utc())
        except DOWN as e:
            return Plan("unavailable", message=f"정보 없음: Neo4j 조회 실패 ({type(e).__name__})")

    def find(self, use: str) -> tuple:
        """(ok | unknown_use | unavailable, 물체 목록)"""
        try:
            rows = self._run(neo4j.READ_ACCESS, items_for, use)
        except DOWN:
            return "unavailable", []
        return ("ok" if rows else "unknown_use"), rows


def _utc() -> datetime:
    return datetime.now(UTC)
