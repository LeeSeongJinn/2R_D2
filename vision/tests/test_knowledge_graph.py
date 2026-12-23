"""물건 지식 그래프 시험. Neo4j가 꺼져 있으면 db가 필요한 시험만 건너뛴다. db 시험은 끝에 모두 되돌린다."""
from datetime import UTC, datetime, timedelta

import pytest
import yaml

from vision.scene_graph import store as st
from vision.scene_graph.knowledge import build, decide, read
from vision.settings import ROOT, load_config

CFG = load_config()["knowledge_graph"]
FILE = ROOT / CFG["file"]
AGE = CFG["state_max_age_h"]
NOW = datetime(2026, 12, 23, 12, tzinfo=UTC)


def raw():
    return yaml.safe_load(FILE.read_text(encoding="utf-8"))


# --- Neo4j 없이 ---

def test_file_builds_and_has_no_required_and_forbidden_clash():
    g = read(FILE)
    assert set(g.nodes["Item"]) == {"bottle", "cup", "tissue_box", "charger"}
    assert g.defaults == [("bottle", "contents.gravel")]


@pytest.mark.parametrize("change, message", [
    (lambda d: d["properties"]["heavy"]["requires"].append("fly"), "fly"),
    (lambda d: d["items"]["cup"].update(aliases=["물"]), "이름이 겹침"),
    (lambda d: d["items"]["cup"].update(now={"plug": "plugged"}), "가질 수 없는 상태"),
    (lambda d: d["items"]["cup"].update(states=["color"]), "없는 상태"),
])
def test_bad_file_is_rejected(change, message):
    d = raw()
    change(d)
    with pytest.raises(ValueError, match=message):
        build(d)


def test_clash_and_old_state_choose_nothing():
    paths = [{"names": ["a"], "rel": r, "action": "tilt"} for r in ("REQUIRES", "FORBIDS")]
    p = decide("x", {}, [], paths, {}, NOW)
    assert (p.status, p.required) == ("conflict", ())
    old = [{"kind": "plug", "at": (NOW - timedelta(hours=2)).isoformat()}]
    p = decide("x", {"plug": "꽂힘 여부"}, old, paths[:1], {"plug": 1}, NOW)
    assert (p.status, p.required) == ("needs_check", ())


def test_server_down_and_missing_password_do_not_raise(monkeypatch, tmp_path):
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
    with st.Store(CFG, tmp_path / "none") as s:
        assert s.plan("물통").status == "unavailable"
    monkeypatch.setenv("NEO4J_PASSWORD", "x")
    monkeypatch.setenv("NEO4J_URI", "bolt://127.0.0.1:1")
    with st.Store(CFG, tmp_path / "none") as s:
        assert s.plan("물통").status == "unavailable"
        assert s.find("마시기") == ("unavailable", [])


# --- Neo4j에서 ---

@pytest.fixture
def tx():
    with st.Store(CFG, ROOT / CFG["env_file"]) as s:
        try:
            if s.driver is None:
                raise OSError(s.error)
            s.driver.verify_connectivity()
        except st.DOWN as e:
            pytest.skip(f"Neo4j에 접속할 수 없음: {type(e).__name__}")
        with s.driver.session() as session, session.begin_transaction() as t:
            t.run("MATCH ()-[n:NOW]->() DELETE n").consume()
            st.write(t, read(FILE), NOW)
            yield t
            t.rollback()


def count(tx):
    return tx.run("MATCH (n) OPTIONAL MATCH (n)-[r]->() RETURN count(DISTINCT n) AS n, count(r) AS r").single().data()


def test_find_by_use(tx):
    assert [i["id"] for i in st.items_for(tx, "마시기")] == ["bottle", "cup"]
    assert st.items_for(tx, "마실거") == st.items_for(tx, "drink")
    assert st.items_for(tx, "날기") == []


def test_gravel_then_water(tx):
    p = st.plan(tx, "water", AGE, NOW)
    assert p.status == "ok"
    assert p.required == ("carry_upright_slow", "check_slip", "measure_without_depth")
    assert "물통 → 자갈 → 안에서 쏠림 → 세워서 천천히 옮기기" in p.reasons
    assert st.set_state(tx, "물통", "contents", "water", NOW, "test")
    p = st.plan(tx, "물통", AGE, NOW)
    assert p.required == ("carry_upright_slow", "measure_without_depth")
    assert "pass_over_power" in p.forbidden
    assert not any("자갈" in r for r in p.reasons)


def test_charger_needs_plug_state(tx):
    assert st.plan(tx, "충전기", AGE, NOW).status == "needs_check"
    assert st.set_state(tx, "충전기", "plug", "plugged", NOW, "test")
    p = st.plan(tx, "충전기", AGE, NOW)
    assert "deliver_connector_only" in p.required and "deliver_whole" not in p.required
    assert {"pull_cable", "unplug"} <= set(p.forbidden)
    assert st.plan(tx, "충전기", AGE, NOW + timedelta(hours=2)).status == "needs_check"
    assert st.set_state(tx, "충전기", "plug", "unplugged", NOW, "test")
    assert "deliver_whole" in st.plan(tx, "충전기", AGE, NOW).required


def test_unknown_item_and_impossible_state(tx):
    assert st.plan(tx, "가위", AGE, NOW).status == "unknown_item"
    assert not st.set_state(tx, "물통", "plug", "plugged", NOW, "test")
    assert not st.set_state(tx, "가위", "contents", "water", NOW, "test")


def test_reload_keeps_counts_and_state(tx):
    st.set_state(tx, "물통", "contents", "water", NOW, "test")
    before = count(tx)
    st.write(tx, read(FILE), NOW)
    assert count(tx) == before
    assert "자갈" not in str(st.plan(tx, "물통", AGE, NOW).reasons)
