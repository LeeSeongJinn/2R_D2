"""지식 파일을 점과 선으로 바꾸고, 조회한 경로로 동작을 고른다. Neo4j 없이 동작한다."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import yaml


@dataclass
class Graph:
    nodes: dict = field(default_factory=dict)      # 라벨 → {id: 값}
    edges: list = field(default_factory=list)      # (라벨, id, 선, 라벨, id)
    defaults: list = field(default_factory=list)   # (item id, state id)

    def node(self, label: str, id_: str, **props) -> None:
        self.nodes.setdefault(label, {})[id_] = {"id": id_, **props}

    def edge(self, a: str, a_id: str, rel: str, b: str, b_id: str) -> None:
        self.edges.append((a, a_id, rel, b, b_id))


@dataclass(frozen=True)
class Plan:
    """status: ok | needs_check | conflict | unknown_item | unavailable. ok가 아니면 동작 목록은 비어 있다."""
    status: str
    item: str = ""
    required: tuple = ()
    forbidden: tuple = ()
    reasons: tuple = ()
    message: str = ""


def norm(text: str) -> str:
    return "".join(str(text).split()).lower()


def read(path) -> Graph:
    return build(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def build(d: dict) -> Graph:
    """없는 이름을 가리키거나 별칭이 겹치면 ValueError."""
    g = Graph()
    for k, name in d["actions"].items():
        g.node("Action", k, name=name)
    for k, name in d["devices"].items():
        g.node("Device", k, name=name)
    for k, p in d["properties"].items():
        g.node("Property", k, name=p["name"])
        for a in p.get("requires", []):
            g.edge("Property", k, "REQUIRES", "Action", a)
        for a in p.get("forbids", []):
            g.edge("Property", k, "FORBIDS", "Action", a)
    for k, u in d["uses"].items():
        g.node("Use", k, name=u["name"], keys=_keys(k, u))
    for kind, s in d["states"].items():
        for value, v in s["values"].items():
            sid = f"{kind}.{value}"
            g.node("State", sid, name=v["name"], kind=kind, kind_name=s["name"])
            for p in v["properties"]:
                g.edge("State", sid, "HAS_PROPERTY", "Property", p)
    for k, i in d["items"].items():
        g.node("Item", k, name=i["name"], keys=_keys(k, i))
        for u in i.get("uses", []):
            g.edge("Item", k, "USED_FOR", "Use", u)
        for p in i.get("properties", []):
            g.edge("Item", k, "HAS_PROPERTY", "Property", p)
        for c in i.get("compatible", []):
            g.edge("Item", k, "COMPATIBLE_WITH", "Device", c)
        for part, v in i.get("parts", {}).items():
            g.node("Part", f"{k}.{part}", name=v["name"])
            g.edge("Item", k, "HAS_PART", "Part", f"{k}.{part}")
            for p in v["properties"]:
                g.edge("Part", f"{k}.{part}", "HAS_PROPERTY", "Property", p)
        for kind in i.get("states", []):
            if kind not in d["states"]:
                raise ValueError(f"{k}: 없는 상태 {kind}")
            for value in d["states"][kind]["values"]:
                g.edge("Item", k, "CAN_BE", "State", f"{kind}.{value}")
        for kind, value in i.get("now", {}).items():
            if ("Item", k, "CAN_BE", "State", f"{kind}.{value}") not in g.edges:
                raise ValueError(f"{k}: 가질 수 없는 상태 {kind}={value}")
            g.defaults.append((k, f"{kind}.{value}"))
    for a, a_id, rel, b, b_id in g.edges:
        if b_id not in g.nodes.get(b, {}):
            raise ValueError(f"{a_id} -{rel}-> 없는 {b}: {b_id}")
    for label in ("Item", "Use"):
        seen: dict = {}
        for n in g.nodes[label].values():
            for key in n["keys"]:
                if seen.setdefault(key, n["id"]) != n["id"]:
                    raise ValueError(f"이름이 겹침: {key} ({seen[key]}, {n['id']})")
    return g


def _keys(id_: str, d: dict) -> list:
    return sorted({norm(x) for x in (id_, d["name"], *d.get("aliases", []))})


def decide(item: str, kinds: dict, now: list, paths: list, max_age_h: dict, at: datetime) -> Plan:
    """kinds: 상태 종류 → 이름. now: {kind, at}. paths: {names, rel, action}.

    상태를 모르거나 오래됐거나 필요와 금지가 겹치면 동작을 고르지 않는다.
    """
    known = {n["kind"]: n["at"] for n in now}
    check = [f"{name} 모름" for kind, name in sorted(kinds.items()) if kind not in known]
    check += [f"{kinds[k]} 정보가 오래됨" for k, t in sorted(known.items()) if _old(t, max_age_h.get(k), at)]
    if check:
        return Plan("needs_check", item, message="확인 필요: " + ", ".join(check))
    req = tuple(sorted({p["action"] for p in paths if p["rel"] == "REQUIRES"}))
    ban = tuple(sorted({p["action"] for p in paths if p["rel"] == "FORBIDS"}))
    reasons = tuple(sorted(" → ".join(p["names"]) + (" (금지)" if p["rel"] == "FORBIDS" else "") for p in paths))
    both = sorted(set(req) & set(ban))
    if both:
        return Plan("conflict", item, reasons=reasons, message="필요와 금지가 겹침: " + ", ".join(both))
    return Plan("ok", item, req, ban, reasons)


def _old(stamp: str, limit_h: float | None, at: datetime) -> bool:
    if limit_h is None:
        return False
    return not timedelta(minutes=-5) <= at - datetime.fromisoformat(stamp) <= timedelta(hours=limit_h)
