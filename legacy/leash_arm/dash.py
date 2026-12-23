"""대시보드 화면 구성 — logs/state.json·episodes.jsonl을 읽어 보여 줄 내용을 만든다 (순수 함수, Streamlit과 분리).
파일이 없거나 쓰는 도중이어도(깨진 JSON) 대시보드는 죽지 않고 '대기'를 보여 준다."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
GATE_KO = {"task": "① 명령 검문", "action": "② 계획 검문", "commit": "③ 실행 직전", "dialog": "대화"}
KIND_KO = {"move": "이동", "halt": "정지", "resume": "재개", "grip": "그리퍼", "grasp_fail": "잡기 실패",
           "replan": "다시 계획", "handover": "건네줌", "handover_timeout": "안 받음", "contact": "바닥 닿음",
           "abort": "중단", "done": "완료", "info": "참고"}


def load_dash_config(path: Optional[str] = None) -> dict:
    with open(path or ROOT / "config" / "dashboard.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_json(path) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_episodes(path, last: int = 50) -> list:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()[-last:]
    except OSError:
        return []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue                                   # 쓰는 중인 마지막 줄 등
    return out


def count_all(path) -> dict:
    """누적 수치는 로그 파일 전체에서 센다 — 프로그램을 다시 켜도 0으로 돌아가지 않게 (state.json의 counts는 프로세스마다 새로 시작)."""
    c: dict = {"시도": 0}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                c["시도"] += 1
                c[e.get("decision")] = c.get(e.get("decision"), 0) + 1
    except OSError:
        pass
    return c


def color_of(decision: Optional[str], dcfg: dict) -> str:
    return dcfg["colors"].get(decision or "", "#888780")


def build_view(state: Optional[dict], episodes: list, dcfg: dict, totals: Optional[dict] = None) -> dict:
    """totals: count_all()로 센 전체 누적 (없으면 state.json의 counts — 이번 실행분만)."""
    st = state or {}
    gates = []
    for g in st.get("gates") or []:
        gates.append({"name": GATE_KO.get(g.get("gate"), g.get("gate", "?")), "decision": g.get("decision"),
                      "color": color_of(g.get("decision"), dcfg), "risk": float(g.get("risk", 0.0)),
                      "reasons": list(g.get("reasons") or [])})
    events = [{"t": e.get("t"), "kind": KIND_KO.get(e.get("kind"), e.get("kind")), "msg": e.get("msg", "")}
              for e in (st.get("events") or [])][-dcfg["recent_events"]:]
    counts = dict(totals if totals is not None else (st.get("counts") or {}))
    lat = [e.get("latency", {}).get("to_start_s") for e in episodes if e.get("latency", {}).get("to_start_s")]
    halts = sum(1 for e in episodes for ev in e.get("events", []) if ev.get("kind") == "halt")
    rehearsals = sum(1 for e in episodes if e.get("latency", {}).get("air_rehearsal_dz"))
    return {
        "stage": st.get("stage", "대기"),
        "command": st.get("command") or "—",
        "decision": st.get("decision"),
        "decision_color": color_of(st.get("decision"), dcfg),
        "message": st.get("message") or "",
        "gates": gates,
        "events": events,
        "metrics": {"시도": counts.get("시도", 0),
                    **{k: counts.get(k, 0) for k in ("실행", "바꿔 실행", "되묻기", "거부", "정지")},
                    "안전 정지": halts, "공중 리허설": rehearsals,
                    "평균 출발까지(초)": round(sum(lat) / len(lat), 2) if lat else None},
        "history": [{"command": e.get("command"), "decision": e.get("decision"), "message": e.get("message"),
                     "color": color_of(e.get("decision"), dcfg)} for e in episodes[-8:]][::-1],
        "ok": state is not None,
    }
