"""에피소드 로그 — logs/episodes.jsonl(한 줄에 명령 하나) + logs/state.json(대시보드용 최신 상태).

state.json은 임시 파일에 쓴 뒤 이름을 바꿔(원자적) 대시보드가 반쯤 쓰인 파일을 읽지 않게 한다.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from .config import resolve
from .types import Episode, ExecEvent


def _default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "value"):
        return o.value
    raise TypeError(f"JSON으로 바꿀 수 없음: {type(o).__name__}")


class EpisodeLogger:
    def __init__(self, cfg: dict, log_dir: Optional[str] = None):
        self.dir = Path(log_dir or resolve(cfg, cfg["logging"]["dir"]))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n_recent = cfg["logging"]["state_recent_events"]
        self.episodes_path = self.dir / "episodes.jsonl"
        self.state_path = self.dir / "state.json"
        self.state: dict = {"updated": time.time(), "stage": "대기", "command": None, "decision": None,
                            "message": None, "gates": [], "events": [], "counts": {}}

    def write_episode(self, ep: Episode) -> None:
        d = asdict(ep)
        d["decision"] = ep.decision.value
        with open(self.episodes_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False, default=_default) + "\n")
        c = self.state["counts"]
        c[ep.decision.value] = c.get(ep.decision.value, 0) + 1
        c["시도"] = c.get("시도", 0) + 1
        self.update(stage="대기", command=ep.command, decision=ep.decision.value, message=ep.message,
                    gates=ep.gates, latency=ep.latency)

    def event(self, ev: ExecEvent) -> None:
        evs = self.state["events"] + [{"t": round(ev.t, 2), "kind": ev.kind, "msg": ev.msg}]
        self.update(events=evs[-self.n_recent:])

    def update(self, **kw) -> None:
        self.state.update(kw)
        self.state["updated"] = time.time()
        fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".state", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False, default=_default)
        os.replace(tmp, self.state_path)

    def read_episodes(self) -> list:
        if not self.episodes_path.exists():
            return []
        with open(self.episodes_path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
