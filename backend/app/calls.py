"""간호사 호출 목록. 껐다 켜도 확인하지 않은 호출이 남는다. 환자가 한 말은 화면에만 보이고 파일에 적지 않는다."""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime
from pathlib import Path


class Calls:
    def __init__(self, path, keep: int, clock=datetime.now):
        self.path, self.keep, self.clock = Path(path), keep, clock
        self.lock, self.rows = threading.Lock(), {}
        self.lost = ""                                   # 파일에 적지 못했으면 그 이유 (화면에 보인다)
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for x in lines:
            try:
                d = json.loads(x)
                if "acked" in d:
                    self.rows[d["id"]].update(acked=d["acked"], by=d["by"])
                else:
                    self.rows[d["id"]] = {**d, "said": "", "n": 1, "acked": "", "by": ""}
            except (ValueError, KeyError):
                pass                                     # 쓰다가 꺼진 줄
        self._trim()

    def _trim(self) -> None:
        done = [i for i, r in self.rows.items() if r["acked"]]
        for i in done[:max(0, len(self.rows) - self.keep)]:           # 확인하지 않은 것은 버리지 않는다
            del self.rows[i]

    def _write(self, d: dict) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
            self.lost = ""
        except OSError as e:                             # 적지 못해도 화면에는 울린다
            self.lost = f"호출 기록을 저장하지 못하고 있어요 ({e.strerror})"

    def _now(self) -> str:
        return self.clock().strftime("%F %T")

    def add(self, reason: str, urgent: bool, i: str = "", said: str = "", merge: bool = False) -> str:
        """같은 id는 한 번만 (긴급은 voice와 manager 두 곳에서 온다). merge: 확인 전인 같은 이유의 호출이 있으면 횟수만 늘린다."""
        with self.lock:
            if i in self.rows:
                self.rows[i]["said"] = self.rows[i]["said"] or said
                return i
            if merge:
                for r in self.rows.values():
                    if not r["acked"] and r["reason"] == reason:
                        r["n"] += 1
                        r["t"] = self._now()
                        return r["id"]
            i = i or uuid.uuid4().hex
            d = {"id": i, "t": self._now(), "urgent": bool(urgent), "reason": reason}
            self.rows[i] = {**d, "said": said, "n": 1, "acked": "", "by": ""}
            self._write(d)
            self._trim()
            return i

    def ack(self, i: str, by: str) -> bool:
        with self.lock:
            r = self.rows.get(i)
            if r is None:
                return False
            if not r["acked"]:
                r.update(acked=self._now(), by=by)
                self._write({"id": i, "acked": r["acked"], "by": by})
            return True

    def list(self) -> list:
        """확인 안 한 긴급 → 확인 안 한 것 → 확인한 것. 그 안에서는 최근 것부터."""
        with self.lock:
            rows = [dict(r) for r in self.rows.values()]
        rows.sort(key=lambda r: r["t"], reverse=True)
        return sorted(rows, key=lambda r: (bool(r["acked"]), not r["urgent"]))
