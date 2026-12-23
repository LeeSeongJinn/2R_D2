"""실물 평가 결과의 기록(CSV)과 성공률 계산. ROS도 로봇도 쓰지 않는다."""
from __future__ import annotations

import csv
import math
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path

FAILURES = ("못잡음", "놓침", "곽끌림", "엉뚱한곳", "시간초과", "위험정지")


@dataclass(frozen=True)
class Trial:
    time: str
    method: str          # rule, act-v1 …
    position: str
    new_position: bool   # 녹화(학습)에 쓰지 않은 자리
    success: bool
    failure: str         # 성공이면 "", 실패면 FAILURES 중 하나
    seconds: float
    note: str

    def __post_init__(self):
        if self.success != (self.failure == "") or self.failure not in ("", *FAILURES):
            raise ValueError(f"성공과 실패 종류가 맞지 않음: {self.success}, {self.failure!r}")


def append(path, trial: Trial) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, [x.name for x in fields(Trial)])
        if new:
            w.writeheader()
        w.writerow(asdict(trial))


def load(path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return [Trial(r["time"], r["method"], r["position"], r["new_position"] == "True", r["success"] == "True",
                      r["failure"], float(r["seconds"]), r["note"]) for r in csv.DictReader(f)]


def plan(positions: list, repeat: int, done: list, method: str) -> list:
    """아직 안 한 자리 목록. 중간에 멈췄다 다시 켜면 이어서 한다."""
    have = Counter(t.position for t in done if t.method == method)
    return [p for p in positions for _ in range(max(0, repeat - have[p]))]


def wilson(ok: int, n: int, z: float = 1.96) -> tuple:
    """성공률의 95% 범위. 횟수가 적으면 넓게 나온다."""
    if n == 0:
        return 0.0, 0.0
    p, d = ok / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def summary(trials: list) -> dict:
    out = {}
    for method in dict.fromkeys(t.method for t in trials):
        rows = [t for t in trials if t.method == method]
        ok = [t for t in rows if t.success]
        new = [t for t in rows if t.new_position]
        out[method] = {"n": len(rows), "ok": len(ok), "range": wilson(len(ok), len(rows)),
                       "new_n": len(new), "new_ok": sum(t.success for t in new),
                       "unsafe": sum(t.failure == "위험정지" for t in rows),
                       "seconds": sum(t.seconds for t in ok) / len(ok) if ok else None,
                       "failures": dict(Counter(t.failure for t in rows if t.failure))}
    return out
