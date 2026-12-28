"""꽂기 방법의 성적을 시뮬에서 잰다. 이 프로그램은 로봇을 움직이지 않는다.
  venvs/sim/bin/python tools/rl/plug/score.py --n 500                         기존 방식 (로봇이 쓰는 코드 그대로)
  venvs/sim/bin/python tools/rl/plug/score.py --n 500 --way careful           기존 순서 + 막히면 옆으로 옮기기.  --way random 아무 데나
  venvs/rl/bin/python tools/rl/plug/score.py --n 500 --model logs/rl/plug/<이름>/best.zip     배운 모델
"""
import argparse
import json
import multiprocessing as mp
import re
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import others
from hand import Hand, settings
from hands import answer
from rule import rule
from task import Task

WAYS = ("rule", "careful", "random")
TEST = 1_000_000                                               # 채점용 시도 번호는 여기부터. 학습에는 쓰지 않는다


def _start(net):
    global H, T, NET
    NET, T = net, Task(*settings())
    H = Hand(*settings())


def learned(t: Task) -> str:
    end, o = t.over, t.see()
    while not end:
        o, _, end = t.act(answer(NET, o))
    return t.why


def trial(a) -> dict:
    way, seed = a
    if way == "rule":
        h = H
        h.reset(seed)
        why = rule(h)
    else:
        h = T.h
        T.reset(seed)
        why = (learned if way == "model" else getattr(others, way))(T)
    return {"seed": seed, "ok": not why and h.in_hole(), "why": why or ("" if h.in_hole() else "꽂혔다고 했지만 덜 들어감"), "t": round(h.t, 2),
            "tries": h.tries, "peak": round(h.w.peak, 1), "deep": round(h.w.deep() * 1000, 1), **asdict(h.w.dice)}


def report(rows: list) -> str:
    ok, q = [r for r in rows if r["ok"]], lambda v, p: float(np.percentile(v, p)) if len(v) else float("nan")
    p, n = len(ok) / len(rows), len(rows)
    out = [f"성공 {len(ok)} / {n} ({p:.1%}, 95% 오차 ±{1.96 * (p * (1 - p) / n) ** 0.5:.1%})",
           f"성공했을 때 시간: 가운데 {q([r['t'] for r in ok], 50):.1f}초, 평균 {np.mean([r['t'] for r in ok]):.1f}초, 느린 5% {q([r['t'] for r in ok], 95):.1f}초",
           f"성공했을 때 눌러 본 자리: 가운데 {q([r['tries'] for r in ok], 50):.0f}, 느린 5% {q([r['tries'] for r in ok], 95):.0f}",
           f"가장 큰 힘: 가운데 {q([r['peak'] for r in rows], 50):.1f}N, 높은 5% {q([r['peak'] for r in rows], 95):.1f}N, 최대 {max(r['peak'] for r in rows):.1f}N"]
    return "\n".join(out + [f"실패: {k} {v}번" for k, v in Counter(re.sub(r"\d+", "#", r["why"]) for r in rows if not r["ok"]).most_common()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--way", default="rule", choices=WAYS)
    p.add_argument("--model", type=Path)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    net = None
    if a.model:
        from ppo import PPO, numbers
        a.way, net = "model", numbers(PPO.load(a.model, device="cpu").policy)
    t = time.time()
    with mp.get_context("forkserver").Pool(a.workers, _start, (net,)) as pool:
        rows = pool.map(trial, [(a.way, TEST + i) for i in range(a.n)], chunksize=2)
    print(report(rows), f"\n(계산 {time.time() - t:.0f}초)")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
