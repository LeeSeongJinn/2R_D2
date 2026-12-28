"""학습과 채점을 돕는 일꾼 프로세스들. torch를 부르지 않아 가볍다. 로봇을 움직이지 않는다."""
from __future__ import annotations

import numpy as np
from hand import settings
from task import Task

VALID = 500_000                                                # 중간 채점용 시도 번호. 마지막 채점(score.py, 1,000,000부터)과 겹치지 않는다


def begin(t: Task, seed: int) -> tuple:
    """첫 번에 꽂히지 않는 시도가 나올 때까지 넘긴다. (본 것, 쓴 번호)"""
    while True:
        o = t.reset(seed)
        if not t.over:
            return o, seed
        seed = (seed + 1000) % VALID                           # 일꾼마다 서로 다른 번호만 쓴다


def worker(pipe, first: int, many: int) -> None:
    files = settings()
    tasks, seeds = [Task(*files) for _ in range(many)], [first + i for i in range(many)]
    while True:
        what, x = pipe.recv()
        if what == "reset":
            got = [begin(t, s) for t, s in zip(tasks, seeds)]
            seeds = [s for _, s in got]
            pipe.send([o for o, _ in got])
        elif what == "step":
            out = []
            for i, (t, a) in enumerate(zip(tasks, x)):
                o, r, end = t.act(a)
                info = {}
                if end:
                    info = {"terminal_observation": o, "ok": t.ok, "t": t.h.t, "n": t.n, "TimeLimit.truncated": False}
                    o, seeds[i] = begin(t, (seeds[i] + 1000) % VALID)
                out.append((o, r, end, info))
            pipe.send(out)
        else:
            return


def answer(net: list, x) -> np.ndarray:
    for w, b in net[:-1]:
        x = np.tanh(w @ x + b)
    return net[-1][0] @ x + net[-1][1]


def _start():
    global T
    T = Task(*settings())


def play(a) -> tuple:
    net, seed = a
    o, end = T.reset(seed), T.over
    while not end:
        o, _, end = T.act(answer(net, o))
    return T.ok, T.h.t, T.n
