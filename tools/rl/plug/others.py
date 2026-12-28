"""비교할 다른 방법들. 모델과 똑같은 Task(같은 움직임, 같은 한계, 막히면 고칠 기회)를 쓴다. 로봇을 움직이지 않는다."""
import numpy as np
from task import SHIFT, Task

from bedside_robot.plug import spiral


def _run(t: Task, pick) -> str:
    end = t.over
    while not end:
        _, _, end = t.act(pick(t))
    return t.why


def random(t: Task) -> str:
    """가운데 다음에는 아무 데나."""
    rng = np.random.default_rng(t.h.rng.integers(1 << 31))

    def pick(t):
        a = rng.uniform(-np.pi, np.pi)
        return np.sqrt(rng.uniform()) * np.array([np.cos(a), np.sin(a)])
    return _run(t, pick)


def careful(t: Task) -> str:
    """기존 순서로 찾고, 막히면 0.5mm와 1mm 옆의 네 방향으로 옮겨 본다."""
    g = t.g
    spots, state = [np.array(s) / g["search"] for s in spiral(g["step"], g["search"])], {"i": 1}             # 0번(가운데)은 Task가 이미 눌렀다
    fixes = [(0, 0), (.5, 0), (-1, 0), (.5, .5), (0, -1)]      # 지금 자리에서 옮기는 만큼 (mm). 이어서 하면 제자리, 오른쪽, 왼쪽, 위, 아래를 본다

    def pick(t):
        if t.inside:
            return np.array(fixes[min(t.fixes, len(fixes) - 1)]) * 0.001 / SHIFT
        state["i"] += 1
        return spots[(state["i"] - 1) % len(spots)]
    return _run(t, pick)
