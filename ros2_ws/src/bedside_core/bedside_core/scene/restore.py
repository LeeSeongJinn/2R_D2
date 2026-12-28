"""저장한 테이블로 되돌릴 때, 다음에 무엇을 어디로 옮길지 고르기. ROS 없음, 길이 m.

한 번에 하나만 고른다. 부르는 쪽은 하나를 옮길 때마다 테이블을 다시 재어 다시 묻는다 (사람이 그사이 옮겼을 수 있다).
갈 자리에 다른 물건이 있으면 그것부터 옮기고, 서로 자리를 바꿔야 하면 하나를 빈자리로 비켜 둔다.
여기서는 순서만 정한다. 정말 갈 수 있는지는 옮길 때 put_back이 카메라로 다시 재어 검사한다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Thing:
    label: str
    name: str
    x: float
    y: float
    r: float                    # 위에서 본 반지름 (긴 대각선의 절반)


@dataclass(frozen=True)
class Step:
    label: str
    spots: tuple                # 놓을 (x, y) 후보들, 좋은 것부터. 제자리로 가는 것이면 하나
    park: bool = False          # 제자리가 아니라 잠깐 비켜 두는 것


def things(objects: list) -> dict:
    """저장한 것이나 지금 잰 것 → {label: Thing}. 같은 물건이 둘 이상이면 어느 것인지 모르므로 뺀다 (twins로 따로 본다)."""
    two = twins(objects)
    return {o["label"]: Thing(o["label"], o["name"], o["x"], o["y"], math.hypot(o.get("length", 0.0), o.get("width", 0.0)) / 2) for o in objects if o["label"] not in two}


def twins(objects: list) -> set:
    labels = [o["label"] for o in objects]
    return {x for x in labels if labels.count(x) > 1}


def _hits(t: Thing, x: float, y: float, others, gap: float) -> list:
    return [o for o in others if o.label != t.label and math.hypot(o.x - x, o.y - y) < o.r + t.r + gap]


def left_to_do(saved: dict, now: dict, near: float, skip=()) -> list:
    """자리가 다른 물건들의 label (저장한 순서)."""
    return [k for k, g in saved.items() if k in now and k not in skip and math.hypot(now[k].x - g.x, now[k].y - g.y) >= near]


def next_step(saved: dict, now: dict, cfg: dict, near: float, stuck=(), area=(), parked=(), fixed=()) -> Step | None:
    """다음에 할 것. 없으면 None (다 했거나, 남은 것은 할 수 없다).
    stuck: 더 해 보지 않을 물건 (손대지 않을 것, 이미 못 옮긴 것). area: 비켜 둘 만한 (x, y)들. parked: 이미 한 번 비켜 둔 물건 (되풀이하지 않는다).
    fixed: 이름을 모르거나 둘 이상이라 옮길 수 없는 것들 (Thing)."""
    todo, all_now = left_to_do(saved, now, near, stuck), [*now.values(), *fixed]
    block = {k: _hits(now[k], saved[k].x, saved[k].y, all_now, cfg["gap"]) for k in todo}
    for k in todo:
        if not block[k]:
            return Step(k, ((saved[k].x, saved[k].y),))
    for k in todo:                                             # 막고 있는 것을 비켜 둔다. 하나라도 못 비키면 이 물건은 포기
        if any(o not in now.values() or o.label in stuck or o.label in parked for o in block[k]):
            continue
        o = block[k][0]
        free = [p for p in area if not _hits(o, *p, all_now, cfg["gap"]) and not any(math.hypot(g.x - p[0], g.y - p[1]) < g.r + o.r + cfg["gap"] for g in saved.values())]
        if free:
            return Step(o.label, tuple(sorted(free, key=lambda p: math.hypot(p[0] - o.x, p[1] - o.y)))[:cfg["park_tries"]], True)
    return None


def report(saved: list, now: list, near: float, why: dict, by_hand=()) -> list:
    """끝난 뒤 저장한 것과 다른 점을 문장으로. why: {label: 못 옮긴 이유}."""
    from ..korean import josa
    a, b, out, two = things(saved), things(now), [], twins(saved) | twins(now)
    names = {o["label"]: o["name"] for o in [*saved, *now]}
    for k in dict.fromkeys(o["label"] for o in saved):
        if k in two:
            out.append(f"{josa(names[k], '이가')} 여러 개라 가려서 옮길 수 없어요")
        elif k not in b:
            out.append(f"{josa(names[k], '이가')} 안 보여요")
        elif math.hypot(a[k].x - b[k].x, a[k].y - b[k].y) >= near:
            out.append(f"{josa(names[k], '은는')} 제가 옮기지 않아요. 직접 옮겨 주세요" if k in by_hand else f"{josa(names[k], '은는')} 옮기지 못했어요" + (f": {why[k]}" if why.get(k) else ""))
    return out
