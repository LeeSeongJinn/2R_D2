"""책상의 물건들 → 장면 그래프 (물건과 서로의 자리). AMP1 방식을 참고했다. ROS 없음, 길이 m, 각도 rad.

왼쪽·오른쪽·앞·뒤는 환자가 보는 방향으로 말한다. 앞은 환자에게 가까운 쪽이다.
어느 물건인지는 여기서 찾는다. 자리를 글로 적어 GPT에게 고르게 했더니 "컵 옆에 있는 거" 같은 말을 자주 틀렸다 (2026-12-28: 120번 중 31번).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..korean import josa

ON, LEFT, RIGHT, FRONT, BACK = "위", "왼쪽", "오른쪽", "앞", "뒤"


@dataclass(frozen=True)
class Node:
    id: str
    label: str
    name: str
    at: tuple                   # 물건 한가운데 (x, y, z)
    size: tuple = (0.0, 0.0, 0.0)      # 긴 쪽, 짧은 쪽, 높이


def _seen_by(a: Node, b: Node, yaw: float) -> tuple:
    """yaw 쪽을 보는 환자에게 a가 b에서 (오른쪽으로, 가까운 쪽으로) 떨어진 거리."""
    dx, dy = a.at[0] - b.at[0], a.at[1] - b.at[1]
    return dx * math.sin(yaw) - dy * math.cos(yaw), -(dx * math.cos(yaw) + dy * math.sin(yaw))


def relation(a: Node, b: Node, cfg: dict) -> str:
    """a가 b의 어디에 있는지 (위, 왼쪽, 오른쪽, 앞, 뒤). 옆이라고 할 만큼 가깝지 않으면 ""."""
    apart = math.hypot(a.at[0] - b.at[0], a.at[1] - b.at[1])
    if a.size[2] and b.size[2] and apart < max(b.size[0], b.size[1]) / 2 and a.at[2] - a.size[2] / 2 > b.at[2] + b.size[2] / 2 - cfg["on_tol"]:
        return ON
    if apart - (max(a.size[:2]) + max(b.size[:2])) / 2 > cfg["near"]:
        return ""
    right, front = _seen_by(a, b, cfg["patient_yaw"])
    if abs(right) >= abs(front):
        return RIGHT if right > 0 else LEFT
    return FRONT if front > 0 else BACK


def relations(nodes: list, cfg: dict) -> list:
    """[(a의 id, 어디, b의 id)]: a가 b의 어디에 있다."""
    return [(a.id, where, b.id) for a in nodes for b in nodes if a is not b for where in [relation(a, b, cfg)] if where]


SIDES = {"left": (LEFT,), "right": (RIGHT,), "front": (FRONT,), "behind": (BACK,), "beside": (LEFT, RIGHT, FRONT, BACK), "on_top": (ON,)}
ENDS = {"leftmost": (0, -1), "rightmost": (0, 1), "nearest": (1, 1), "farthest": (1, -1)}      # (어느 축, 어느 끝)


def next_to(nodes: list, side: str, reference: str, wanted: str, cfg: dict) -> list:
    """reference(label)의 그쪽 바로 옆에 있는 물건들. wanted(label)가 있으면 그 물건만 본다."""
    refs = [n for n in nodes if n.label == reference]
    return [n for n in nodes if (not wanted or n.label == wanted) and n.label != reference and any(relation(n, r, cfg) in SIDES.get(side, ()) for r in refs)]


def at_end(nodes: list, end: str, wanted: str, cfg: dict) -> list:
    """책상에서 그쪽 맨 끝의 물건. 끝이 거의 나란하면(tie) 나란한 것을 모두 준다: 부르는 쪽이 되묻는다."""
    pool = [n for n in nodes if not wanted or n.label == wanted]
    if end not in ENDS or not pool:
        return []
    axis, sign = ENDS[end]
    far = {n.id: sign * _seen_by(n, Node("", "", "", (0.0, 0.0, 0.0)), cfg["patient_yaw"])[axis] for n in pool}
    return [n for n in pool if max(far.values()) - far[n.id] < cfg["tie"]]


def from_saved(objects: list) -> list:
    """저장한 테이블(memory/episodes.py)의 물건들 → Node. 같은 물건이 둘이면 번호를 붙인다. 자리가 없는 것은 뺀다."""
    count, out = {}, []
    for o in objects:
        if not all(k in o for k in ("label", "x", "y", "z")):
            continue
        n = count[o["label"]] = count.get(o["label"], 0) + 1
        out.append(Node(o["label"] if n == 1 else f"{o['label']}_{n}", o["label"], o.get("name", o["label"]), (o["x"], o["y"], o["z"]),
                        (o.get("length", 0.0), o.get("width", 0.0), o.get("height", 0.0))))
    return out


def changes(before: list, now: list, moved: float, skip: str = "") -> list:
    """저장한 테이블과 지금 테이블이 달라진 것을 문장으로. skip: 되돌릴 물건의 label (옮겨진 것이 당연하다).
    같은 물건이 여럿이면 누가 누구인지 모르므로 개수만 견준다."""
    old, new, out = {}, {}, []
    for side, nodes in ((old, from_saved(before)), (new, from_saved(now))):
        for n in nodes:
            if n.label != skip:
                side.setdefault(n.label, []).append(n)
    for label in dict.fromkeys([*old, *new]):
        a, b = old.get(label, []), new.get(label, [])
        name = (a or b)[0].name
        if len(a) > len(b):
            out.append(f"{josa(name, '이가')} 안 보여요")
        elif len(a) < len(b):
            out.append(f"{josa(name, '이가')} 새로 있어요")
        elif len(a) == 1 and math.dist(a[0].at[:2], b[0].at[:2]) > moved:
            out.append(f"{josa(name, '이가')} 옮겨졌어요")
    return out
