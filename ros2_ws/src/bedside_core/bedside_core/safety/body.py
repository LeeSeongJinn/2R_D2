"""그리퍼·카메라·손목이 테이블이나 잡을 물건에 닿는지, 움직이기 전에 길 전체를 본다. ROS 없음, 길이 m, 각도 rad.

joint_path.check는 손끝 한 점만 본다. 그리퍼를 옆으로 눕히면 손바닥과 손목이 물건 쪽으로 내려오므로, 부품을 상자로 놓고 따로 본다.
상자는 손끝 좌표계(x 손가락이 벌어지는 쪽, y 카메라 쪽, z 앞)의 [최소, 최대]이고, 부품 하나가 상자 여러 개일 수 있다.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from ..korean import josa
from .joint_path import WRIST, bones, frame, split
from .path import zone


@dataclass
class Post:
    """테이블에 놓인 네모나거나 둥근 물건 (위아래로 굵기가 같다고 본다)."""
    name: str
    x: float
    y: float
    half: float       # 한 변의 절반
    yaw: float        # 옆면이 베이스 x축에서 돌아간 각도
    top: float        # 꼭대기 높이
    half2: float = 0.0     # 다른 쪽 변의 절반. 0이면 정사각형
    round: bool = False    # 둥근 물건 (half가 반지름). yaw는 쓰지 않는다


def skin(box, step: float = 0.010) -> np.ndarray:
    """상자 하나의 겉면을 step보다 촘촘히 덮는 점들 (N, 3)."""
    lo, hi = np.asarray(box, float)
    ax = [np.linspace(a, b, int(np.ceil((b - a) / step)) + 1) for a, b in zip(lo, hi)]
    faces = [np.meshgrid(*[[lo[k], hi[k]] if k == f else ax[k] for k in range(3)], indexing="ij") for f in range(3)]
    return np.concatenate([np.stack(g, -1).reshape(-1, 3) for g in faces])


def distance(pts: np.ndarray, post: Post) -> np.ndarray:
    """점마다 물건까지의 거리 (안으로 들어가면 음수)."""
    d = pts[..., :2] - [post.x, post.y]
    if post.round:
        e = np.stack([np.linalg.norm(d, axis=-1) - post.half, pts[..., 2] - post.top], -1)
    else:
        c, s = np.cos(post.yaw), np.sin(post.yaw)
        e = np.stack([np.abs(d @ [c, s]) - post.half, np.abs(d @ [-s, c]) - (post.half2 or post.half), pts[..., 2] - post.top], -1)
    return np.linalg.norm(np.maximum(e, 0), axis=-1) + np.minimum(e.max(-1), 0)


def _ball(pts) -> tuple:
    """점들을 모두 감싸는 공 (가운데, 반지름)."""
    mid = (pts.min(0) + pts.max(0)) / 2
    return mid, float(np.linalg.norm(pts - mid, axis=1).max())


def _at_least(mid, r: float, post: Post) -> np.ndarray:
    """가운데 mid (…, 3), 반지름 r인 공 안의 점들이 물건에서 적어도 이만큼은 떨어져 있다. 실제 거리는 이보다 작을 수 없다 (먼 것을 건너뛸 때만 쓴다)."""
    wide = post.half if post.round else float(np.hypot(post.half, post.half2 or post.half))
    return np.maximum(np.hypot(mid[..., 0] - post.x, mid[..., 1] - post.y) - wide, mid[..., 2] - post.top) - r - 1e-9


def room(now, points, links, body: dict, post: Post | None = None, step: float = 0.0175) -> dict:
    """길을 가는 동안 부품마다 (가장 낮은 높이, 물건과 가장 가까운 거리). 물건이 없으면 거리는 inf."""
    fr = [frame(q, links) for q in split(now, points, step)]
    p, r, out = np.array([f[0] for f in fr]), np.array([f[1] for f in fr]), {}
    for name, boxes in body.items():
        ends = np.array([[x, y, z] for b in boxes for x, y, z in itertools.product(*zip(*b))], float)       # 상자의 가장 낮은 점은 늘 모서리다
        low, near = float((p[:, None, 2] + r[:, 2] @ ends.T).min()), float("inf")
        if post:
            pts = np.concatenate([skin(b) for b in boxes])
            mid, big = _ball(pts)
            least = _at_least(p + r @ mid, big, post)
            for i in np.argsort(least):                           # 가까울 수 있는 자세부터. 남은 것이 지금 값보다 가까울 수 없으면 끝
                if least[i] >= near:
                    break
                near = min(near, float(distance(pts @ r[i].T + p[i], post).min()))
        out[name] = low, near
    return out


def shell(post: Post, table: float, step: float = 0.010) -> np.ndarray:
    """물건의 겉면을 덮는 점들 (N, 3), 로봇 기준. table: 물건 밑면의 높이."""
    z = np.linspace(table, post.top, int(np.ceil((post.top - table) / step)) + 1)
    if post.round:
        a = np.linspace(0, 2 * np.pi, int(np.ceil(2 * np.pi * post.half / step)) + 1)[:-1]
        side = np.array([[post.half * np.cos(t), post.half * np.sin(t), h] for t in a for h in z])
        r = np.linspace(0, post.half, int(np.ceil(post.half / step)) + 1)[:-1]
        ends = np.array([[k * np.cos(t), k * np.sin(t), h] for k in r for t in a for h in (table, post.top)])
        return np.concatenate([side, ends]) + [post.x, post.y, 0]
    b = post.half2 or post.half
    p = skin([[-post.half, -b, table], [post.half, b, post.top]], step)
    c, s = np.cos(post.yaw), np.sin(post.yaw)
    return p @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) + [post.x, post.y, 0]


def in_hand(pts: np.ndarray, q, links) -> np.ndarray:
    """로봇 기준의 점들을 손끝 좌표계로. 자세 q에서 쥔 물건은 그 뒤로 손과 함께 움직인다."""
    p, r = frame(q, links)
    return (np.asarray(pts, float) - p) @ r


def arm_near(q, links, thick: float, others, space: float) -> str:
    """팔뚝(어깨~손목의 뼈대, 굵기의 절반 thick)이 다른 물건에 space보다 가까우면 이유. body의 상자는 손목까지라 그 뒤는 여기서 본다."""
    b = bones(q, links)[:WRIST + 1]
    pts = np.concatenate([np.linspace(p, n, int(np.ceil(np.linalg.norm(n - p) / 0.015)) + 1) for p, n in zip(b, b[1:])])
    for o in others:
        near = float(distance(pts, o).min()) - thick
        if not near >= space:
            return f"가는 길에 {josa(o.name, '이가')} 있어요 (팔뚝, 틈 {near * 1000:.0f}mm)"
    return ""


def check(now, points, links, body: dict, floor: float, post: Post | None = None, gap: float = 0.0, others=(), space: float = 0.0, held=None, walls=(), least: dict | None = None, thick: float = 0.0) -> str:
    """안전하면 "", 아니면 이유. floor보다 낮아지거나 물건(post)과 gap보다 가까워지면 안 된다.
    others: 테이블의 다른 물건들. 그리퍼도, 쥔 물건(held, in_hand의 점들)도 space보다 가까이 지나가지 않는다.
    least: 부품마다 others와 적어도 이만큼은 띄운다 {부품 이름: m}. space가 더 넓으면 space로 본다. "팔뚝"이 있으면 팔뚝(굵기의 절반 thick)도 본다.
    walls: 금지 구역의 상자들 (벽, 기기, 환자 자리. {min, max}). others와 같게 본다. 손끝 선만 보면 12cm 튀어나온 카메라가 벽을 친다 (2026-12-25 시뮬)."""
    for name, (low, near) in room(now, points, links, body, post).items():
        if not low >= floor:
            return f"테이블에 너무 가까워요 ({name}, 높이 {low * 1000:.0f}mm)"
        if not near >= gap:
            return f"{post.name}에 너무 가까워요 ({name}, 틈 {near * 1000:.0f}mm)"
    if not others and not len(walls):
        return ""
    parts = [(name, np.concatenate([skin(b, 0.015) for b in boxes])) for name, boxes in body.items()] + ([("든 물건", held)] if held is not None else [])
    balls = [_ball(pts) for _, pts in parts]
    for q in split(now, points, 0.035):
        if "팔뚝" in (least or {}) and (why := arm_near(q, links, thick, others, max(space, least["팔뚝"]))):
            return why
        p, r = frame(q, links)
        for (name, pts), (mid, big) in zip(parts, balls):
            c, at, need = p + r @ mid, None, max(space, (least or {}).get(name, space))
            for o in others:
                if _at_least(c, big, o) >= need:                 # 닿을 수 없이 먼 것은 점마다 재지 않는다
                    continue
                at = pts @ r.T + p if at is None else at
                near = float(distance(at, o).min())
                if not near >= need:
                    return f"가는 길에 {josa(o.name, '이가')} 있어요 ({name}, 틈 {near * 1000:.0f}mm)"
            for x in walls:
                gap = np.maximum(np.asarray(x["min"], float) - c, c - np.asarray(x["max"], float))
                if np.linalg.norm(np.maximum(gap, 0)) - big - 1e-9 >= space:
                    continue
                at = pts @ r.T + p if at is None else at
                e = np.maximum(np.asarray(x["min"], float) - at, at - np.asarray(x["max"], float))
                near = float((np.linalg.norm(np.maximum(e, 0), axis=1) + np.minimum(e.max(1), 0)).min())      # 안에 있으면 음수
                if not near >= space:
                    return f"{josa(name, '이가')} 금지 구역에 너무 가까워요{zone(x)}"
    return ""
