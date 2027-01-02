"""되돌리기(memory.py)에서만 쓰는 길 고르기: 옆 물건과의 틈이 넓은 길부터 보고, 위팔과 팔뚝이 닿는지도 본다 (2027-01-02 사용자).

같이 쓰는 side_pick, put_back은 고치지 않는다. opened() 안에서만 그 함수들을 바꿔 끼우고, 끝나면 되돌린다.
바꿔 낀 동안에도 side.roomy가 없는 설정(가져다주기, 물 따르기)은 원래 함수 그대로다. 숫자는 모두 config.yaml의 memory.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
from bedside_core.korean import josa
from bedside_core.safety import body, joint_path
from bedside_robot import put_back, side_give, side_pick

from .settings import C

M = C["memory"]


def widest(ways: list, spot, cfg: dict, keep: bool = False) -> list:
    """물건 앞에서 손이 옆 물건에 닿는 방향은 빼고, 옆 물건과의 틈이 넓은 방향부터 (keep이면 순서는 그대로).
    관절 길을 풀기 전에 손 모양만 보므로 빠르다. 고른 길은 side_pick이 처음부터 끝까지 다시 본다. 다 닿으면 이유를 말하게 가장 덜 닿는 것 하나는 남긴다."""
    s, others, got = cfg["side"], cfg.get("others", ()), []
    if not ways or not len(others):
        return ways
    pts, mid = np.concatenate([body.skin(b, M["hand_step"]) for bs in cfg["body"].values() for b in bs]), np.array([spot.x, spot.y, spot.z])
    for w in ways:
        r = side_pick.facing(math.atan2(spot.y, spot.x) + w[0], w[1])
        grasp = mid - r[:, 2] * s["back"]
        start = grasp + [0, 0, s["above"]] if s.get("above") else grasp - r[:, 2] * s["stand"]
        at = np.concatenate([pts @ r.T + p for p in (start, (start + grasp) / 2, grasp, grasp + [0, 0, s["lift"]])])
        got.append((min(float(body.distance(at, o).min()) for o in others), w))
    free = [g for g in got if g[0] >= s["space"]] or [max(got, key=lambda g: g[0])]
    return [w for _, w in (free if keep else sorted(free, key=lambda g: -min(int(g[0] / M["same"]), int(s["roomy"] / M["same"]))))]


def check_arm(now, points, links, others) -> str:
    """위팔, 팔꿈치, 팔뚝이 물건과 arm_space보다 가까워지면 이유, 아니면 "". body.check는 손끝 쪽만 본다: 컵으로 내려가다 위팔이 병을 쳤다 (실물 2026-12-31 16:45, 47.8N)."""
    parts = [(a["name"], a["joint"], p, *body._ball(p)) for a in M["arm"] for p in (body.skin(b, M["arm_step"]) for b in a["boxes"])]
    for q in body.split(now, points, M["arm_turn"]) if others else ():
        for name, k, pts, mid, big in parts:
            at, r = joint_path._joints(q[:k], links)                # k번 관절이 돌리는 마디의 끝과 방향
            for o in others:
                if body._at_least(at[-1] + r @ mid, big, o) < M["arm_space"]:
                    near = float(body.distance(pts @ r.T + at[-1], o).min())
                    if near < M["arm_space"]:
                        return f"가는 길에 {josa(o.name, '이가')} 있어요 ({name}, 틈 {near * 1000:.0f}mm)"
    return ""


class _Places:
    """내려놓는 길들. 집는 길을 바꿔 가며 같은 자리를 여러 번 물으므로 푼 것은 다시 쓴다. 기울기마다 most개까지."""

    def __init__(self, find):
        self.got, self.whys = [], []
        self.more = find(self.whys)

    def each(self, whys: list):
        for i in range(M["most"]):
            if i == len(self.got):
                p = next(self.more, None)
                if p is None:
                    break
                self.got.append(p)
            yield self.got[i]
        whys[:0] = self.whys


@contextmanager
def opened():
    """이 안에서만 side.roomy가 있는 설정의 길을 위의 방법으로 고른다."""
    ways, plan, guard, places, known = side_pick.ways, side_pick.plan, side_pick.guard, put_back._places, {}

    def my_ways(spot, s, near=None, free=False):
        out = ways(spot, s, near, free)
        return widest(out, spot, s["whole"], near is not None) if "whole" in s else out      # near: 가까이에서 다시 쟀다. 가던 방향에서 가까운 것부터

    def whole(cfg: dict) -> dict:
        """ways는 cfg["side"]만 받으므로 옆 물건과 손 모양도 그 안에 넣어 보낸다."""
        return {**cfg, "side": {**cfg["side"], "whole": cfg}} if cfg["side"].get("roomy") else cfg

    def my_plan(spot, thing, cfg, *a, **kw):
        return plan(spot, thing, whole(cfg), *a, **kw)

    def my_guard(now, points, cfg, post=None, held=None):
        why = guard(now, points, cfg, post, held)
        return why if why or not cfg["side"].get("roomy") else check_arm(now, points, cfg["limits"]["links"], [*cfg.get("others", ()), *([post] if post else [])])

    def my_places(goal, tilt, thing, cfg, whys):
        if not cfg["side"].get("roomy"):
            return places(goal, tilt, thing, cfg, whys)
        key = repr((goal, tilt, thing["name"], cfg["side"], cfg.get("others", ())))
        if key not in known:
            one = {**cfg, "side": {**cfg["side"], "tilt": [tilt]}}
            known[key] = _Places(lambda out: places(goal, tilt, thing, whole(one), out))
        return known[key].each(whys)

    swap = [(side_pick, "ways", my_ways), (side_pick, "plan", my_plan), (side_pick, "guard", my_guard), (put_back, "guard", my_guard), (side_give, "guard", my_guard), (put_back, "_places", my_places)]
    old = [(m, k, getattr(m, k)) for m, k, _ in swap]
    try:
        for m, k, new in swap:
            setattr(m, k, new)
        yield
    finally:
        for m, k, f in old:
            setattr(m, k, f)
