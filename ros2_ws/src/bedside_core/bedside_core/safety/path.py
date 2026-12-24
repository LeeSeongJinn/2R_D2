"""경로 검사와 이동 중 감시 판정. ROS 없음, 길이 m.

legacy/leash_arm/gates.py의 게이트 2(작업 영역·금지 구역)와 게이트 3(사람 거리·물체 이동)에서 옮김.
검사 대상은 손끝(TCP)이 지나는 직선 구간이다. 팔의 다른 부분은 보지 않는다.
필요한 값이 없거나 좌표가 이상하면 거부한다.
"""
from __future__ import annotations

import math

import numpy as np

PHASES = ("접근", "잡기", "이동", "놓기")


def waypoints(obj, place, motion: dict) -> dict:
    """단계별로 지나갈 점. obj는 잡을 점, place는 놓을 점."""
    z, up = motion["travel_z"], motion["approach_dz"]
    ox, oy, oz = obj
    px, py, pz = place
    return {"접근": [(ox, oy, z), (ox, oy, oz + up)],
            "잡기": [(ox, oy, oz)],
            "이동": [(ox, oy, z), (px, py, z)],
            "놓기": [(px, py, pz), (px, py, z)]}


def _finite(p) -> bool:
    return len(p) == 3 and all(math.isfinite(v) for v in p)


def _inside(p, lo, hi) -> bool:
    return all(a <= v <= b for v, a, b in zip(p, lo, hi))


def seg_hits_box(a, b, lo, hi) -> bool:
    """선분 a→b가 상자와 겹치는지 (slab 방법)."""
    t0, t1 = 0.0, 1.0
    for i in range(3):
        d = b[i] - a[i]
        if abs(d) < 1e-12:
            if a[i] < lo[i] or a[i] > hi[i]:
                return False
            continue
        ta, tb = sorted(((lo[i] - a[i]) / d, (hi[i] - a[i]) / d))
        t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1:
            return False
    return True


def zone(box: dict) -> str:
    """금지 구역의 이름 (설정에 name을 적었으면)."""
    return f" ({box['name']})" if box.get("name") else ""


def seg_point_dist(p, a, b) -> float:
    d = [y - x for x, y in zip(a, b)]
    dd = sum(v * v for v in d)
    t = 0.0 if dd < 1e-18 else max(0.0, min(1.0, sum((q - x) * v for q, x, v in zip(p, a, d)) / dd))
    return math.dist(p, [x + t * v for x, v in zip(a, d)])


def check_path(points: list, cfg: dict) -> tuple:
    """points를 차례로 잇는 길이 작업 영역 안이고 금지 구역을 지나지 않는지."""
    ws = cfg.get("workspace") or {}
    boxes = cfg.get("forbidden_boxes")
    min_z = (cfg.get("safety") or {}).get("min_z")
    if ws.get("min") is None or ws.get("max") is None or boxes is None or min_z is None:
        return False, "설정값이 없어요"
    for p in points:
        if not _finite(p):
            return False, "좌표가 이상해요"
        if not _inside(p, ws["min"], ws["max"]) or p[2] < min_z:
            return False, "작업 영역 밖이에요"
        for b in boxes:
            if _inside(p, b["min"], b["max"]):
                return False, f"금지 구역이에요{zone(b)}"
    for a, b in zip(points, points[1:]):
        for x in boxes:
            if seg_hits_box(a, b, x["min"], x["max"]):
                return False, f"가는 길이 금지 구역을 지나요{zone(x)}"
    return True, ""


def check_people(points: list, people: list, cfg: dict, age_s: float = 0.0, thick: float = 0.0) -> tuple:
    """people: [(kind, (x, y, z))], kind는 hand | head | body.

    사람을 본 지 age_s 지났고, 다음 감시까지 monitor_period_s, 정지까지 stop_latency_s가 더 걸린다.
    그동안 움직일 거리만큼 여유를 더 둔다.
    points가 None이면 팔 위치를 모르는 것이라 사람이 보이면 거부한다. thick: 이 선이 팔의 뼈대이면 팔의 굵기(반지름).
    """
    if not people:
        return True, ""
    if points is None:
        return False, "팔 위치를 몰라 사람과의 거리를 잴 수 없어요"
    s = cfg.get("safety") or {}
    vel = (cfg.get("motion") or {}).get("vel")
    delays = [s.get("monitor_period_s"), s.get("stop_latency_s")]
    if vel is None or s.get("person_clearance") is None or None in delays:
        return False, "설정값이 없어요"
    margin = vel * (max(age_s, 0.0) + sum(delays))
    radius = [s.get(f"{kind}_radius") for kind, _ in people]
    line, at = np.asarray(points, float).reshape(-1, 3), np.array([tuple(p) for _, p in people], float)
    if None in radius or not (np.isfinite(at).all() and np.isfinite(line).all()):
        return False, "사람과의 거리를 확인할 수 없어요"
    a, d = (line[:-1], np.diff(line, axis=0)) if len(line) > 1 else (line, np.zeros((1, 3)))
    t = np.clip(((at[:, None] - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-18), 0, 1)
    near = np.linalg.norm(at[:, None] - a - t[..., None] * d, axis=-1).min(1)
    if (near - np.array(radius, float) - margin - thick < s["person_clearance"]).any():
        return False, "가까이에 사람이 있어요"
    return True, ""


def check_object(object_id: str, planned, objects: dict, cfg: dict) -> tuple:
    """잡기 전: 잡을 물체가 그 자리에 있는지. objects: id -> (label, (x, y, z))."""
    limit = (cfg.get("safety") or {}).get("object_shift")
    if limit is None:
        return False, "설정값이 없어요"
    if object_id not in objects:
        return False, "물체가 보이지 않아요"
    p = objects[object_id][1]
    if not _finite(p) or math.dist(p[:2], planned[:2]) > limit:
        return False, "물체가 움직였어요"
    return True, ""
