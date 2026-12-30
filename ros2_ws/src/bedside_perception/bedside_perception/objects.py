"""검출 결과(이름, 점수, 마스크)와 깊이 → 물건의 3D 위치, 크기, 방향. DetectedObject에 그대로 넣을 값이다.

ROS와 장비를 import하지 않는다. 길이 m, 각도 rad, 좌표는 로봇 베이스 기준, T는 base_T_camera(4x4).
카메라가 멈춘 상태에서 찍은 깊이만 넣는다. 가려지거나 잘려서 애매하면 재지 않고 이유를 낸다 (locate.py와 같은 원칙).

위치는 물건을 감싸는 상자의 한가운데다. 크기는 (긴 쪽, 짧은 쪽, 높이), yaw는 긴 쪽이 베이스 x축에서 돌아간 각도 [0, pi).
곽티슈처럼 네모난 것은 90도 돌려도 같아 보이므로 yaw가 90도 달라질 수 있다. 컵과 세운 물통은 둥글게 보아 yaw를 0으로 둔다.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from bedside_perception import cup_pose
from bedside_perception.locate import (
    NotGraspable,
    cloud,
    fit_circle,
    on_table,
    table_height,
)


@dataclass
class Found:
    label: str
    x: float
    y: float
    z: float
    length: float
    width: float
    height: float
    yaw: float
    conf: float
    posture: str = "standing"      # standing | lying (물통과 컵만 구분한다)

    @property
    def top_z(self) -> float:
        return self.z + self.height / 2


def outline(f: Found, K, T, n: int = 32) -> tuple:
    """잰 물건을 화면에 다시 그릴 점 (윗면, 아랫면) 픽셀. 마스크와 겹치는지 눈으로 확인하는 데 쓴다."""
    if f.label in ("cup", "bottle") and f.posture == "standing":
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        xy = np.c_[np.cos(t), np.sin(t)] * f.length / 2
    else:
        c, s = np.cos(f.yaw), np.sin(f.yaw)
        xy = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [f.length / 2, f.width / 2] @ np.array([[c, s], [-s, c]])
    out = []
    for z in (f.top_z, f.z - f.height / 2):
        p = (np.c_[xy + [f.x, f.y], np.full(len(xy), z)] - T[:3, 3]) @ T[:3, :3]
        out.append(np.c_[p[:, 0] / p[:, 2] * K[0, 0] + K[0, 2], p[:, 1] / p[:, 2] * K[1, 1] + K[1, 2]])
    return tuple(out)


def table_plane(pts: np.ndarray, cfg: dict) -> np.ndarray:
    """테이블 면 z = a·x + b·y + c 의 (a, b, c). 보정 오차로 평평한 테이블이 조금 기울어 보여서 높이 하나로 두지 않는다."""
    z0 = table_height(pts, cfg)
    plane = np.array([0.0, 0.0, z0])
    for tol in (0.020, 0.010, 0.006):
        near = pts[np.abs(pts[:, 2] - table_at(plane, pts[:, 0], pts[:, 1])) <= tol]
        if len(near) < 500:
            raise NotGraspable("테이블 면을 찾지 못했어요")
        plane, *_ = np.linalg.lstsq(np.c_[near[:, :2], np.ones(len(near))], near[:, 2], rcond=None)
    tilt = float(np.degrees(np.arctan(np.hypot(plane[0], plane[1]))))
    if tilt > cfg["max_tilt_deg"]:
        raise NotGraspable(f"테이블이 {tilt:.1f}도 기울어 보여요. 카메라 보정이나 로봇 자세를 확인하세요")
    return plane


def table_at(plane: np.ndarray, x, y):
    return plane[0] * x + plane[1] * y + plane[2]


def on_level(ray: np.ndarray, T, plane, height: float) -> np.ndarray:
    """카메라에서 나간 방향들이 테이블 위 height 높이의 면과 만나는 자리 (N, 2). 면의 높이를 알면 거리값 잡음이 옆으로 번지지 않는다."""
    o = T[:3, 3]
    down = ray[:, 2] - plane[0] * ray[:, 0] - plane[1] * ray[:, 1]
    t = (table_at(plane, o[0], o[1]) + height - o[2]) / down
    if not (t > 0).all():
        raise NotGraspable("카메라가 물건보다 낮아요")
    return (o + ray * t[:, None])[:, :2]


def footprint(xy: np.ndarray, trim: float = 1.0) -> tuple:
    """위에서 본 점들 → (중심, 긴 쪽, 짧은 쪽, yaw). 가장자리로 튄 점은 빼고 잰다."""
    q = np.asarray(xy, float)
    c0 = np.median(q, axis=0)
    # 4mm 칸에 점이 거의 없는 곳은 깊이 경계에서 튄 점이다
    cell = np.floor((q - c0) / 0.004).astype(int)
    _, inv, n = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
    n = n[inv.ravel()]
    q = q[n >= 0.25 * np.median(n)]
    (_, _), (a, b), deg = cv2.minAreaRect(((q - c0) * 1000).astype(np.float32))
    yaw = np.radians(deg)
    if a < b:
        yaw += np.pi / 2
    axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    lo, hi = np.percentile((q - c0) @ axes.T, [trim, 100 - trim], axis=0)
    size, mid = hi - lo, c0 + ((lo + hi) / 2) @ axes
    if size[0] < size[1]:
        size, yaw = size[::-1], yaw + np.pi / 2
    return mid, float(size[0]), float(size[1]), float(yaw % np.pi)


def far_circle(mask: np.ndarray, K, T, plane, height: float) -> tuple:
    """마스크 윤곽을 테이블 위 height 높이의 면에 비춰 윗면 원을 맞춘다 → (중심 xy, 반지름, 어긋남, 보인 각도).

    비스듬히 보면 윗면 테두리에는 거리값이 거의 없다. 카메라에서 먼 쪽 윤곽은 윗면 테두리 자체이므로 그 반쪽만 쓴다."""
    cs = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    uv = max(cs, key=len)[:, 0].astype(float)
    ray = np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))] @ T[:3, :3].T
    p = on_level(ray, T, plane, height)
    away = p.mean(0) - T[:2, 3]
    away /= np.linalg.norm(away)
    side = np.array([-away[1], away[0]])
    s, t = p @ away, p @ side
    r = (t.max() - t.min()) / 2
    c = away * (s.max() - r) + side * (t.max() + t.min()) / 2
    for _ in range(8):
        use = p[((p - c) @ away > 0.05 * r) & (np.abs(np.linalg.norm(p - c, axis=1) - r) < 0.4 * r)]
        if len(use) < 20:
            raise NotGraspable("윗면 테두리가 잘 안 보여요")
        x, y, r, err = fit_circle(use)
        c = np.array([x, y])
    d = use - c
    near = np.abs(np.linalg.norm(d, axis=1) - r) < 0.003
    ang = np.arctan2(d[near] @ side, d[near] @ away)
    seen = len(np.unique(np.floor(np.degrees(ang) / 10))) * 10
    return c, r, err, seen


def flat_top(z: np.ndarray) -> float:
    """점이 가장 많은 높이. 곽 위로 솟은 휴지에 속지 않는다. 위에서 보이는 면만 보려고 아래 절반은 뺀다."""
    up = z[z > 0.6 * np.percentile(z, 90)]
    n, e = np.histogram(up, bins=np.arange(up.min(), up.max() + 0.004, 0.002))
    c = e[int(np.argmax(n))] + 0.001
    return float(np.median(up[np.abs(up - c) <= 0.004]))


KO = {"cup": "컵", "bottle": "물통", "tissue_box": "곽티슈", "charger": "충전기", "airpods": "에어팟"}


def _check(label: str, what: str, value: float, limits) -> None:
    lo, hi = limits
    if not lo <= value <= hi:
        raise NotGraspable(f"{KO[label]} {what} {value * 1000:.0f}mm로 재졌어요 (정상 {lo * 1000:.0f}~{hi * 1000:.0f}mm). "
                           "가려졌거나 다른 물건일 수 있어요")


def measure(label: str, conf: float, mask: np.ndarray, depth: np.ndarray, K, T, plane, cfg: dict) -> Found:
    """물건 하나. cfg는 perception.yaml의 objects."""
    if label not in cfg["sizes"]:
        raise NotGraspable(f"모르는 물건: {label}")
    mask = np.asarray(mask) > 0
    ys, xs = np.nonzero(mask)
    if len(xs) < cfg["min_px"]:
        raise NotGraspable("너무 작게 보여요")
    e = cfg["edge_px"]
    if min(xs.min(), ys.min(), mask.shape[1] - 1 - xs.max(), mask.shape[0] - 1 - ys.max()) < e:
        raise NotGraspable("화면 끝에 걸려 있어요")
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0       # 윤곽 끝은 뒤의 깊이가 섞인다
    pts = cloud(np.where(inner, depth, 0), K, T)
    if len(pts) < cfg["min_valid"] * inner.sum():
        raise NotGraspable(f"거리값이 {len(pts) / max(1, inner.sum()):.0%}뿐이에요")
    h = pts[:, 2] - table_at(plane, pts[:, 0], pts[:, 1])
    pts, h = pts[h > cfg["above_table_m"]], h[h > cfg["above_table_m"]]
    if len(pts) < cfg["min_px"] / 2:
        raise NotGraspable("테이블 위로 솟은 점이 부족해요")
    if label == "cup" and "lying" in cfg["sizes"]["cup"]:
        return _any_cup(label, conf, pts, h, plane, cfg, (mask, K, T), depth)
    return _SHAPES[label](label, conf, pts, h, plane, cfg, (mask, K, T))


def _done(label, conf, xy, size, yaw, top, plane, limits, posture="standing") -> Found:
    _check(label, "긴 쪽이", size[0], limits["length"])
    _check(label, "짧은 쪽이", size[1], limits["width"])
    _check(label, "높이가", top, limits["height"])
    return Found(label, float(xy[0]), float(xy[1]), float(table_at(plane, *xy)) + top / 2, float(size[0]), float(size[1]), float(top), yaw, conf, posture)


def _round_top(label: str, h, plane, cfg, limits, view) -> tuple:
    """둥근 윗면 → (중심, 지름, 높이). 높이가 틀리면 중심도 밀리므로, 재 둔 실제 높이가 있으면 그것을 쓴다."""
    # 다른 물건 위에 있거나 다른 물건이면 여기서 걸린다. 컵은 위에서 보면 점 대부분이 안쪽이라 테두리만 남는 98%로 본다:
    # 안쪽이 번들거리는 컵은 90%가 58mm까지 내려갔고 98%는 82~88mm였다 (실물 2026-12-29, 실제 94mm)
    _check(label, "높이가", float(np.percentile(h, 98 if label == "cup" else 90)), limits["height"])
    top = limits.get("true_height") or float(np.percentile(h, 98))
    c, r, err, seen = far_circle(*view, plane, top)
    if err > cfg["max_rim_error_m"] or seen < cfg["min_rim_deg"]:
        raise NotGraspable(f"{KO[label]} 윗면이 둥글게 보이지 않아요 (어긋남 {err * 1000:.1f}mm, 보인 각도 {seen}도). 가려졌거나 넘어진 것 같아요")
    return c, 2 * r, top


def _cup(label, conf, pts, h, plane, cfg, view) -> Found:
    c, d, top = _round_top(label, h, plane, cfg, cfg["sizes"][label], view)
    return _done(label, conf, c, (d, d), 0.0, top, plane, cfg["sizes"][label])


def _any_cup(label, conf, pts, h, plane, cfg, view, depth) -> Found:
    """섰는지 누웠는지 가려서 잰다. 누운 컵의 자리는 길이의 가운데, yaw는 누운 방향, 높이는 가장 높은 입구 테두리다."""
    s = cfg["sizes"][label]
    pose, *at = cup_pose.decide(view[0], depth, *view[1:], plane, s["shape"], np.median(pts[:, :2], axis=0), s["posture"], float(np.percentile(h, 98)))
    if pose != "lying":                  # 가까이에서는 컵이 화면 끝에 걸려 윤곽으로 모를 수 있다. 윗면이 둥글어야만 선 것으로 본다
        return _cup(label, conf, pts, h, plane, cfg, view)
    _check(label, "누운 높이가", float(np.percentile(h, 90)), s["lying"]["height"])      # 다른 물건 위에 있거나, 자세를 잘못 안 것
    x, y, yaw = at
    return Found(label, x, y, float(table_at(plane, x, y)) + s["shape"]["mouth"] / 2, s["shape"]["tall"], s["shape"]["mouth"], s["shape"]["mouth"], yaw % np.pi, conf, "lying")


def _bottle(label, conf, pts, h, plane, cfg, view) -> Found:
    s, top = cfg["sizes"][label], float(np.percentile(h, 98))
    if top < s["standing_above_m"]:
        # 자갈이 비쳐 윗면이 울퉁불퉁하다. 테이블 깊이와 섞여 퍼지는 아래쪽만 뺀다
        xy, a, b, yaw = footprint(pts[h > 0.5 * top][:, :2])
        return _done(label, conf, xy, (a, b), yaw, top, plane, s["lying"], "lying")
    # 세우면 몸통 뒤쪽이 안 보인다. 가운데와 크기는 뚜껑으로 잰다
    c, d, top = _round_top(label, h, plane, cfg, s["standing"], view)
    return _done(label, conf, c, (d, d), 0.0, top, plane, s["standing"])


def _box(label, conf, pts, h, plane, cfg, view) -> Found:
    top = flat_top(h)
    # 번들거려서 거리값이 튄 곳과 솟은 휴지는 윗면 높이에서 벗어나므로 빠진다
    near = np.abs(h - top) <= cfg["top_slice_m"]
    xy, a, b, yaw = footprint(on_level(pts[near] - view[2][:3, 3], view[2], plane, top))
    return _done(label, conf, xy, (a, b), yaw, top, plane, cfg["sizes"][label])


def _flat(label, conf, pts, h, plane, cfg, view) -> Found:
    xy, a, b, yaw = footprint(pts[:, :2])
    return _done(label, conf, xy, (a, b), yaw, float(np.percentile(h, 95)), plane, cfg["sizes"][label])


_SHAPES = {"cup": _cup, "bottle": _bottle, "tissue_box": _box, "charger": _flat, "airpods": _flat}


def locate(dets, depth: np.ndarray, K, T, cfg: dict) -> tuple:
    """dets: [(이름, 점수, 마스크)] → ([Found], [(이름, 점수, 못 잰 이유)]). 테이블을 못 찾으면 NotGraspable.

    같은 자리의 검출이 겹치면 점수가 높은 것만 남긴다. 점수가 min_conf보다 낮은 검출은 버린다."""
    dets = sorted((d for d in dets if d[1] >= cfg["min_conf"]), key=lambda d: -d[1])
    busy = np.zeros(depth.shape, np.uint8)
    for _, _, m in dets:
        busy |= np.asarray(m, np.uint8)
    rest = np.where(cv2.dilate(busy, np.ones((9, 9), np.uint8)) > 0, 0, depth)
    plane = table_plane(on_table(cloud(rest, K, T, step=2), cfg), cfg)
    found, skipped, kept = [], [], []
    for label, conf, raw in dets:
        m = np.asarray(raw) > 0
        if any((m & k).sum() > cfg["same_overlap"] * min(m.sum(), k.sum()) for k in kept):
            skipped.append((label, conf, "더 확실한 검출과 같은 자리예요"))
            continue
        kept.append(m)
        # 가린 물건의 깊이가 경계에서 섞여 들어온다
        others = np.any([np.asarray(o[2]) > 0 for o in dets if o[2] is not raw] or [np.zeros_like(m)], axis=0) & ~m
        clean = np.where(cv2.dilate(others.astype(np.uint8), np.ones((cfg["blur_px"], cfg["blur_px"]), np.uint8)) > 0, 0, depth)
        try:
            f = measure(label, conf, m, clean, K, T, plane, cfg)
            x1, y1, x2, y2 = cfg["area"]
            if not (x1 < f.x < x2 and y1 < f.y < y2):
                raise NotGraspable("테이블 구역 밖에 있어요")
            found.append(f)
        except NotGraspable as why:
            skipped.append((label, conf, str(why)))
    return found, skipped
