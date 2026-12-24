"""손목 카메라 깊이에서 컵을 잰다: 테이블 높이, 컵 윗면 원(중심·높이·지름), 옆에 높은 물건이 있는지.

ROS와 장비를 import하지 않는다. 길이는 m, 좌표는 로봇 베이스 기준, T는 base_T_camera(4x4).
카메라가 멈춘 상태에서 찍은 깊이만 넣는다. 애매하면 재지 않고 NotGraspable(이유)을 낸다.
legacy/leash_arm/hw/wrist.py에서 옮김 (mm → m).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


class NotGraspable(RuntimeError):
    """잡지 않기로 한 이유 (사람에게 그대로 말한다)."""


@dataclass
class Cup:
    name: str
    x: float
    y: float
    top_z: float
    table_z: float
    diameter: float
    conf: float = 1.0

    @property
    def height(self) -> float:
        return self.top_z - self.table_z


def cloud(depth: np.ndarray, K: np.ndarray, T: np.ndarray, box=None, step: int = 1) -> np.ndarray:
    """깊이 그림(m) → 베이스 좌표 점들 (N, 3). box = [x1, y1, x2, y2]면 그 안만. 0은 값 없음."""
    h, w = depth.shape
    x1, y1, x2, y2 = (0, 0, w, h) if box is None else (int(round(float(v))) for v in box)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    v, u = np.mgrid[y1:y2:step, x1:x2:step]
    z = depth[y1:y2:step, x1:x2:step].astype(float)
    m = z > 0
    z, u, v = z[m], u[m], v[m]
    p = np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]
    return p @ T[:3, :3].T + T[:3, 3]


def on_table(pts: np.ndarray, cfg: dict) -> np.ndarray:
    """테이블 구역 안의 점만. 테이블 높이를 잴 때 먼저 거른다 (옆 책상이 많이 보이면 비율이 떨어진다)."""
    x1, y1, x2, y2 = cfg["area"]
    return pts[(pts[:, 0] > x1) & (pts[:, 0] < x2) & (pts[:, 1] > y1) & (pts[:, 1] < y2)]


def table_height(pts: np.ndarray, cfg: dict) -> float:
    """허용 범위 안에서 점이 가장 많은 높이(2mm 칸) 주변의 중앙값."""
    lo, hi = cfg["table_z_range"]
    z = pts[:, 2]
    z = z[(z >= lo) & (z <= hi)]
    if z.size < 500:
        raise NotGraspable(f"테이블 면을 찾지 못했어요 (높이 {lo * 1000:.0f}~{hi * 1000:.0f}mm에 점 {z.size}개)")
    n, e = np.histogram(z, bins=np.arange(lo, hi + 0.002, 0.002))
    c = e[int(np.argmax(n))] + 0.001
    near = z[np.abs(z - c) <= 0.006]
    if near.size < cfg["table_min_ratio"] * len(pts):   # 범위 밖의 진짜 테이블을 두고 엉뚱한 높이를 고르지 않게
        raise NotGraspable(f"테이블 높이가 분명하지 않아요 (z {c * 1000:.0f}mm에 점 {near.size / len(pts):.0%}뿐)")
    return float(np.median(near))


def fit_circle(xy: np.ndarray) -> tuple:
    """원 맞추기 (중심 x, y, 반지름, 벗어난 정도의 중앙값). 튀는 점은 두 번 걸러 낸다."""
    q = np.asarray(xy, float)
    for _ in range(3):
        c0 = q.mean(0)
        d = q - c0
        sol, *_ = np.linalg.lstsq(np.c_[2 * d, np.ones(len(d))], (d ** 2).sum(1), rcond=None)
        r = float(np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0.0)))
        c = c0 + sol[:2]
        e = np.abs(np.linalg.norm(q - c, axis=1) - r)
        keep = e <= max(3 * float(np.median(e)), 0.001)
        if keep.all() or keep.sum() < 20:
            break
        q = q[keep]
    return float(c[0]), float(c[1]), r, float(np.median(e))


def measure_cup(pts: np.ndarray, table_z: float, cfg: dict, name: str = "cup", conf: float = 1.0) -> Cup:
    """상자 안의 점들 → 컵 윗면 원의 중심, 높이, 지름. 컵 안쪽 바닥이 보여도 윗면 테두리만 쓴다."""
    up = pts[pts[:, 2] > table_z + 0.015]
    if len(up) < 100:
        raise NotGraspable("컵의 거리값이 부족해요. 카메라에서 20cm 넘게 떨어져 있는지 보세요")
    top = float(np.percentile(up[:, 2], 98))
    rim = up[up[:, 2] > top - cfg["rim_slice_m"]][:, :2]
    if len(rim) < 40:
        raise NotGraspable("컵 윗면이 잘 안 보여요")
    x, y, r, err = fit_circle(rim)
    cup = Cup(name, x, y, top, table_z, 2 * r, conf)
    ang = np.arctan2(rim[:, 1] - y, rim[:, 0] - x)
    seen = len(np.unique(((ang + np.pi) / (2 * np.pi) * 12).astype(int) % 12))
    if err > cfg["max_rim_error_m"] or seen < 8:
        raise NotGraspable(f"컵 윗면이 둥글게 보이지 않아요 (오차 {err * 1000:.1f}mm, 둘레 {seen}/12) — 가려졌거나 넘어진 것 같아요")
    for v, key, ko in ((cup.height, "cup_height_range", "높이"), (cup.diameter, "cup_diameter_range", "지름")):
        lo, hi = cfg[key]
        if not lo <= v <= hi:
            raise NotGraspable(f"컵 {ko}가 {v * 1000:.0f}mm로 재졌어요. {lo * 1000:.0f}~{hi * 1000:.0f}mm만 잡아요")
    return cup


def find_red_cup(color, depth, K, T, table_z, cfg) -> Optional[Cup]:
    """빨간 컵은 색으로 찾는다 (BGR 그림). 검출 모델이 위에서 본 빨간 컵을 놓친 적이 있다 (2026-12-23 실물)."""
    import cv2
    h, s, v = cv2.split(cv2.cvtColor(color, cv2.COLOR_BGR2HSV))
    lo, hi, smin, vmin = cfg["red_hsv"]
    m = (((h <= lo) | (h >= hi)) & (s >= smin) & (v >= vmin)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    big = [i for i in range(1, n) if st[i][4] >= cfg["red_min_px"]]
    if not big:
        return None
    if len(big) > 1:
        raise NotGraspable(f"빨간 물체가 {len(big)}개예요")
    x, y, bw, bh = (int(q) for q in st[big[0]][:4])
    if min(x, y, m.shape[1] - x - bw, m.shape[0] - y - bh) < 4:
        raise NotGraspable("화면 끝에 걸려 있어요")
    return measure_cup(cloud(np.where(lab == big[0], depth, 0), K, T), table_z, cfg, "red cup")


def crowded(scene: np.ndarray, cup: Cup, cfg: dict) -> bool:
    """컵 둘레(손가락이 내려갈 자리)에 손끝보다 높은 다른 물건이 있는지."""
    d = np.hypot(scene[:, 0] - cup.x, scene[:, 1] - cup.y)
    tip = max(cup.top_z - cfg["grasp_dz_m"], cup.table_z + cfg["table_clear_m"])
    ring = (d > cup.diameter / 2 + 0.012) & (d < cfg["cup_clear_m"]) & (scene[:, 2] > tip - 0.005)
    return int(ring.sum()) > 15
