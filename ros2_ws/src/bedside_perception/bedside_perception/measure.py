"""검출 마스크 하나의 깊이 → 물건의 윗면 중심, 크기, 방향. ROS와 모델을 import하지 않는다.

길이는 m, 각도 rad, 좌표는 로봇 베이스 기준, T는 base_T_camera(4x4).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .locate import cloud

EDGE_PX = 4              # 마스크가 화면 끝 이 안에 닿으면 잘린 것으로 본다
ABOVE_TABLE_M = 0.01     # 테이블보다 이만큼 넘게 위의 점만 물건으로 본다
TOP_PERCENTILE = 98
BIN_M = 0.002            # mode_top: 높이를 세는 칸


@dataclass(frozen=True)
class Measured:
    x: float
    y: float
    z: float             # 윗면 높이
    size_x: float        # 긴 축
    size_y: float
    height: float        # 테이블에서
    yaw: float           # 긴 축, [-pi/2, pi/2)


def touches_edge(mask: np.ndarray) -> bool:
    e = EDGE_PX
    return bool(mask[:e].any() or mask[-e:].any() or mask[:, :e].any() or mask[:, -e:].any())


def _top_z(z: np.ndarray, mode_top: bool) -> float:
    if not mode_top:
        return float(np.percentile(z, TOP_PERCENTILE))
    n, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + BIN_M, BIN_M))
    i = int(np.argmax(n))
    return float(np.median(z[(z >= edges[i]) & (z <= edges[i + 1])]))


def measure(mask: np.ndarray, depth: np.ndarray, K: np.ndarray, T: np.ndarray, table_z: float,
            min_points: int, *, erode_px: int, top_band_m: float, mode_top: bool = False) -> Optional[Measured]:
    """재지 못하면 None. mode_top: 윗면에 솟은 것이 있는 물건(곽티슈)은 가장 점이 많은 높이를 윗면으로."""
    if touches_edge(mask):
        return None
    inner = cv2.erode(mask.astype(np.uint8), np.ones((2 * erode_px + 1,) * 2, np.uint8))
    pts = cloud(np.where(inner > 0, depth, 0), K, T)
    pts = pts[pts[:, 2] > table_z + ABOVE_TABLE_M]
    if len(pts) < min_points:
        return None
    z = _top_z(pts[:, 2], mode_top)
    height = z - table_z
    if height >= top_band_m:        # 윗면만 쓴다. 옆면이 섞이면 중심이 카메라 쪽으로 쏠린다
        pts = pts[np.abs(pts[:, 2] - z) <= top_band_m]
    if len(pts) < min_points:
        return None
    xy = pts[:, :2]
    median = np.median(xy, axis=0)
    far = np.linalg.norm(xy - median, axis=1)
    xy = xy[far <= np.percentile(far, TOP_PERCENTILE)]
    rect = cv2.minAreaRect((xy - median).astype(np.float32))      # 중앙값 기준이라 float32로도 정확하다
    corners = cv2.boxPoints(rect)
    a, b = corners[1] - corners[0], corners[2] - corners[1]
    long, short = (a, b) if np.linalg.norm(a) >= np.linalg.norm(b) else (b, a)
    yaw = (np.arctan2(long[1], long[0]) + np.pi / 2) % np.pi - np.pi / 2
    center = corners.mean(axis=0) + median
    return Measured(float(center[0]), float(center[1]), z, float(np.linalg.norm(long)),
                    float(np.linalg.norm(short)), height, float(yaw))
