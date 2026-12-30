"""깊이 그림에서 곽티슈의 솟은 티슈를 재서 집을 자리를 정한다. 로봇에 명령하지 않는다. 길이 m, 각도 rad.

legacy/leash_arm/hw/wrist.py find_tissue에서 옮김 (2026-12-23 실물 50회 녹화에 쓴 방법). 기준값은 config/act.yaml의 tissue.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class NoTissue(RuntimeError):
    """집을 자리를 정하지 못한 이유."""


@dataclass
class Grasp:
    x: float
    y: float
    z: float          # 닫을 손끝 높이
    angle: float      # 손가락이 벌어지는 방향 (0~pi)
    peak: float       # 티슈 끝 높이
    top: float        # 갑 윗면 높이


def points(depth, k, at, rot) -> np.ndarray:
    """깊이(m)와 (fx, fy, cx, cy), 카메라 위치·방향 → 로봇 좌표 (H, W, 3). 못 잰 곳은 z가 -1."""
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
    p = np.stack([(u - k[2]) / k[0] * depth, (v - k[3]) / k[1] * depth, depth], -1) @ rot.T + at
    p[..., 2] = np.where(depth > 0, p[..., 2], -1.0)
    return p


def nearer(p: np.ndarray, g: Grasp, mid, t: dict, step: float = 0.005, r: float = 0.012):
    """휴지 끝(g) 대신 집을 만한 자리들: 끝에서 갑 가운데(mid) 쪽으로 step씩. 그 자리의 휴지도 min_rise만큼 솟아 있어야 한다."""
    a, b = np.array([g.x, g.y]), np.asarray(mid, float)
    far = float(np.hypot(*(b - a)))
    up = p[p[..., 2] > g.top + 0.008]
    for s in np.arange(step, far, step):
        x, y = a + (b - a) * s / far
        z = up[np.hypot(up[:, 0] - x, up[:, 1] - y) < r][:, 2]
        if len(z) < 40:
            continue
        peak = float(np.percentile(z, 90))
        if peak - g.top >= t["min_rise"]:
            yield Grasp(float(x), float(y), g.top + float(np.clip(peak - g.top - t["bite"], *t["tip_clear"])), g.angle, peak, g.top)


def find(p: np.ndarray, t: dict) -> Grasp:
    """p: points()의 결과."""
    from scipy import ndimage
    lo, hi = t["area"]
    z = np.where((p[..., 0] > lo[0]) & (p[..., 0] < hi[0]) & (p[..., 1] > lo[1]) & (p[..., 1] < hi[1]), p[..., 2], -1.0)
    lab, n = ndimage.label(ndimage.binary_opening(z > t["box_height"][0], iterations=2))
    boxes = [m for m in (lab == i for i in range(1, n + 1)) if m.sum() >= 3000 and np.ptp(p[m][:, :2], axis=0).min() >= t["box_min_side"]]
    if len(boxes) != 1:
        raise NoTissue("갑 전체가 안 보여요" if not boxes else f"갑만 한 것이 {len(boxes)}개 보여요")
    m = boxes[0]
    y, x = np.where(m)
    if min(x.min(), y.min(), m.shape[1] - 1 - x.max(), m.shape[0] - 1 - y.max()) < 4:
        raise NoTissue("갑이 화면 끝에 걸려 있어요")
    h, e = np.histogram(z[m], bins=np.arange(z[m].min(), z[m].max() + 0.002, 0.002))
    flat = z[m][np.abs(z[m] - e[int(np.argmax(h))] - 0.001) <= 0.004]
    top = float(np.median(flat))
    if flat.size < 0.15 * m.sum() or not t["box_height"][0] <= top <= t["box_height"][1]:
        raise NoTissue("갑 윗면을 찾지 못했어요")
    lab, n = ndimage.label(ndimage.binary_opening(m & (z > top + 0.008), iterations=2))
    if not n:
        raise NoTissue("갑 위로 나온 티슈가 안 보여요")
    q = lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1))))
    peak = float(np.percentile(z[q], 98))
    if peak - top < t["min_rise"]:
        raise NoTissue(f"티슈가 갑 위로 {(peak - top) * 1000:.0f}mm만 나와 있어요. {t['min_rise'] * 1000:.0f}mm 넘게 세워 주세요")
    edge = p[q & (z > peak - 0.005)][:, :2]
    if len(edge) < 40:
        raise NoTissue("티슈의 솟은 부분이 너무 작게 보여요")
    mid = edge.mean(0)
    along = np.linalg.eigh(np.cov((edge - mid).T))[1][:, 1]
    across = np.array([-along[1], along[0]])
    side = np.sign((np.median(p[q][:, :2], 0) - mid) @ across) or 1.0
    xy = mid + across * side * t["inset"]
    return Grasp(float(xy[0]), float(xy[1]), top + float(np.clip(peak - top - t["bite"], *t["tip_clear"])),
                 float(np.arctan2(across[1], across[0]) % np.pi), peak, top)
