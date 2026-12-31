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


def _cut(m) -> bool:
    """그 덩어리가 화면 끝에 닿아 있는지."""
    y, x = np.where(m)
    return len(x) > 0 and bool(min(x.min(), y.min(), m.shape[1] - 1 - x.max(), m.shape[0] - 1 - y.max()) < 4)


def tip(depth, k, q, hand, tcp: float, cfg: dict, mid):
    """깊이 사진 한 장으로 잰 휴지 끝에서 집을 자리 [x, y, z] (m). 위치를 받는 모델에 넣는다: 학습 자료(tools/act/convert.py)와 로봇(act_run.py)이 같이 쓴다.
    갑 위(aim.z, aim.tilt)가 아니거나, 못 쟀거나, 갑 가운데(mid)에서 tip_far보다 멀면 None. 그때는 앞서 잰 것을 그대로 쓴다. hand: 손목 → 카메라 (mm)"""
    from bedside_core.safety import joint_path
    p, r = joint_path.frame(q, cfg["limits"]["links"])
    if not cfg["aim"]["z"][0] <= p[2] <= cfg["aim"]["z"][1] or np.arccos(np.clip(-r[2, 2], -1, 1)) >= cfg["aim"]["tilt"]:
        return None
    try:
        g = find(points(depth, k, p - r[:, 2] * tcp + r @ hand[:3, 3] / 1000, r @ hand[:3, :3]), cfg["tissue"], mid)
    except NoTissue:
        return None
    return [g.x, g.y, g.z] if np.hypot(g.x - mid[0], g.y - mid[1]) <= cfg["tissue"]["tip_far"] else None


EDGE = 30        # 화면 끝에서 이만큼 안쪽만 본다 [px] (임시값)
NEAR = 0.08      # 홈에서 잰 갑 가운데에서 이만큼 안에 있는 덩어리만 그 갑으로 본다 [m] (임시값)


def find(p: np.ndarray, t: dict, near=None) -> Grasp:
    """p: points()의 결과. near: 홈에서 잰 갑 가운데 (x, y). 있으면 그 자리에 가장 가까운 것을 갑으로 보고,
    갑이 2개로 보이는지와 화면 끝에 걸렸는지는 보지 않는다. 사용자가 두 검사를 없애라고 함 (실물 2026-12-30: 갑이 다 보이는데 6회 거절. 충전기와 선을 두 번째 갑으로 세기도 했다)."""
    from scipy import ndimage
    lo, hi = t["area"]
    z = np.where((p[..., 0] > lo[0]) & (p[..., 0] < hi[0]) & (p[..., 1] > lo[1]) & (p[..., 1] < hi[1]), p[..., 2], -1.0)
    lab, n = ndimage.label(ndimage.binary_opening(z > t["box_height"][0], iterations=2))
    boxes = [m for m in (lab == i for i in range(1, n + 1)) if m.sum() >= 3000 and np.ptp(p[m][:, :2], axis=0).min() >= t["box_min_side"]]
    if near is not None:
        far = lambda m: float(np.hypot(*(np.median(p[m][:, :2], 0) - np.asarray(near, float))))  # noqa: E731
        # 똑바로 선 휴지는 뒤를 가려 갑 윗면이 깊이 사진에서 둘로 갈라진다 (실물 2026-12-30 16:56, 16:57). 그 둘레의 조각을 모두 합쳐 한 갑으로 본다
        parts = [m for m in (lab == i for i in range(1, n + 1)) if m.sum() >= 300 and far(m) < NEAR]
        boxes = [np.any(parts, axis=0)] if sum(int(m.sum()) for m in parts) >= 3000 else []
    if len(boxes) != 1:
        raise NoTissue("갑 전체가 안 보여요" if not boxes else f"갑만 한 것이 {len(boxes)}개 보여요")
    m = boxes[0]
    if near is None and _cut(m):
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
    if near is not None and _cut(q & (z > peak - 0.005)):         # 휴지 끝이 화면 밖이면 화면 안쪽에서 가장 솟은 곳을 집는다
        q[:EDGE], q[-EDGE:], q[:, :EDGE], q[:, -EDGE:] = False, False, False, False
        peak = float(np.percentile(z[q], 98)) if q.any() else top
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
