"""색 사진의 윤곽으로 세운 네모난 병의 자리를 잰다. 투명해서 깊이가 군데군데 비는 병에 쓴다 (side.yaml things.<병>.shape).

잰 자리 근처에서 병과 배경의 색을 나누고(GrabCut), 자로 잰 병 모양을 그 자세의 카메라로 그려 가장 잘 겹치는 자리를 찾는다. 높이는 자로 잰 것을, 방향은 가까이에서 turned()로 다시 잰 것을 쓴다.
녹화 23회(파란 병)에서 집은 자리와 비교: 가까이에서 출발값이 12mm 틀려도 3번 반복하면 좌우 5mm 안, 카메라에서 먼 쪽으로 늘 6mm쯤 치우친다(away로 뺀다).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

RING = np.linspace(0, 2 * math.pi, 24, endpoint=False)


def _pixels(pts, k, t) -> np.ndarray:
    v = (pts - t[:3, 3]) @ t[:3, :3]
    z = np.maximum(v[:, 2], 0.03)
    return np.c_[v[:, 0] / z * k[0] + k[2], v[:, 1] / z * k[1] + k[3]]


def outline(x: float, y: float, yaw: float, table: float, top: float, half: float, c: dict, k, t) -> list:
    """그 자리에 선 병의 몸통과 목이 사진에 보일 테두리 (볼록한 두 덩어리)."""
    r, h, neck, mid = 0.008, half - 0.008, c["neck"], top - c["shoulder"]
    u = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
    b = np.array([[i * h + r * math.cos(a), j * h + r * math.sin(a)] for i in (-1, 1) for j in (-1, 1) for a in RING[::3]]) @ u + [x, y]
    n = np.c_[x + neck * np.cos(RING), y + neck * np.sin(RING)]
    return [cv2.convexHull(np.float32(_pixels(np.r_[np.c_[q, np.full(len(q), lo)], np.c_[q, np.full(len(q), hi)]], k, t))) for q, lo, hi in ((b, table, mid), (n, mid, top))]


def _draw(polys, shape) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for p in polys:
        cv2.fillConvexPoly(m, np.int32(np.round(p * 16)), 1, shift=4)
    return m


def cut(img, m) -> np.ndarray | None:
    """모양 m 근처에서 색으로 나눈 병의 픽셀. 화면에 거의 없으면 None."""
    ys, xs = np.nonzero(m)
    if len(ys) < 500:
        return None
    at = np.s_[max(0, ys.min() - 75):ys.max() + 75, max(0, xs.min() - 75):xs.max() + 75]
    g = np.full(m.shape, cv2.GC_BGD, np.uint8)
    g[cv2.dilate(m, np.ones((61, 61), np.uint8)) > 0] = cv2.GC_PR_BGD
    g[m > 0] = cv2.GC_PR_FGD
    g[cv2.erode(m, np.ones((25, 25), np.uint8)) > 0] = cv2.GC_FGD
    g = g[at].copy()
    if not (g == cv2.GC_FGD).any():
        return None
    cv2.setRNGSeed(0)                                   # 같은 사진이면 늘 같은 답
    cv2.grabCut(img[at].copy(), g, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    mine = cv2.morphologyEx(((g == cv2.GC_FGD) | (g == cv2.GC_PR_FGD)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, blobs, stats, _ = cv2.connectedComponentsWithStats(mine)
    if n < 2:
        return None
    out = np.zeros(m.shape, np.uint8)
    out[at] = blobs == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    cv2.drawContours(out, cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
    return out


def differs(img, m) -> float:
    """모양 m의 안쪽과 바로 바깥의 색감 차이 (Lab의 a, b. 밝기는 그림자 때문에 보지 않는다). 녹화 23회: 병 8~11, 빈 책상 3 이하."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(float)
    inside = cv2.erode(m, np.ones((9, 9), np.uint8)) > 0
    outside = (cv2.dilate(m, np.ones((41, 41), np.uint8)) > 0) & (cv2.dilate(m, np.ones((9, 9), np.uint8)) == 0)
    if not inside.any() or not outside.any():
        return 0.0
    return float(np.linalg.norm((np.median(lab[inside], 0) - np.median(lab[outside], 0))[1:]))


def turned(img, k, t, x: float, y: float, table: float, top: float, half: float, c: dict) -> float | None:
    """병이 돌아간 각도 (rad, 0~90도). 홈에서 깊이로 잰 방향은 투명한 병에서 35도쯤 틀려 모서리로 잡았다 (실물 2026-12-28 09:43, 폭 76mm).
    방향을 모르는 채 10도마다 맞춰 보고 가장 잘 겹치는 것. 못 재면 None. 녹화 4장을 눈으로 비교: 깊이가 10~30도 틀린 3장에서 이쪽이 윤곽과 맞았다."""
    from scipy.optimize import minimize
    yaw, same = None, 0.0
    for _ in range(2):
        tries = (0.0, math.pi / 4) if yaw is None else (yaw,)
        guess = np.max([_draw(outline(x, y, a, table, top, half, c, k, t), img.shape[:2]) for a in tries], axis=0)
        mask = cut(img, guess)
        if mask is None:
            return None
        n, got = int(mask.sum()), []
        for a in np.radians(np.arange(0, 90, 10)):
            def cost(v, a=a):
                d = _draw(outline(x + v[0] * 0.01, y + v[1] * 0.01, a + v[2] * 0.2, table, top, half, c, k, t), mask.shape)
                both = int((d & mask).sum())
                return 1 - both / (int(d.sum()) + n - both)
            r = minimize(cost, [0, 0, 0], method="Nelder-Mead", options={"xatol": 0.03, "fatol": 3e-4, "maxfev": 70, "initial_simplex": [[0, 0, 0], [0.8, 0, 0], [0, 0.8, 0], [0, 0, 0.4]]})
            got.append((r.fun, x + r.x[0] * 0.01, y + r.x[1] * 0.01, (a + r.x[2] * 0.2) % (math.pi / 2)))
        fun, x, y, yaw = min(got)
        same = 1 - fun
    return float(yaw) if same >= c["overlap"] else None


def find(img, k, t, x: float, y: float, yaw: float, table: float, top: float, half: float, c: dict, times: int = 3) -> tuple | None:
    """(x, y, 겹친 비율). (x, y) 근처에서 찾는다. 못 찾으면 None."""
    from scipy.optimize import minimize
    x0, y0, same = x, y, 0.0
    for _ in range(times):
        mask = cut(img, _draw(outline(x, y, yaw, table, top, half, c, k, t), img.shape[:2]))
        if mask is None:
            return None
        n = int(mask.sum())

        def cost(v):
            d = _draw(outline(x + v[0] * 0.01, y + v[1] * 0.01, yaw + v[2] * 0.2, table, top, half, c, k, t), mask.shape)
            both = int((d & mask).sum())
            return 1 - both / (int(d.sum()) + n - both)
        best = min((minimize(cost, [0, 0, a], method="Nelder-Mead", options={"xatol": 0.02, "fatol": 2e-4, "maxfev": 130, "initial_simplex": [[0, 0, a], [0.8, 0, a], [0, 0.8, a], [0, 0, a + 0.8]]})
                    for a in (-1.2, 0, 1.2)), key=lambda r: r.fun)
        x, y, same = x + best.x[0] * 0.01, y + best.x[1] * 0.01, 1 - best.fun
        if math.hypot(x - x0, y - y0) > 0.10:
            return None
    if differs(img, _draw(outline(x, y, yaw, table, top, half, c, k, t), img.shape[:2])) < c["differs"]:      # 빈 책상도 모양대로 잘라 내면 그럴듯하게 겹친다
        return None
    far = np.array([x, y]) - t[:2, 3]
    far = far / max(1e-6, float(np.hypot(*far)))
    return float(x - far[0] * c["away"]), float(y - far[1] * c["away"]), float(same)
