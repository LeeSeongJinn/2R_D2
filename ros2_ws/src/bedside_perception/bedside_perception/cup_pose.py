"""컵이 섰는지 누웠는지와 누운 컵의 자리. ROS와 장비를 import하지 않는다. 길이 m, 각도 rad, 로봇 기준.

크기를 아는 컵 하나를 "세웠다면"과 "눕혔다면" 보일 윤곽으로 각각 화면에 그려, 검출된 윤곽과 겹치는 면적의 비율(겹침 / 합침)이 가장 큰 자리를 찾는다 (2026-12-26 사용자: 면적으로 비교).
그다음 그 자리의 컵까지의 거리가 잰 깊이와 맞는 쪽으로 정한다. 세운 컵과 카메라 반대쪽으로 누운 컵은 윤곽이 거의 같지만 거리는 몇 cm 다르다.
면적 숫자 하나로는 못 가린다. 실물에서 위에서 본 면적이 세운 컵 86~109, 누운 컵 85~92 cm²로 겹쳤다 (가장자리에서 깊이가 튄다).
"""
from __future__ import annotations

import cv2
import numpy as np

_T = np.linspace(0, 2 * np.pi, 40, endpoint=False)


def rings(pose: str, xy, yaw: float, plane, size: dict) -> np.ndarray:
    """바닥 테두리와 입구 테두리의 점들 (80, 3). size: base, mouth(지름), tall(길이). 누운 컵의 yaw는 입구 쪽, xy는 길이의 가운데다."""
    r0, r1, n = size["base"] / 2, size["mouth"] / 2, size["tall"]
    if pose == "standing":
        p = np.r_[np.c_[r0 * np.cos(_T), r0 * np.sin(_T), np.zeros(40)], np.c_[r1 * np.cos(_T), r1 * np.sin(_T), np.full(40, n)]]
    else:                                                    # 옆면이 테이블에 닿아 축이 조금 들린다
        a = np.arctan2(r1 - r0, n)
        c, s = np.cos(a), np.sin(a)
        p = np.concatenate([np.c_[(k - 0.5) * n * c - r * np.sin(_T) * s, r * np.cos(_T), r0 * c + k * n * s + r * np.sin(_T) * c] for k, r in ((0, r0), (1, r1))])
    c, s = np.cos(yaw), np.sin(yaw)
    p[:, :2] = p[:, :2] @ np.array([[c, s], [-s, c]]) + xy
    p[:, 2] += plane[0] * p[:, 0] + plane[1] * p[:, 1] + plane[2]
    return p


def _frame(pose: str, x: float, y: float, yaw: float, plane, size: dict) -> tuple:
    """컵 좌표(축이 z, 바닥이 z 0)의 (원점, 회전). 로봇 기준."""
    r0, r1, n = size["base"] / 2, size["mouth"] / 2, size["tall"]
    z = plane[0] * x + plane[1] * y + plane[2]
    if pose == "standing":
        return np.array([x, y, z]), np.eye(3)
    a = np.arctan2(r1 - r0, n)
    f, up = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([0.0, 0.0, 1.0])
    axis, side = f * np.cos(a) + up * np.sin(a), np.array([-f[1], f[0], 0.0])
    return np.array([x, y, z]) - f * n / 2 * np.cos(a) + up * r0 * np.cos(a), np.column_stack([side, np.cross(axis, side), axis])


def reach(pose: str, at, plane, size: dict, o, d) -> np.ndarray:
    """카메라 o에서 나간 광선들 d (N, 3)가 그 자리의 컵에 닿는 거리(d의 배수). 입구는 뚫려 있어 안쪽도 본다. 안 닿으면 nan."""
    r0, n = size["base"] / 2, size["tall"]
    k = (size["mouth"] / 2 - r0) / n
    c, r = _frame(pose, *at, plane, size)
    o, d = (np.asarray(o, float) - c) @ r, d @ r
    a = d[:, 0] ** 2 + d[:, 1] ** 2 - (k * d[:, 2]) ** 2
    b = d[:, :2] @ o[:2] - k * d[:, 2] * (r0 + k * o[2])
    e = o[:2] @ o[:2] - (r0 + k * o[2]) ** 2
    out = np.full(len(d), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.sqrt(b * b - a * e)
        for t in ((-b - root) / a, (-b + root) / a):
            z = o[2] + t * d[:, 2]
            out = np.where((t > 0) & (z >= 0) & (z <= n) & (t < out), t, out)
        t = -o[2] / d[:, 2]
        q = o[:2] + t[:, None] * d[:, :2]
        out = np.where((t > 0) & ((q ** 2).sum(1) <= r0 * r0) & (t < out), t, out)
    return np.where(np.isfinite(out), out, np.nan)


def apart(pose: str, at, mask: np.ndarray, depth: np.ndarray, K, T, plane, size: dict, most: float = 0.03) -> float:
    """그 자리의 컵까지의 거리와 잰 깊이가 어긋난 평균 (m). 윤곽 끝은 뒤의 깊이가 섞여 뺀다. 한 점은 most까지만 친다."""
    v, u = np.nonzero((cv2.erode(np.asarray(mask).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (depth > 0))
    if len(v) < 100:
        return most
    ray = np.c_[(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))] @ T[:3, :3].T
    e = np.clip(np.nan_to_num(reach(pose, at, plane, size, T[:3, 3], ray) - depth[v, u], nan=most), -most, most)
    row = (v - v.min()) // 6                                 # 줄마다 가운데 값. 입구 가까이는 깊이가 안쪽과 섞여 크게 튄다 (실물 2026-12-26)
    return float(np.mean([abs(np.median(e[row == i])) for i in np.unique(row)]))


class Shadow:
    """검출된 윤곽 하나와, 크기를 아는 컵의 윤곽이 겹치는 비율."""

    def __init__(self, mask: np.ndarray, K, T, plane, size: dict, pad: int = 25):
        v, u = np.nonzero(mask)
        self.at = np.array([max(0, u.min() - pad), max(0, v.min() - pad)])
        self.m = np.asarray(mask)[self.at[1]:v.max() + pad, self.at[0]:u.max() + pad].astype(np.uint8)
        self.n, self.K, self.T, self.plane, self.size = int(self.m.sum()), K, T, plane, size

    def share(self, pose: str, x: float, y: float, yaw: float) -> float:
        p = (rings(pose, (x, y), yaw, self.plane, self.size) - self.T[:3, 3]) @ self.T[:3, :3]
        if p[:, 2].min() < 0.05:
            return 0.0
        uv = np.c_[p[:, 0] / p[:, 2] * self.K[0, 0] + self.K[0, 2], p[:, 1] / p[:, 2] * self.K[1, 1] + self.K[1, 2]] - self.at
        if np.abs(uv).max() > 4000:
            return 0.0
        draw = np.zeros_like(self.m)
        cv2.fillConvexPoly(draw, cv2.convexHull(np.round(uv * 16).astype(np.int32)), 1, cv2.LINE_8, 4)
        both = int(cv2.countNonZero(draw & self.m))
        return both / max(1, self.n + int(cv2.countNonZero(draw)) - both)

    def best(self, pose: str, x: float, y: float, starts=(0.0,)) -> tuple:
        """가장 많이 겹치는 (비율, x, y, yaw). 여러 방향에서 시작해 조금씩 옮기며 찾는다."""
        out = (0.0, x, y, 0.0)
        for yaw in starts:
            now, step, turn = (self.share(pose, x, y, yaw), x, y, yaw), 0.012, 0.20
            while step > 0.0004:
                _, a, b, c = now
                near = [(a + step, b, c), (a - step, b, c), (a, b + step, c), (a, b - step, c)]
                near += [(a, b, c + turn), (a, b, c - turn)] if pose == "lying" else []
                new = max((self.share(pose, *q), *q) for q in near)
                if new[0] > now[0]:
                    now = new
                else:
                    step, turn = step / 2, turn / 2
            out = max(out, now)
        return out


def compare(mask: np.ndarray, depth: np.ndarray, K, T, plane, size: dict, xy) -> dict:
    """{자세: (겹침 비율, 거리 어긋남 m, x, y, yaw)}. xy: 찾기 시작할 자리."""
    s, out = Shadow(mask, K, T, plane, size), {}
    for pose, starts in (("standing", (0.0,)), ("lying", np.arange(0, 2 * np.pi, np.pi / 6))):
        share, *at = s.best(pose, *xy, starts)
        out[pose] = (share, apart(pose, at, mask, depth, K, T, plane, size), *map(float, at))
    return out


def decide(mask: np.ndarray, depth: np.ndarray, K, T, plane, size: dict, xy, c: dict, top: float | None = None) -> tuple:
    """(자세 "standing"/"lying", x, y, yaw). 모르겠으면 ("", 이유). 점수는 겹침 비율 - 거리 어긋남 / per_share_m.
    c: share(겹쳐야 하는 비율), sure(두 자세의 점수가 이만큼은 달라야 한다), per_share_m, split_m(이보다 높으면 세운 쪽).
    top: 테이블에서 잰 위 끝. 입구 언저리의 깊이는 30mm까지 튀어서 거리만으로는 세운 컵을 누웠다고 할 때가 있다 (실물 2026-12-27)."""
    got = compare(mask, depth, K, T, plane, size, xy)
    score = {p: g[0] - g[1] / c["per_share_m"] for p, g in got.items()}
    if top is not None:
        score["standing"] += float(np.clip(top - c["split_m"], -0.01, 0.01)) / c["per_share_m"]
    pose = max(score, key=score.get)
    told = ", ".join(f"{'세움' if p == 'standing' else '누움'} {g[0]:.0%} {g[1] * 1000:.0f}mm" for p, g in got.items())
    if got[pose][0] < c["share"]:
        return "", f"컵 모양과 겹치지 않아요 ({told}). 가려졌거나 다른 물건일 수 있어요"
    if abs(score["standing"] - score["lying"]) < c["sure"]:
        return "", f"컵이 섰는지 누웠는지 모르겠어요 ({told})"
    return pose, *got[pose][2:]
