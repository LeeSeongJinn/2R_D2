"""고정 카메라 한 대(컬러)로 사람의 머리·몸·손이 로봇 기준 어디 있는지 잰다. ROS와 MediaPipe를 import하지 않는다. 길이 m.

MediaPipe는 관절의 화면 자리와, 보통 체격의 사람이라고 친 몸 안의 자리(m)를 함께 준다. 둘을 맞춰 카메라에서의 거리를 구한다.
체격이 다르거나 몸이 일부만 보이면 거리가 틀린다. 그래서 한 점 대신, 있을 수 있는 앞뒤 범위(depth_error)를 STEP마다 채운 점들을 낸다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# MediaPipe Pose의 관절 번호
EARS, NOSE, SHOULDERS, ELBOWS, WRISTS, FINGERS, HIPS, LEGS = (7, 8), 0, (11, 12), (13, 14), (15, 16), (19, 20), (23, 24), (25, 26, 27, 28)
STEP = 0.15                    # 이 간격이면 점 사이에 사람이 빠져나갈 틈이 없다 (거리 여유 person_clearance 이하)
PALM = (0, 9, 12)              # Hand의 손목, 손바닥 위쪽, 가운뎃손가락 끝


class Lens:
    """카메라의 렌즈 값과 로봇 기준 자리. tools/probe/fixed_camera.py가 잰 파일."""

    def __init__(self, d: dict):
        self.k, self.dist, self.t = np.array(d["k"], float), np.array(d["dist"], float), np.array(d["camera_to_robot"], float)
        self.size, self.markers = tuple(d["size"]), {int(i): np.array(p, float) for i, p in d.get("markers", {}).items()}
        r = self.t[:3, :3]
        if self.k.shape != (3, 3) or self.t.shape != (4, 4) or not (np.isfinite(self.k).all() and np.isfinite(self.dist).all() and np.isfinite(self.t).all()) \
                or not self.k[0, 0] > 0 or np.abs(r @ r.T - np.eye(3)).max() > 1e-3 or np.linalg.det(r) < 0:
            raise ValueError("고정 카메라 파일이 이상해요")

    def rays(self, px) -> np.ndarray:
        """화면 점들(N, 2) → 거리 1에서의 자리 (N, 2). 렌즈가 휘게 찍은 것을 편다."""
        p = (np.asarray(px, float) - self.k[:2, 2]) / [self.k[0, 0], self.k[1, 1]]
        d, x = np.r_[self.dist.ravel(), np.zeros(5)][:5], p.copy()
        for _ in range(10):
            r2 = (x ** 2).sum(1, keepdims=True)
            xy = x[:, :1] * x[:, 1:]
            shift = np.hstack([2 * d[2] * xy + d[3] * (r2 + 2 * x[:, :1] ** 2), d[2] * (r2 + 2 * x[:, 1:] ** 2) + 2 * d[3] * xy])
            x = (p - shift) / (1 + d[0] * r2 + d[1] * r2 ** 2 + d[4] * r2 ** 3)
        return x

    def robot(self, points) -> np.ndarray:
        return np.asarray(points, float) @ self.t[:3, :3].T + self.t[:3, 3]


def load(path) -> Lens | None:
    """파일이 없으면 None, 있는데 이상하면 예외."""
    path = Path(path)
    return Lens(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else None


def place(world, rays, use) -> tuple:
    """몸 안의 자리(N, 3)와 화면에서 본 방향(N, 2)으로 관절마다의 자리. (카메라 기준 N x 3, 맞지 않는 정도). 못 재면 (None, 큰 값).
    몸의 방향은 MediaPipe가 카메라 기준으로 주므로 옮긴 양만 구한다."""
    w, r, use = np.asarray(world, float), np.asarray(rays, float), np.asarray(use, bool)
    if use.sum() < 4 or not (np.isfinite(w).all() and np.isfinite(r).all()):
        return None, np.inf
    a, b = [], []
    for k in (0, 1):
        m = np.zeros((int(use.sum()), 3))
        m[:, k], m[:, 2] = 1, -r[use, k]
        a.append(m)
        b.append(r[use, k] * w[use, 2] - w[use, k])
    a, b = np.concatenate(a), np.concatenate(b)
    t = np.linalg.lstsq(a, b, rcond=None)[0]
    x = w + t
    if not (x[:, 2] > 0.1).all():
        return None, np.inf
    off = float(np.sqrt(np.mean((a @ t - b) ** 2)) * np.sqrt(2) / np.median(x[:, 2]))
    x[use, :2] = r[use] * x[use, 2:]                     # 본 것은 본 방향에, 못 본 것은 몸 모양대로
    return x, off


def spread(points, error: float) -> np.ndarray:
    """점마다 보는 방향을 따라 앞에서 뒤까지 STEP보다 촘촘한 점들 (카메라 기준). 가운데 점이 들어간다."""
    out = []
    for p in np.asarray(points, float):
        n = 2 * int(np.ceil(np.linalg.norm(p) * error / STEP)) + 1
        out += [p * k for k in np.linspace(1 - error, 1 + error, n)]
    return np.array(out)


def body(world, px, seen, lens: Lens, c: dict) -> dict | None:
    """Pose 한 사람 → {"heads", "bodies", "hands"} (로봇 기준 점들). 자리를 못 재면 None."""
    px = np.asarray(px, float)
    seen = (np.asarray(seen, float) >= c["seen"]) & (px >= 0).all(1) & (px < lens.size).all(1)     # 화면 밖은 짐작한 자리다
    x, off = place(world, lens.rays(px), seen)
    if x is None or off > c["misfit"]:
        return None
    mid = lambda ids: x[list(ids)].mean(0)  # noqa: E731
    head = mid(EARS) if seen[list(EARS)].all() else x[NOSE]
    chest, hips = mid(SHOULDERS), mid(HIPS)
    trunk = [x[i] for i in SHOULDERS] + [chest, (chest + hips) / 2]      # 이불에 가려도 몸통은 있는 것으로 친다
    trunk += [x[i] for i in HIPS + LEGS if seen[i]]
    arms = [x[i] for i in ELBOWS + WRISTS + FINGERS if seen[i]]
    arms += [mid(pair) for pair in zip(ELBOWS, WRISTS) if seen[list(pair)].all()]
    put = lambda parts: lens.robot(spread(parts, c["depth_error"])).tolist() if parts else []  # noqa: E731
    return {"heads": put([head]), "bodies": put(trunk), "hands": put(arms)}


def hand(world, px, lens: Lens, c: dict) -> list | None:
    """Hand 하나 → 로봇 기준 점들. 못 재면 None."""
    px = np.asarray(px, float)
    x, off = place(world, lens.rays(px), (px >= 0).all(1) & (px < lens.size).all(1))
    if x is None or off > c["misfit"]:
        return None
    return lens.robot(spread(x[list(PALM)], c["depth_error"])).tolist()


class Frozen:
    """영상이 멈췄는지. 카메라에는 늘 잡음이 있어 똑같은 그림이 이어지면 새 그림이 아니다."""

    def __init__(self, limit_s: float):
        self.limit, self.last, self.at = limit_s, None, None

    def __call__(self, img, t: float) -> bool:
        s = np.asarray(img)[::7, ::7].tobytes()
        if s != self.last:
            self.last, self.at = s, t
        return t - self.at > self.limit
