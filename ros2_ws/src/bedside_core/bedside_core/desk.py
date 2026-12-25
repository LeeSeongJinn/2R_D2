"""책상 좌표(환자 왼쪽 앞 점이 0, 오른쪽 x, 먼 쪽 y, 위 z) → 로봇 좌표. 길이 m."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def fit(desk, robot) -> tuple:
    """같은 점들의 책상 좌표와 로봇 좌표로 (4x4 변환, 점마다 어긋난 거리). 한 줄로 놓인 점으로는 못 구한다."""
    a, b = np.asarray(desk, float), np.asarray(robot, float)
    if len(a) < 3 or a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("점이 3개 이상 있어야 해요")
    ca, cb = a.mean(0), b.mean(0)
    u, s, vt = np.linalg.svd((a - ca).T @ (b - cb))
    if s[1] < 0.05 * s[0]:
        raise ValueError("점들이 한 줄로 놓여 있어요")
    r = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, cb - r @ ca
    return t, np.linalg.norm((a @ r.T + t[:3, 3]) - b, axis=1)


def load(path) -> np.ndarray | None:
    """저장한 변환. 파일이 없으면 None, 있는데 이상하면 예외."""
    path = Path(path)
    if not path.is_file():
        return None
    t = np.array(json.loads(path.read_text(encoding="utf-8"))["desk_to_robot"], float)
    if t.shape != (4, 4) or not np.isfinite(t).all() or np.abs(t[:3, :3] @ t[:3, :3].T - np.eye(3)).max() > 1e-3 or np.linalg.det(t[:3, :3]) < 0 or np.abs(t[3] - [0, 0, 0, 1]).max() > 1e-9:
        raise ValueError(f"책상 위치 파일이 이상해요: {path}")
    return t


def ray(t, eye, to) -> tuple:
    """책상 좌표의 시선 (눈 자리, 방향) → 로봇 좌표의 (눈 자리, 길이 1인 방향)."""
    eye, to = np.asarray(eye, float), np.asarray(to, float)
    if eye.shape != (3,) or to.shape != (3,) or not (np.isfinite(eye).all() and np.isfinite(to).all()) or np.linalg.norm(to) < 1e-6:
        raise ValueError("시선 값이 이상해요")
    return (t[:3, :3] @ eye + t[:3, 3]).tolist(), (t[:3, :3] @ to / np.linalg.norm(to)).tolist()


def hit(origin, direction, z: float):
    """시선이 높이 z의 평면에 닿는 점 (x, y, z). 아래를 보지 않거나 거의 수평이면 None."""
    if not all(map(math.isfinite, (*origin, *direction))):
        return None
    n = math.hypot(*direction)
    if n < 1e-9 or direction[2] / n > -0.1 or origin[2] <= z:
        return None
    k = (z - origin[2]) / direction[2]
    return origin[0] + k * direction[0], origin[1] + k * direction[1], z
