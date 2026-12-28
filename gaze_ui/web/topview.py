"""책상 화면을 바로 위에서 본 것처럼 펴는 행렬. 보여 주는 그림에만 쓴다: 물건 찾기, 시선, 저장 좌표는 모두 원래 카메라 화소 그대로다."""
import itertools

import numpy as np

MARGIN = 14.0            # 점 9개 둘레로 더 보여 줄 폭 (cm). 물건은 점 밖 10cm까지 받는다
LONG = 720.0             # 편 화면의 긴 쪽 (화소)
STRETCH = 0.12           # 카메라가 너무 누워 있으면 (사진 안에서 원근 배율이 이만큼까지 작아지면) 펴지 않는다


def top_view(to_cm, grid, size):
    """to_cm: 카메라 화소 → 책상 cm (gaze_real.Table.to_cm). size: 카메라 (가로, 세로).
    {"m": 카메라 화소 → 편 화면 3x3 (줄 순서대로 9개), "size": [가로, 세로]} 또는 None. 편 화면의 방향은 카메라와 가장 비슷한 90도 단위로 맞춘다."""
    h, (gw, gd), (w, ht) = np.asarray(to_cm, float), grid, size
    if not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-12:
        return None
    back = np.linalg.inv(h)

    def px(x, y):
        p = back @ [x, y, 1.0]
        return p[:2] / p[2]
    c = np.array([gw / 2, gd / 2])
    here = np.append(px(*c), 1.0)
    sign = np.sign(h[2] @ here)
    depth = np.array([h[2] @ [u, v, 1.0] for u in (0, w) for v in (0, ht)]) * sign / abs(h[2] @ here)
    if depth.min() < STRETCH:                                # 지평선이 사진에 걸리거나 가깝다
        return None
    j = np.column_stack([px(*(c + [1, 0])) - px(*(c - [1, 0])), px(*(c + [0, 1])) - px(*(c - [0, 1]))])
    j = j / np.linalg.norm(j, axis=0)
    ways = [np.array([[a, 0], [0, b]] if same else [[0, a], [b, 0]], float) for same, a, b in itertools.product((True, False), (1, -1), (1, -1))]
    p = max((q for q in ways if np.linalg.det(q) * np.linalg.det(j) > 0), key=lambda q: float((q * j).sum()))      # 거울처럼 뒤집지 않는다
    cm = np.abs(p) @ np.array([gw + 2 * MARGIN, gd + 2 * MARGIN])
    k = LONG / cm.max()
    out = np.round(k * cm)
    s = np.eye(3)
    s[:2, :2], s[:2, 2] = k * p, out / 2 - k * p @ c
    m = s @ h
    m = m * sign / abs(m[2] @ here)                          # 사진 안의 점은 셋째 값이 늘 양수
    return {"m": [float(v) for v in m.ravel()], "size": [int(v) for v in out]}
