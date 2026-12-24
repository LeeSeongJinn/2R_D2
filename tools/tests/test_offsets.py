"""벗어난 장면 만들기: 옮긴 방향·크기와 답이 맞는지. 녹화가 없는 PC에서는 건너뛴다."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import convert as m  # noqa: E402

C = m.settings()
EPS = m.episodes(C) if (m.ROOT / C["raw"]).is_dir() else []
pytestmark = pytest.mark.skipif(not EPS, reason="녹화 원본이 이 PC에 없음")


def test_answers_bring_the_hand_back_and_pictures_move_the_right_way():
    import cv2
    import offsets
    s = offsets.Scene(EPS[12], C)
    i, box = offsets.places(s, C)[0], s.box()          # 갑이 다 보이는 높은 장면
    a = s.image(i)
    assert np.abs(s.draw(i, (0, 0), box).astype(float) - a).mean() < 3           # 옮기지 않으면 원래 사진
    off = np.array([-0.03, 0.02])
    b = s.draw(i, off, box)
    p, r = s.tip[i]
    at, rc = s.camera(i)
    k = s.k
    px = lambda w, cam: (lambda q: np.array([k[0, 0] * q[0] / q[2] + k[0, 2], k[1, 1] * q[1] / q[2] + k[1, 2]]))(rc.T @ (w - cam))  # noqa: E731
    want = px(np.r_[box.mean(0), 0.118], at + np.r_[off, 0]) - px(np.r_[box.mean(0), 0.118], at)
    u, v = px(np.r_[box.mean(0), 0.118], at).astype(int)
    v = min(v, 239 - 30)
    patch = a[v - 25:v + 25, u - 25:u + 25]
    _, _, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(b, patch, cv2.TM_CCOEFF_NORMED))
    assert np.abs(np.array([x + 25 - u, y + 25 - v]) - want).max() < 4            # 사진 속 갑이 카메라 반대로 그만큼 옮겨짐
    n = 0
    for ims, state, act in offsets.make(EPS[12], C, seed=1):
        n += 1
        assert len(ims) == len(state) == len(act) and state[0].tolist() == [0, 1] and state[-1].tolist() == [1, 0]
        q = np.cumsum([s.tip[i][1] @ x[:3] for x in act[:8]], 0)[-1][:2]          # 첫 0.8초에 옆으로 간 거리
        assert 0.004 < np.linalg.norm(q) < 0.056
    assert n == C["fix"]["per_episode"]
