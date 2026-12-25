"""고정 카메라의 렌즈와 자리 재기 (tools/probe/fixed_camera.py)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "probe"))
import desk_to_robot as d  # noqa: E402
import fixed_camera as f  # noqa: E402

K, DIST, SIZE = np.array([[1000., 0, 650], [0, 1005, 350], [0, 0, 1]]), np.array([0.1, -0.2, 0.001, 0.001, 0]), (1280, 720)
RNG = np.random.default_rng(3)


def look(eye, at, up=(0, 0, 1)):
    """카메라 → 세상 4x4."""
    z = np.subtract(at, eye) / np.linalg.norm(np.subtract(at, eye))
    x = np.cross(z, up) / np.linalg.norm(np.cross(z, up))
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = np.c_[x, np.cross(z, x), z], eye
    return t


def see(pts, t, noise=0.2):
    i = np.linalg.inv(t)
    px = cv2.projectPoints(np.asarray(pts, float), cv2.Rodrigues(i[:3, :3])[0], i[:3, 3], K, DIST)[0][:, 0]
    return px + RNG.normal(0, noise, px.shape)


def sheets(n, spread):
    """종이를 여러 자세로 비춘 장면. 종이의 z는 안쪽을 본다."""
    out = []
    for _ in range(n):
        x, y = RNG.uniform(-spread, spread, 2)
        t = look([0.1 + x, 0.14 + y, -0.45], [0.1 + x / 4, 0.14 + y / 4, 0], (0, -1, 0))
        out.append({i: see(f.on_sheet(i), t) for i in range(1, 10)})
    return out


def test_corners_match_the_printed_sheet():
    got = f.detect(cv2.cvtColor(d.sheet(), cv2.COLOR_GRAY2BGR))
    assert sorted(got) == list(range(1, 10))
    for i, c in got.items():
        assert np.abs((c + 0.5) / d.DPI * 0.0254 - f.on_sheet(i)[:, :2]).max() < 0.0003, i


def test_lens():
    k, dist, err = f.lens(sheets(15, 0.35), SIZE)
    assert err < 0.4 and abs(k[0, 0] / K[0, 0] - 1) < 0.01 and np.abs(k[:2, 2] - K[:2, 2]).max() < 10


def test_lens_needs_tilted_views():
    with pytest.raises(ValueError, match="기울"):
        f.lens(sheets(15, 0.02), SIZE)
    with pytest.raises(ValueError, match="모자"):
        f.lens(sheets(5, 0.35), SIZE)


DESK = np.eye(4)
DESK[:3, :3], DESK[:3, 3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [0.75, -0.22, 0.0]


def marks(cam, only=range(1, 10)):
    at = d.points((45, 45))
    return dict(zip(only, see([DESK[:3, :3] @ at[i] + DESK[:3, 3] for i in only], cam)))


@pytest.mark.parametrize("eye", [(-0.9, 0.3, 1.3), (1.8, 0.8, 1.0), (0.5, 0.0, 1.6)])
def test_place(eye):
    cam = look(eye, (0.52, 0, 0), (0.01, 0.02, 1))
    t, err = f.place(marks(cam), (45, 45), DESK, K, DIST)
    assert np.linalg.norm(t[:3, 3] - eye) < 0.02 and max(err.values()) < 0.003
    p = np.r_[0.4, 0.3, 1.2, 1]                                  # 마커에서 떨어진 곳(환자 쪽)에서도 맞는지
    assert np.linalg.norm((t @ p - cam @ p)[:3]) < 0.02


def test_place_refuses_wrong_markers():
    cam = look((-0.9, 0.3, 1.3), (0.52, 0, 0))
    with pytest.raises(ValueError, match="5개"):
        f.place(marks(cam, [1, 2, 3, 5]), (45, 45), DESK, K, DIST)
    m = marks(cam)
    m[1], m[9] = m[9], m[1]
    with pytest.raises(ValueError):
        f.place(m, (45, 45), DESK, K, DIST)
    with pytest.raises(ValueError):
        f.place(marks(cam), (45, 30), DESK, K, DIST)     # 5cm쯤 틀린 간격은 여기서 못 거른다. desk_to_robot.py가 잰 간격을 쓰는 이유
