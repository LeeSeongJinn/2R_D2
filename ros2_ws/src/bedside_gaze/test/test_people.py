"""고정 카메라로 사람 자리 재기 (people.py). 꾸며 낸 사람을 꾸며 낸 카메라로 본다."""
import json

import numpy as np
import pytest

from bedside_gaze import people as P

C = {"seen": 0.5, "misfit": 0.12, "depth_error": 0.25}
# 침대에 기대앉은 사람 (엉덩이 가운데가 0, 화면 오른쪽 x, 아래 y, 먼 쪽 z)
W = np.zeros((33, 3))
for i, p in {0: (0, -.62, -.12), 7: (.08, -.62, 0), 8: (-.08, -.62, 0), 11: (.18, -.45, 0), 12: (-.18, -.45, 0), 13: (.25, -.2, -.05), 14: (-.25, -.2, -.05),
             15: (.2, -.1, -.28), 16: (-.2, -.1, -.28), 19: (.18, -.1, -.38), 20: (-.18, -.1, -.38), 23: (.1, 0, 0), 24: (-.1, 0, 0),
             25: (.12, .1, -.4), 26: (-.12, .1, -.4), 27: (.12, .4, -.5), 28: (-.12, .4, -.5)}.items():
    W[i] = p
KNOWN = sorted(set(range(33)) - set(np.flatnonzero((W == 0).all(1))))
SEEN = np.zeros(33)
SEEN[KNOWN] = 0.9


def lens(dist=(0.12, -0.25, 0.001, -0.002, 0)):
    """침대 발치 위에서 내려다보는 카메라."""
    a = np.radians(35)
    t = np.eye(4)
    t[:3, :3] = np.array([[0, -np.sin(a), np.cos(a)], [-1, 0, 0], [0, -np.cos(a), -np.sin(a)]])
    t[:3, 3] = [-1.0, 0.2, 1.4]
    return P.Lens({"k": [[900, 0, 640], [0, 900, 360], [0, 0, 1]], "dist": list(dist), "size": [1280, 720], "camera_to_robot": t.tolist()})


def shoot(ln, x):
    """카메라 기준 점들 → 화면 자리."""
    p = x[:, :2] / x[:, 2:]
    k1, k2, p1, p2, k3 = ln.dist
    r2, xy = (p ** 2).sum(1, keepdims=True), p[:, :1] * p[:, 1:]
    q = p * (1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3) + np.hstack([2 * p1 * xy + p2 * (r2 + 2 * p[:, :1] ** 2), p1 * (r2 + 2 * p[:, 1:] ** 2) + 2 * p2 * xy])
    return q * [900, 900] + [640, 360]


def near(points, target):
    return min(np.linalg.norm(np.array(p) - target) for p in points)


def test_undoes_the_lens():
    ln = lens()
    x = np.random.default_rng(1).uniform([-.6, -.35, 1], [.6, .35, 1.0001], (50, 3))
    assert np.abs(ln.rays(shoot(ln, x)) - x[:, :2] / x[:, 2:]).max() < 1e-5


@pytest.mark.parametrize("at", [(0, 0.05, 2.3), (.5, .1, 2.4), (-.7, 0, 2.6)])
@pytest.mark.parametrize("size,off", [(1.0, 0.01), (0.85, 0.08), (1.2, 0.09)])
def test_finds_every_part(at, size, off):
    """보통 체격이면 1cm, 15% 작거나 20% 큰 사람도 낸 점들 가운데 하나가 9cm 안에 있다."""
    ln = lens()
    x = W * size + at
    b = P.body(W, shoot(ln, x), SEEN, ln, C)
    r = ln.robot(x)
    assert near(b["heads"], r[[7, 8]].mean(0)) < off
    assert max(near(b["hands"], r[i]) for i in (13, 14, 15, 16, 19, 20)) < off
    assert max(near(b["bodies"], r[i]) for i in (11, 12, 23, 24, 25, 28)) < off


def test_points_leave_no_gap():
    pts = np.array(P.spread([(0.9, 0.6, 3.0)], 0.25))
    assert np.linalg.norm(np.diff(pts, axis=0), axis=1).max() <= P.STEP and np.abs(pts - np.array([0.9, 0.6, 3.0])).sum(1).min() < 1e-9


def test_covered_body_still_counts():
    """이불로 다리와 손이 가려도 머리와 몸통은 낸다."""
    ln, s = lens(), SEEN.copy()
    s[[13, 14, 15, 16, 19, 20, 23, 24, 25, 26, 27, 28]] = 0.1
    b = P.body(W, shoot(ln, W + [0, 0.2, 1.8]), s, ln, C)
    assert b["heads"] and b["bodies"] and not b["hands"]


def test_parts_outside_the_picture():
    """발이 화면 밖이면 내지 않고, 그 때문에 다른 자리가 틀어지지도 않는다."""
    ln, x = lens(), W + [-.5, .1, 1.3]
    b, r = P.body(W, shoot(ln, x), SEEN, ln, C), ln.robot(x)
    assert near(b["heads"], r[0]) < 0.02 and near(b["bodies"], r[11]) < 0.02 and near(b["bodies"], r[28]) > 0.1


def test_says_when_it_cannot_measure():
    ln = lens()
    px = shoot(ln, W + [0, 0.2, 1.8])
    assert P.body(W, px, np.zeros(33), ln, C) is None
    assert P.body(W, px + np.random.default_rng(0).normal(0, 150, px.shape), SEEN, ln, C) is None
    assert P.body(np.full_like(W, np.nan), px, SEEN, ln, C) is None


def test_hand():
    ln = lens()
    w = np.zeros((21, 3))
    w[:, 1] = -np.linspace(0, 0.17, 21)
    w[:, 0] = np.tile([-.03, 0, .03], 7)
    x = w + [.1, .1, 1.2]
    h = P.hand(w, shoot(ln, x), ln, C)
    assert max(near(h, ln.robot(x)[i]) for i in P.PALM) < 0.01


def test_frozen_picture():
    f, rng = P.Frozen(0.4), np.random.default_rng(0)
    a = rng.integers(0, 255, (72, 128, 3), np.uint8)
    assert not f(a, 0.0) and not f(a, 0.3) and f(a, 0.5) and f(a, 9.0)
    assert not f(rng.integers(0, 255, (72, 128, 3), np.uint8), 9.1)


def test_file(tmp_path):
    assert P.load(tmp_path / "x.json") is None
    good = {"k": lens().k.tolist(), "dist": [0] * 5, "size": [1280, 720], "camera_to_robot": np.eye(4).tolist(), "markers": {"1": [10, 20]}}
    (tmp_path / "x.json").write_text(json.dumps(good))
    assert P.load(tmp_path / "x.json").markers[1].tolist() == [10, 20]
    good["camera_to_robot"][0][0] = 2.0
    (tmp_path / "x.json").write_text(json.dumps(good))
    with pytest.raises(ValueError):
        P.load(tmp_path / "x.json")
