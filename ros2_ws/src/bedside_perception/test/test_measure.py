"""마스크와 깊이에서 물건의 윗면 중심·크기·방향 재기. 정답을 아는 가짜 영상으로 확인한다. 장비 없음."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from bedside_perception.locate import cloud  # noqa: E402
from bedside_perception.measure import measure, touches_edge  # noqa: E402

TABLE = 0.053
K = np.array([[615.0, 0, 424], [0, 615.0, 240], [0, 0, 1]])
# 카메라가 (0.40, 0.00, 0.45)에서 똑바로 아래를 본다
T = np.array([[1.0, 0, 0, 0.40], [0, -1.0, 0, 0.0], [0, 0, -1.0, 0.45], [0, 0, 0, 1]])
SHAPE = (480, 848)
CENTER, SIZE, YAW = (0.40, 0.0), (0.20, 0.10, 0.09), np.radians(30)


def tilted(deg=30.0):
    a = np.radians(180.0 + deg)
    pose = T.copy()
    pose[:3, :3] = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return pose


def render(boxes, pose=T):
    """boxes: (cx, cy, 가로, 세로, 바닥 z, 윗면 z, yaw). (깊이 그림 m, 상자가 보이는 마스크)."""
    v, u = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(SHAPE)], -1) @ pose[:3, :3].T
    o = pose[:3, 3]
    depth = (TABLE - o[2]) / d[..., 2]
    mask = np.zeros(SHAPE, bool)
    for cx, cy, sx, sy, z0, z1, yaw in boxes:
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        oo, dd = (o - [cx, cy, 0]) @ R, d @ R          # 상자 좌표로
        dd = np.where(np.abs(dd) < 1e-12, 1e-12, dd)
        t1 = (np.array([-sx / 2, -sy / 2, z0]) - oo) / dd
        t2 = (np.array([sx / 2, sy / 2, z1]) - oo) / dd
        near, far = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
        hit = (near <= far) & (near > 0) & (near < depth)
        depth = np.where(hit, near, depth)
        mask |= hit
    return depth + np.random.default_rng(0).normal(0, 0.001, SHAPE), mask


def render_cup(xy, height=0.090, radius=0.038, pose=T):
    """위가 열린 컵(벽 3mm + 안쪽 바닥). test_locate.render와 같은 모양."""
    v, u = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(SHAPE)], -1) @ pose[:3, :3].T
    o = pose[:3, 3]
    best = (TABLE - o[2]) / d[..., 2]
    p = o + d * best[..., None]
    inside = np.hypot(p[..., 0] - xy[0], p[..., 1] - xy[1]) < radius
    best = np.where(inside, np.minimum(best, (TABLE + 0.005 - o[2]) / d[..., 2]), best)
    for z in np.arange(TABLE, TABLE + height + 1e-4, 0.001):
        t = (z - o[2]) / d[..., 2]
        q = o + d * t[..., None]
        r = np.hypot(q[..., 0] - xy[0], q[..., 1] - xy[1])
        best = np.where((r < radius) & (r > radius - 0.003), np.minimum(best, t), best)
    return best


def box(center=CENTER, size=SIZE, yaw=YAW):
    return (center[0], center[1], size[0], size[1], TABLE, TABLE + size[2], yaw)


def run(mask, depth, pose=T, **kw):
    return measure(mask, depth, K, pose, TABLE, 100, erode_px=3, top_band_m=0.02, **kw)


def yaw_error(a, b):
    return abs((a - b + np.pi / 2) % np.pi - np.pi / 2)


def check(m, center=CENTER, center_tol=0.005):
    assert np.hypot(m.x - center[0], m.y - center[1]) < center_tol
    assert abs(m.size_x - SIZE[0]) < 0.01 and abs(m.size_y - SIZE[1]) < 0.01
    assert abs(m.height - SIZE[2]) < 0.005 and abs(m.z - (TABLE + SIZE[2])) < 0.005
    assert yaw_error(m.yaw, YAW) < 0.1


def test_box_from_straight_above():
    depth, mask = render([box()])
    check(run(mask, depth))


def test_box_from_a_tilted_camera():
    pose = tilted()
    axis = pose[:3, 2]
    center = pose[:2, 3] + axis[:2] * (TABLE + SIZE[2] - pose[2, 3]) / axis[2]   # 화면 한가운데
    depth, mask = render([box(center)], pose)
    check(run(mask, depth, pose), center, center_tol=0.01)


def test_jumping_depth_at_the_mask_edge_is_ignored():
    depth, mask = render([box()])
    shrink = lambda n: cv2.erode(mask.astype(np.uint8), np.ones((n, n), np.uint8)).astype(bool)
    v, u = np.nonzero(shrink(9) & ~shrink(21))      # 마스크를 3화소 줄여도 남는 자리
    bad = np.random.default_rng(1).choice(len(v), mask.sum() // 100, replace=False)
    depth[v[bad], u[bad]] *= np.where(np.arange(len(bad)) % 2, 0.7, 1.3)
    check(run(mask, depth))


def test_tissue_sticking_out_is_not_the_top():
    tissue = (CENTER[0], CENTER[1], 0.08, 0.02, TABLE + SIZE[2], TABLE + SIZE[2] + 0.04, YAW)
    depth, mask = render([box(), tissue])
    assert run(mask, depth).height > SIZE[2] + 0.02          # 가장 높은 점을 쓰면 티슈가 윗면이 된다
    check(run(mask, depth, mode_top=True))


def test_low_thing_uses_all_points():
    low = (0.12, 0.06, 0.012)
    depth, mask = render([box(size=low)])
    m = run(mask, depth)
    assert np.hypot(m.x - CENTER[0], m.y - CENTER[1]) < 0.005 and abs(m.size_x - low[0]) < 0.01


def test_no_depth_gives_none():
    depth, mask = render([box()])
    assert run(mask, np.where(mask, 0.0, depth)) is None


def test_thing_cut_off_at_the_edge_gives_none():
    depth, mask = render([box((0.66, 0.0))])
    assert mask[:, -4:].any() and touches_edge(mask) and run(mask, depth) is None
    assert not touches_edge(render([box()])[1])


@pytest.mark.parametrize("pose,tol", [(T, 0.005), (tilted(), 0.01)], ids=["straight", "tilted"])
def test_open_cup(pose, tol):
    axis = pose[:3, 2]
    center = pose[:2, 3] + axis[:2] * (TABLE + 0.09 - pose[2, 3]) / axis[2]
    depth = render_cup(center, pose=pose) + np.random.default_rng(0).normal(0, 0.001, SHAPE)
    p = cloud(depth, K, pose).reshape(*SHAPE, 3)
    mask = (np.hypot(*np.moveaxis(p[..., :2] - center, -1, 0)) < 0.040) & (p[..., 2] > TABLE + 0.004)
    m = run(mask, depth, pose)
    assert np.hypot(m.x - center[0], m.y - center[1]) < tol
    assert abs(m.height - 0.09) < 0.005 and abs(m.size_x - 0.076) < 0.012
