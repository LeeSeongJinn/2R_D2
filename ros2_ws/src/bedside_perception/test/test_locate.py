"""손목 카메라 깊이에서 컵 재기. 정답을 아는 가짜 영상으로 확인한다. 장비 없음."""
from pathlib import Path

import numpy as np
import pytest

from bedside_core.config import config_path, load_config
from bedside_perception.locate import (Cup, NotGraspable, cloud, crowded, find_red_cup, measure_cup, on_table,
                                       table_height)

ROOT = Path(__file__).resolve().parents[4]
CFG = load_config(config_path(ROOT, "perception.yaml"))["cup"]
TABLE = 0.053
K = np.array([[615.0, 0, 424], [0, 615.0, 240], [0, 0, 1]])
# 카메라가 (0.40, 0.00, 0.45)에서 똑바로 아래를 본다
T = np.array([[1.0, 0, 0, 0.40], [0, -1.0, 0, 0.0], [0, 0, -1.0, 0.45], [0, 0, 0, 1]])
SHAPE = (480, 848)


def render(cup_xy, height=0.090, radius=0.038, pose=T):
    """위가 열린 컵(벽 두께 3mm + 안쪽 바닥)과 테이블을 본 깊이 그림(m)."""
    v, u = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(SHAPE)], -1) @ pose[:3, :3].T
    o = pose[:3, 3]
    best = (TABLE - o[2]) / d[..., 2]
    p = o + d * best[..., None]
    inside = np.hypot(p[..., 0] - cup_xy[0], p[..., 1] - cup_xy[1]) < radius
    best = np.where(inside, np.minimum(best, (TABLE + 0.005 - o[2]) / d[..., 2]), best)
    for z in np.arange(TABLE, TABLE + height + 1e-4, 0.001):
        t = (z - o[2]) / d[..., 2]
        q = o + d * t[..., None]
        r = np.hypot(q[..., 0] - cup_xy[0], q[..., 1] - cup_xy[1])
        best = np.where((r < radius) & (r > radius - 0.003), np.minimum(best, t), best)
    return best


def noisy(depth):
    return depth + np.random.default_rng(0).normal(0, 0.001, depth.shape)


@pytest.mark.parametrize("cup_xy", [(0.40, 0.0), (0.46, 0.02), (0.34, -0.02)])
def test_open_cup_is_measured(cup_xy):
    depth = noisy(render(cup_xy))
    table = table_height(cloud(depth, K, T, step=4), CFG)
    assert abs(table - TABLE) < 0.0015
    cup = measure_cup(cloud(depth, K, T), table, CFG)
    assert np.hypot(cup.x - cup_xy[0], cup.y - cup_xy[1]) < 0.003
    assert abs(cup.height - 0.090) < 0.004 and abs(cup.diameter - 0.076) < 0.006


@pytest.mark.parametrize("height,radius,why", [(0.030, 0.038, "거리값|높이|둥글게|윗면"), (0.200, 0.038, "높이"),
                                               (0.090, 0.060, "지름")])
def test_things_that_are_not_graspable_cups_are_refused(height, radius, why):
    depth = noisy(render((0.40, 0.0), height, radius))
    with pytest.raises(NotGraspable, match=why):
        measure_cup(cloud(depth, K, T), TABLE, CFG)


def test_lying_box_is_not_a_cup():
    rng = np.random.default_rng(0)
    box = np.c_[rng.uniform(0, 0.2, 5000), rng.uniform(0, 0.04, 5000), np.full(5000, TABLE + 0.08)]
    with pytest.raises(NotGraspable):
        measure_cup(box, TABLE, CFG)


@pytest.mark.parametrize("points", [np.zeros((0, 3)), np.full((5000, 3), 0.3)])
def test_table_is_refused_not_guessed(points):
    with pytest.raises(NotGraspable, match="테이블"):
        table_height(points, CFG)


def _red_image(cup_xy, depth, pose=T):
    """깊이 점이 컵 원 안이고 테이블보다 높은 곳을 빨갛게 칠한 BGR 그림."""
    v, u = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    p = np.stack([(u - K[0, 2]) * depth / K[0, 0], (v - K[1, 2]) * depth / K[1, 1], depth], -1) @ pose[:3, :3].T + pose[:3, 3]
    red = (np.hypot(p[..., 0] - cup_xy[0], p[..., 1] - cup_xy[1]) < 0.040) & (p[..., 2] > TABLE + 0.004)
    img = np.full((*SHAPE, 3), 120, np.uint8)
    img[red] = (20, 20, 220)
    return img


def test_red_cup_is_found_by_colour():
    pytest.importorskip("cv2")
    depth = render((0.42, 0.01))
    cup = find_red_cup(_red_image((0.42, 0.01), depth), depth, K, T, TABLE, CFG)
    assert cup.name == "red cup" and np.hypot(cup.x - 0.42, cup.y - 0.01) < 0.003


def test_no_red_thing_gives_none():
    pytest.importorskip("cv2")
    assert find_red_cup(np.full((*SHAPE, 3), 120, np.uint8), render((0.4, 0.0)), K, T, TABLE, CFG) is None


def _tilted(tilt_deg=20.0, yaw_deg=30.0):
    """똑바로 아래에서 기울이고 돌린 카메라. 회전 행렬이 대칭이 아니라서 전치를 잘못 쓰면 걸린다."""
    a, b = np.radians(180.0 + tilt_deg), np.radians(yaw_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    pose = T.copy()
    pose[:3, :3] = rz @ rx
    return pose


def test_tilted_and_turned_camera():
    pose = _tilted()
    d = pose[:3, 2]
    xy = pose[:2, 3] + d[:2] * (TABLE - pose[2, 3]) / d[2]          # 화면 한가운데가 닿는 테이블 자리
    depth = noisy(render(xy, pose=pose))
    table = table_height(cloud(depth, K, pose, step=4), CFG)
    cup = measure_cup(cloud(depth, K, pose), table, CFG)
    assert abs(table - TABLE) < 0.0015 and np.hypot(cup.x - xy[0], cup.y - xy[1]) < 0.003


def test_points_outside_the_table_area_are_dropped():
    pts = np.array([[0.4, 0.0, 0.05], [0.1, 0.0, 0.05], [0.4, 0.5, 0.05], [1.0, 0.0, 0.05]])
    assert len(on_table(pts, CFG)) == 1


def test_table_height_spread_over_many_levels_is_refused():
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(0, 1, (5000, 2)), rng.uniform(*CFG["table_z_range"], 5000)]
    with pytest.raises(NotGraspable, match="분명하지"):
        table_height(pts, CFG)


def test_stray_points_do_not_move_the_center():
    depth = noisy(render((0.40, 0.0)))
    pts = cloud(depth, K, T)
    rng = np.random.default_rng(1)
    stray = np.c_[rng.normal(0.47, 0.002, 200), rng.normal(0.0, 0.002, 200), np.full(200, TABLE + 0.088)]
    cup = measure_cup(np.vstack([pts, stray]), TABLE, CFG)
    assert np.hypot(cup.x - 0.40, cup.y) < 0.003


@pytest.mark.parametrize("height,blocked", [(TABLE + 0.09, True), (TABLE + 0.02, False)])
def test_tall_thing_beside_the_cup(height, blocked):
    cup = Cup("cup", 0.40, 0.0, TABLE + 0.09, TABLE, 0.076)
    near = np.tile([0.465, 0.0, height], (50, 1))
    assert crowded(near, cup, CFG) is blocked


def test_two_red_things_are_refused():
    pytest.importorskip("cv2")
    img = np.full((*SHAPE, 3), 120, np.uint8)
    img[100:180, 100:180] = img[250:330, 500:580] = (20, 20, 220)
    with pytest.raises(NotGraspable, match="2개"):
        find_red_cup(img, render((0.4, 0.0)), K, T, TABLE, CFG)


def test_red_cup_cut_off_at_the_edge_is_refused():
    pytest.importorskip("cv2")
    depth = render((0.40, 0.11))
    with pytest.raises(NotGraspable, match="화면 끝"):
        find_red_cup(_red_image((0.40, 0.11), depth), depth, K, T, TABLE, CFG)
