import numpy as np

import pytest

from pick import MODEL_TIP, choose, describe, grip_span, match_target, nearest, outside_ratio, select_grasp

K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
VIEW = {"T": np.eye(4), "K": K}


def blob(x):
    """카메라 앞 500mm, 가로 위치 x[mm]의 작은 점 덩어리."""
    g = np.linspace(-10, 10, 5)
    return {"points": np.array([[x + a, b, 500.0] for a in g for b in g])}


def mask_at(u):
    m = np.zeros((480, 640), bool)
    m[220:260, u - 20:u + 20] = True
    return m


def test_picks_cluster_under_mask():
    assert match_target([blob(-100), blob(100)], VIEW, mask_at(420)) == 1


def test_none_when_mask_is_elsewhere():
    assert match_target([blob(-100), blob(100)], VIEW, mask_at(320)) is None


def test_none_without_clusters():
    assert match_target([], VIEW, mask_at(420)) is None


def down_grasp(x_m, z_m=0.4):
    G = np.diag([1.0, -1, -1, 1])
    G[:3, 3] = [x_m, 0, z_m]
    return G


def test_select_grasp_takes_middle_one():
    g = np.array([down_grasp(x) for x in (0.500, 0.502, 0.504, 0.506, 0.508, 0.510, 0.600)])
    tip, approach, _, _, spread = select_grasp(g, np.ones(7))
    assert tip[0] == pytest.approx(506, abs=3) and tip[2] == pytest.approx((0.4 - MODEL_TIP) * 1000)
    assert approach[2] == -1 and spread < 10


@pytest.mark.parametrize("xs", [[0.5] * 6, [0.40, 0.44, 0.48, 0.52, 0.56, 0.60, 0.64]])
def test_select_grasp_refuses_few_or_scattered(xs):
    with pytest.raises(ValueError):
        select_grasp(np.array([down_grasp(x) for x in xs]), np.ones(len(xs)))


def test_outside_ratio_catches_attached_thing():
    clean, stuck = blob(100)["points"], np.vstack([blob(100)["points"], blob(-100)["points"]])
    assert outside_ratio(clean, VIEW, mask_at(420)) == 0
    assert outside_ratio(stuck, VIEW, mask_at(420)) == pytest.approx(0.5)


def test_nearest_takes_least_turning_solution():
    now = [0, 0, 90, 0, 90, 90]
    assert nearest([([0, 0, 90, 0, 90, -163], 0), ([0, 0, 90, 0, 90, 17], 1), ([180, 0, -90, 0, -90, 90], 2)], now) == 1


def box(lx, ly, height):
    """테이블(z=0) 위 상자 윗면의 점."""
    gx, gy = np.meshgrid(np.linspace(-lx / 2, lx / 2, 41), np.linspace(-ly / 2, ly / 2, 41))
    return np.c_[500 + gx.ravel(), gy.ravel(), np.full(gx.size, float(height))]


def test_describe_lying_object_uses_short_side():
    it = describe([box(60, 230, 60)], np.array([0.0, 0, 1]), 0.0)[0]
    assert it["size"] == pytest.approx(60, abs=1) and abs(it["across"][0]) == pytest.approx(1, abs=0.01)


def test_describe_round_object_is_unchanged():
    it = describe([box(70, 75, 190)], np.array([0.0, 0, 1]), 0.0)[0]
    assert it["across"] is None and it["size"] == pytest.approx(75, abs=1)


def test_grip_span_depends_on_finger_direction():
    pts, tip = box(60, 230, 60), np.array([500.0, 0, 30])
    assert grip_span(pts, tip, np.array([1.0, 0, 0])) == pytest.approx(60, abs=1)
    assert grip_span(pts, tip, np.array([0.0, 1, 0])) == pytest.approx(230, abs=1)


def test_model_mode_skips_shape_rules_but_not_range():
    long_item = describe([box(230, 230, 40)], np.array([0.0, 0, 1]), 0.0)
    assert choose(long_item, None)[0] is None and choose(long_item, None, model=True)[0] == 0
    far = describe([box(60, 60, 100) + [400, 0, 0]], np.array([0.0, 0, 1]), 0.0)
    assert choose(far, None, model=True)[0] is None
