"""티슈 재기. 만든 점들로 시험한다."""
from pathlib import Path

import numpy as np
import pytest

from bedside_core.config import config_path, load_config
from bedside_robot.tissue import NoTissue, find, nearer

T = load_config(config_path(Path(__file__).resolve().parents[4], "act.yaml"))["tissue"]


def scene(rise=0.045, at=(0.45, 0.02), ridge=0.5, cut=False):
    """1mm 간격으로 위에서 본 점들: 바닥, 갑(118mm), 한쪽으로 솟은 티슈."""
    y, x = np.mgrid[-0.2:0.2:0.001, 0.2:0.7:0.001]
    z = np.zeros_like(x)
    z[(abs(x - at[0]) < 0.059) & (abs(y - at[1]) < 0.059)] = 0.118
    u, v = (x - at[0]) * np.cos(ridge) + (y - at[1]) * np.sin(ridge), -(x - at[0]) * np.sin(ridge) + (y - at[1]) * np.cos(ridge)
    m = (abs(u) < 0.025) & (v > -0.03) & (v < 0.0)
    z[m] = 0.118 + rise * (1 + v[m] / 0.03)                 # v = 0 쪽 모서리가 가장 높다
    p = np.stack([x, y, z], -1)
    return p[:, 230:] if cut else p


def test_grasp_is_just_inside_the_highest_edge_and_fingers_cross_it():
    g = find(scene(), T)
    want = np.array([0.45, 0.02]) - 0.0115 * np.array([-np.sin(0.5), np.cos(0.5)])
    assert np.allclose([g.x, g.y], want, atol=0.003) and g.top == pytest.approx(0.118, abs=0.002)
    assert (g.angle - (0.5 + np.pi / 2)) % np.pi == pytest.approx(0, abs=0.05) or (g.angle - (0.5 + np.pi / 2)) % np.pi == pytest.approx(np.pi, abs=0.05)
    assert g.top + T["tip_clear"][0] <= g.z <= g.top + T["tip_clear"][1]


def test_short_tissue_cut_box_and_empty_table_are_refused():
    with pytest.raises(NoTissue, match="세워"):
        find(scene(rise=0.02), T)
    with pytest.raises(NoTissue):
        find(scene(cut=True), T)
    with pytest.raises(NoTissue):
        find(scene() * [1, 1, 0], T)


def test_nearer_places_stay_on_tissue_that_stands_high_enough():
    y, x = np.mgrid[-0.1:0.1:0.001, 0.4:0.7:0.001]
    z = np.where((abs(x - 0.55) < 0.06) & (abs(y) < 0.06), 0.118, 0.0)
    m = (x > 0.55) & (x < 0.63) & (abs(y) < 0.03)
    z[m] = 0.118 + 0.055 * (x[m] - 0.55) / 0.08                    # 뒤로 누운 휴지: 63cm에서 55mm
    p = np.stack([x, y, z], -1)
    g = find(p, T)
    got = list(nearer(p, g, (0.55, 0.0), T))
    assert got and all(h.x < g.x and h.peak - h.top >= T["min_rise"] and h.z <= h.peak for h in got) and min(h.x for h in got) > 0.58


def test_the_box_measured_from_home_is_found_beside_another_and_with_tissue_over_the_screen_edge():
    """실물 2026-12-30: 충전기와 선을 두 번째 갑으로 세거나, 늘어진 휴지가 화면 끝에 닿았다고 6회 거절했다."""
    p = scene()
    p[(abs(p[..., 0] - 0.62) < 0.05) & (abs(p[..., 1] + 0.12) < 0.05), 2] = 0.10      # 갑만 한 다른 것
    with pytest.raises(NoTissue, match="2개"):
        find(p, T)
    g, want = find(p, T, near=(0.45, 0.02)), find(scene(), T)
    assert np.allclose([g.x, g.y, g.z], [want.x, want.y, want.z], atol=0.003)
    with pytest.raises(NoTissue):
        find(p, T, near=(0.30, -0.15))                                                  # 잰 자리에 갑이 없다
    p = scene()
    p[(abs(p[..., 0] - 0.45) < 0.03) & (p[..., 1] > 0.05), 2] = 0.12                    # 화면 끝까지 늘어진 휴지. 솟은 끝은 화면 안
    with pytest.raises(NoTissue, match="화면 끝"):
        find(p, T)
    g = find(p, T, near=(0.45, 0.02))
    assert np.hypot(g.x - want.x, g.y - want.y) < 0.01


def test_a_box_split_in_two_by_the_shadow_of_standing_tissue_is_one_box():
    p = scene(ridge=0.0)
    p[(p[..., 1] > 0.021) & (p[..., 1] < 0.031), 2] = -1.0                                # 휴지 뒤로 깊이가 빈 띠
    with pytest.raises(NoTissue):
        find(p, T)
    g, want = find(p, T, near=(0.45, 0.02)), find(scene(ridge=0.0), T)
    assert np.hypot(g.x - want.x, g.y - want.y) < 0.006 and abs(g.top - want.top) < 0.002
