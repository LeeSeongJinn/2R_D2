"""멀티탭 구멍을 카메라로 재기 (tools/act/plug_hole.py). 그린 사진으로만 한다. 실물 사진은 저장소에 없다."""
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/act"), str(ROOT / "ros2_ws/src/bedside_core")]
import plug_hole as ph  # noqa: E402
from bedside_core.config import config_path, load_config  # noqa: E402

G = load_config(config_path(ROOT, "top.yaml"))["things"]["adapter"]["plug"]
S, AT, LINE, K = G["hole"], np.array(G["socket"][:2]), G["socket"][3] + math.pi / 2, (603.2, 603.0, 319.4, 246.9)


def camera(lean: float = 0.12, up: float = 0.20) -> tuple:
    """멀티탭 위 up에서 lean만큼 기울여 내려다보는 카메라."""
    z = np.array([math.sin(lean), 0, -math.cos(lean)])
    x = np.cross([0, 1.0, 0], z)
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z], np.array([AT[0], AT[1], S["high"]]) - z * up


def photo(pose, mid, turn=0.0, holes=2, slit=False):
    """구멍 면을 그린 사진. slit: 구멍 하나와 19mm 떨어진 곳의 길쭉한 어두운 것."""
    v, u = np.mgrid[0:480, 0:640]
    d = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones(u.shape)], -1) @ pose[0].T
    p = (pose[1] + d * ((S["high"] - pose[1][2]) / d[..., 2])[..., None])[..., :2]
    e = np.array([math.cos(LINE + turn), math.sin(LINE + turn)])
    img = np.full(u.shape, 185.0)
    for sign in (1, -1)[:holes]:
        img[np.hypot(*np.moveaxis(p - (mid + sign * e * S["gap"] / 2), -1, 0)) < S["r"]] = 90
    if slit:
        q = p - (mid - e * S["gap"] / 2)
        img[(np.abs(q[..., 0]) < 0.0011) & (np.abs(q[..., 1]) < 0.005)] = 90
    img = cv2.GaussianBlur(img, (0, 0), 0.8) + np.random.default_rng(0).normal(0, 3, u.shape)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("off", [(0, 0), (0.005, -0.004), (-0.009, 0.008)])
def test_it_measures_a_moved_socket(off):
    pose = camera()
    o = ph.find(photo(pose, AT + off, turn=0.05), K, pose, AT, LINE, S)
    assert np.hypot(*(np.array([o.x, o.y]) - AT - off)) < 0.0005 and o.turn == pytest.approx(0.05, abs=0.02)


@pytest.mark.parametrize("bad", [{"holes": 1}, {"holes": 0}, {"holes": 1, "slit": True}, {"turn": 0.4}])
def test_it_refuses_when_two_round_holes_are_not_there(bad):
    pose = camera()
    with pytest.raises(ph.Unsure):
        ph.find(photo(pose, AT, **bad), K, pose, AT, LINE, S)


def test_it_does_not_take_the_next_socket():
    pose = camera()
    with pytest.raises(ph.Unsure):
        ph.find(photo(pose, AT + [0.042, 0]), K, pose, AT, LINE, S)


def test_photos_that_disagree_are_not_averaged():
    o = [ph.Hole(x, 0.0, 0.0, 0.019, np.zeros((2, 2))) for x in (0.0, 0.0, 0.002)]
    with pytest.raises(ph.Unsure):
        ph.middle(o, S)
