"""책상 점의 마커를 보고 로봇 좌표를 재기 (tools/probe/desk_to_robot.py). 그린 사진으로 시험한다."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "probe"))
import desk_to_robot as d  # noqa: E402

from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402

ACT, ARM = load_config(config_path(d.ROOT, "act.yaml")), load_config(config_path(d.ROOT, "real.yaml"))["arm"]
CAM = joint_path.camera(ACT["start_joints"], ACT["limits"]["links"], np.load(config_path(d.ROOT, "perception.yaml").parent / "flange_to_cam.npy"), ARM["tcp_length"])
K = (605.0, 605.0, 424.0, 240.0)
GRID, SIDE = (45, 45), 0.05


def truth():
    a = np.radians(80)
    t = np.eye(4)
    t[:2, :2], t[:3, 3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], [0.72, -0.2, 0.001]
    return t


def scene(t, moved=(0, 0)):
    """책상 점에 마커를 붙인 사진과 깊이 (m)."""
    img, inv = np.full((480, 848), 200, np.uint8), np.linalg.inv(CAM)
    kk = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1]])
    book = cv2.aruco.getPredefinedDictionary(d.DICT)
    for i, p in d.points(GRID).items():
        m = np.pad(cv2.aruco.generateImageMarker(book, i, 240), 60, constant_values=255)
        h, off = SIDE / 2 * 360 / 240, np.r_[moved, 0] if i == 5 else 0
        cs = [inv @ t @ np.r_[np.array(p) + off + [x, y, 0], 1] for x, y in ((-h, h), (h, h), (h, -h), (-h, -h))]
        px = np.float32([(kk @ c[:3] / c[2])[:2] for c in cs])
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [360, 0], [360, 360], [0, 360]]) - 0.5, px)
        on = cv2.warpPerspective(np.full_like(m, 255), H, (848, 480)) > 250
        img[on] = cv2.warpPerspective(m, H, (848, 480), flags=cv2.INTER_AREA)[on]
    v, u = np.mgrid[:480, :848]
    ray = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones_like(u, float)], -1) @ CAM[:3, :3].T
    z = (t[2, 3] - CAM[2, 3]) / ray[..., 2]
    z = z + np.random.default_rng(0).normal(0, 0.002, z.shape)
    z[::7, ::5] = 0                                                   # 깊이가 빈 곳
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), np.where(z > 0, z, 0)


def test_finds_the_desk():
    t = truth()
    got = d.see(*scene(t), K, CAM)
    assert len(got) >= 4, sorted(got)
    for i, p in got.items():
        assert np.linalg.norm(p - (t @ np.r_[d.points(GRID)[i], 1])[:3]) < 0.004, i
    fit, err = d.solve({i: [p] for i, p in got.items()}, GRID, 0.012)
    corner = np.array([0.45, 0.45, 0.0, 1])
    assert np.linalg.norm((fit - t) @ corner) < 0.012 and max(err.values()) < 0.005


def test_refuses_bad_measurements():
    t, at = truth(), d.points(GRID)
    good = {i: [(t @ np.r_[p, 1])[:3]] for i, p in at.items()}
    d.solve(good, GRID, 0.012)
    with pytest.raises(ValueError, match="4개"):
        d.solve({i: good[i] for i in (1, 2, 4)}, GRID, 0.012)
    with pytest.raises(ValueError, match="점 간격"):
        d.solve({**good, 5: [good[5][0] + [0.04, 0, 0]]}, GRID, 0.012)       # 잘못 붙임
    with pytest.raises(ValueError, match="점 간격"):
        d.solve(good, (60, 30), 0.012)                                       # 간격을 잘못 적음
    with pytest.raises(ValueError, match="점 간격"):
        d.solve({**good, 1: good[2], 2: good[1]}, GRID, 0.012)               # 번호를 바꿔 붙임
    with pytest.raises(ValueError, match="한 줄"):
        d.solve({i: good[i] for i in (1, 2, 3)}, GRID, 0.012, least=3)


def test_sheet_has_nine_markers():
    data = d.png(d.sheet())
    assert b"pHYs" in data[:60]
    page = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    corners, ids, _ = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(d.DICT)).detectMarkers(page)
    assert np.ptp(corners[0][0][:, 0]) / d.DPI * 25.4 == pytest.approx(d.MARKER_MM, abs=0.5)
    assert sorted(ids.ravel()) == list(range(1, 10))
