"""입 위치 재기 (mouth.py). 꾸며 낸 얼굴과 깊이를 쓴다. 카메라·MediaPipe·ROS 없음."""
from pathlib import Path

import numpy as np
import pytest

from bedside_core.config import config_path, load_config
from bedside_perception import mouth

ROOT = Path(__file__).resolve().parents[4]
C = load_config(config_path(ROOT, "perception.yaml"))["mouth"]
K, SIZE = np.array([[610.0, 0, 424], [0, 610, 240], [0, 0, 1]]), (480, 848)
AT = np.array([0.02, 0.03, 0.50])                          # 카메라에서 본 입 가운데


def ring(numbers, a, b):
    """번호 → 얼굴 위의 자리 (오른쪽 x, 아래 y). 61과 78이 왼쪽 끝에서 시작해 위로 돈다."""
    t = np.pi + np.arange(len(numbers)) * 2 * np.pi / len(numbers)
    return {n: (a * np.cos(u), b * np.sin(u)) for n, u in zip(numbers, t)}


FLAT = {**ring(mouth.OUTER, 0.025, 0.012), **ring(mouth.INNER, 0.018, 0.004),
        mouth.EYES[0]: (-0.045, -0.07), mouth.EYES[1]: (0.045, -0.07), mouth.CHIN: (0.0, 0.03)}


def scene(at=AT, turn=0.0, size=1.0):
    """평평한 얼굴을 세로축으로 turn도 돌려 놓고 찍은 것 → (얼굴 점, 깊이)."""
    a = np.radians(turn)
    right, normal = np.array([np.cos(a), 0, np.sin(a)]), np.array([np.sin(a), 0, -np.cos(a)])
    px = np.zeros((478, 2))
    for n, (x, y) in FLAT.items():
        p = at + size * (x * right + np.array([0, y, 0]))
        px[n] = K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]
    v, u = np.mgrid[:SIZE[0], :SIZE[1]]
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(SIZE)], -1)
    return px, (at @ normal) / (ray @ normal)


def test_mouth_is_measured_in_the_robot_frame():
    px, d = scene()
    T = np.array([[0, 0, 1, 0.1], [-1, 0, 0, 0.2], [0, -1, 0, 0.3], [0, 0, 0, 1.0]])
    m = mouth.measure([px], d, K, T, C)
    assert np.allclose(m.point, T[:3, :3] @ AT + T[:3, 3], atol=0.002)
    assert np.allclose(m.facing, T[:3, :3] @ [0, 0, -1], atol=0.02)      # 얼굴은 카메라를 본다
    assert m.eyes == pytest.approx(0.09, abs=0.002)


def test_open_mouth_does_not_push_the_point_back():
    px, d = scene()
    inside = np.zeros(SIZE, np.uint8)
    mouth.cv2.fillPoly(inside, [px[mouth.INNER].round().astype(np.int32)], 1)
    d[inside > 0] += 0.06
    assert mouth.measure([px], d, K, np.eye(4), C).point[2] == pytest.approx(0.50, abs=0.002)


def test_turned_face_gives_its_direction():
    px, d = scene(turn=25)
    m = mouth.measure([px], d, K, np.eye(4), C)
    assert np.allclose(m.facing, [np.sin(np.radians(25)), 0, -np.cos(np.radians(25))], atol=0.02)


def refused(faces, d, why):
    with pytest.raises(mouth.NotSeen, match=why):
        mouth.measure(faces, d, K, np.eye(4), C)


def test_refuses_when_not_exactly_one_face():
    px, d = scene()
    refused([], d, "안 보여요")
    refused([px, px], d, "여러 개")


def test_refuses_a_face_at_the_edge_or_unknown_points():
    refused([scene(at=np.array([0.33, 0.03, 0.50]))[0]], scene()[1], "화면 끝")
    px, d = scene()
    px[mouth.CHIN] = np.nan
    refused([px], d, "화면 끝")


def test_refuses_bad_depth():
    px, d = scene()
    refused([px], np.zeros(SIZE), "거리값이 부족")
    refused([px], np.where(mouth.lips(px, SIZE) > 0, d, 0), "거리값이 없어요")
    half = d.copy()
    half[:, :int(px[mouth.OUTER][:, 0].mean())] -= 0.10                  # 앞을 반쯤 가린 것
    refused([px], half, "고르지 않아요")


def test_refuses_distance_and_size_that_cannot_be_a_face():
    refused(*(lambda s: ([s[0]], s[1]))(scene(at=np.array([0.0, 0.0, 1.5]), size=2.0)), "거리가 150cm")
    px, d = scene()
    refused([px], d * 1.5, "얼굴 크기")
    px, d = scene(turn=50)
    refused([px], d, "돌아가")


def at(x, facing=(0.0, 0.0, -1.0)):
    return mouth.Mouth(np.array([x, 0.0, 0.5]), np.array(facing), 0.09)


def shots(items):
    items = iter(items)

    def shot():
        got = next(items)
        if isinstance(got, str):
            raise mouth.NotSeen(got)
        return got
    return shot


def test_find_needs_frames_in_a_row():
    seen = []
    items = [at(0.9)] * (C["frames"] - 1) + ["가림"] + [at(0.1)] * C["frames"]
    assert mouth.find(shots(items), C, seen.append).point[0] == pytest.approx(0.1)
    assert len(seen) == len(items)


def test_find_waits_until_the_head_is_still():
    moving = [at(0.01 * i) for i in range(12)]
    assert mouth.find(shots(moving + [at(0.5)] * C["frames"]), C).point[0] == pytest.approx(0.5)


def test_find_gives_up_and_says_why():
    n = iter(range(10 ** 9))
    c = {**C, "timeout_s": 0.05}
    with pytest.raises(mouth.NotSeen, match="움직이고"):
        mouth.find(lambda: at(0.01 * next(n)), c)
    with pytest.raises(mouth.NotSeen, match="가림"):
        mouth.find(lambda: (_ for _ in ()).throw(mouth.NotSeen("가림")), c)
