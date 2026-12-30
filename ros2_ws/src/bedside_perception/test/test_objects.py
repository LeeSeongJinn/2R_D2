"""물건 네 가지의 위치·크기 재기. 정답을 아는 가짜 장면(깊이와 마스크)으로 확인한다. 장비 없음."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
from bedside_core.config import config_path, load_config
from bedside_perception.locate import NotGraspable
from bedside_perception.objects import locate, outline

ROOT = Path(__file__).resolve().parents[4]
CFG = load_config(config_path(ROOT, "perception.yaml"))["objects"]
K = np.array([[603.0, 0, 423.0], [0, 603.0, 247.0], [0, 0, 1]])
SHAPE = (480, 848)
PLANE = (-0.015, 0.013, 0.003)      # 실제 사진처럼 조금 기울어 보이는 테이블
CUP, STAND = CFG["sizes"]["cup"]["true_height"], CFG["sizes"]["bottle"]["standing"]["true_height"]


def camera():
    """촬영 자세처럼 비스듬히(아래로 약 51도) 본다."""
    z = np.array([0.62, 0.0, -0.785])
    z /= np.linalg.norm(z)
    x = np.array([0.0, -1.0, 0.0])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([x, np.cross(z, x), z]), (-0.03, 0.0, 0.69)
    return T


T = camera()


def rays():
    v, u = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(SHAPE)], -1) @ T[:3, :3].T


def ground(x, y):
    return PLANE[0] * x + PLANE[1] * y + PLANE[2]


def solid(inside, height, d):
    """바닥 모양 inside(x, y)를 높이만큼 세운 물건까지의 거리. 2mm 층으로 쌓아 본다. 안 맞으면 inf."""
    best, o = np.full(SHAPE, np.inf), T[:3, 3]
    for h in np.arange(0, height + 1e-6, 0.002):
        t = (PLANE[0] * o[0] + PLANE[1] * o[1] + PLANE[2] + h - o[2]) / (d[..., 2] - PLANE[0] * d[..., 0] - PLANE[1] * d[..., 1])
        p = o + d * t[..., None]
        best = np.where(inside(p[..., 0], p[..., 1], h), np.minimum(best, t), best)
    return best


def disc(x, y, r):
    return lambda px, py, h: np.hypot(px - x, py - y) < (r(h) if callable(r) else r)


def rect(x, y, a, b, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return lambda px, py, h: (np.abs((px - x) * c + (py - y) * s) < a / 2) & (np.abs(-(px - x) * s + (py - y) * c) < b / 2)


def scene(*things):
    """[(이름, 모양, 높이)] → 깊이(m, 잡음 1mm)와 검출. 앞에 있는 것이 뒤를 가린다."""
    d = rays()
    o = T[:3, 3]
    table = (ground(o[0], o[1]) - o[2]) / (d[..., 2] - PLANE[0] * d[..., 0] - PLANE[1] * d[..., 1])
    layers = np.stack([table] + [solid(f, h, d) for _, f, h in things])
    who, depth = layers.argmin(0), layers.min(0)
    dets = [(n, 0.95 - 0.01 * i, who == i + 1) for i, (n, _, _) in enumerate(things)]
    return depth + np.random.default_rng(0).normal(0, 0.001, SHAPE), dets


def turn(a, b, period=np.pi):
    return abs((a - b + period / 2) % period - period / 2)


def one(*things):
    depth, dets = scene(*things)
    found, skipped = locate(dets, depth, K, T, CFG)
    assert not skipped, skipped
    return found


@pytest.mark.parametrize("x,y", [(0.35, 0.10), (0.55, -0.12), (0.68, 0.0)])
def test_cup(x, y):
    f, = one(("cup", disc(x, y, lambda h: 0.030 + 0.0095 * h / CUP), CUP))      # 위가 넓은 컵
    assert np.hypot(f.x - x, f.y - y) < 0.004
    assert abs(f.length - 0.079) < 0.004 and abs(f.top_z - (ground(x, y) + CUP)) < 0.003


@pytest.mark.parametrize("x,y", [(0.35, 0.10), (0.60, -0.10)])
def test_standing_bottle_is_measured_at_the_cap(x, y):
    f, = one(("bottle", lambda px, py, h: disc(x, y, 0.0275)(px, py, h) if h > 0.165 else rect(x, y, 0.062, 0.062, 0.4)(px, py, h), STAND))
    assert f.posture == "standing" and np.hypot(f.x - x, f.y - y) < 0.005 and abs(f.height - STAND) < 0.005


@pytest.mark.parametrize("yaw", [0.0, 0.6, 1.5, 2.6])
def test_lying_bottle(yaw):
    f, = one(("bottle", rect(0.50, 0.05, 0.198, 0.062, yaw), 0.062))
    assert f.posture == "lying" and np.hypot(f.x - 0.50, f.y - 0.05) < 0.006
    assert turn(f.yaw, yaw) < np.radians(4) and abs(f.length - 0.198) < 0.010 and abs(f.width - 0.062) < 0.010


@pytest.mark.parametrize("yaw", [0.1, 0.8])
def test_tissue_box_ignores_the_paper(yaw):
    box, paper = rect(0.45, -0.05, 0.116, 0.112, yaw), rect(0.45, -0.05, 0.030, 0.010, 0.3)
    depth, (det, _) = scene(("tissue_box", box, 0.116), ("tissue_box", paper, 0.160))
    whole = scene(("tissue_box", box, 0.116))[1][0][2]
    (f,), skipped = locate([(det[0], det[1], whole)], depth, K, T, CFG)
    assert not skipped and np.hypot(f.x - 0.45, f.y + 0.05) < 0.005 and abs(f.height - 0.116) < 0.004
    assert turn(f.yaw, yaw, np.pi / 2) < np.radians(5)


@pytest.mark.parametrize("yaw", [0.2, 1.2, 2.2])
def test_charger(yaw):
    f, = one(("charger", rect(0.45, 0.10, 0.072, 0.040, yaw), 0.026))
    assert np.hypot(f.x - 0.45, f.y - 0.10) < 0.005 and turn(f.yaw, yaw) < np.radians(6) and abs(f.height - 0.026) < 0.006


def test_objects_near_each_other():
    found = one(("cup", disc(0.55, 0.10, 0.039), CUP), ("tissue_box", rect(0.42, -0.06, 0.112, 0.108, 0.2), 0.116),
                ("charger", rect(0.35, 0.12, 0.072, 0.040, 1.0), 0.026))
    assert sorted(f.label for f in found) == ["charger", "cup", "tissue_box"]
    cup = next(f for f in found if f.label == "cup")
    assert np.hypot(cup.x - 0.55, cup.y - 0.10) < 0.005


@pytest.mark.parametrize("thing,why", [
    (("cup", disc(0.5, 0.0, 0.055), CUP), "긴 쪽"),                              # 너무 굵다
    (("cup", disc(0.5, 0.0, 0.039), 0.150), "높이"),                             # 다른 물건 위이거나 다른 물건
    (("bottle", rect(0.5, 0.0, 0.300, 0.080, 0.5), 0.070), "긴 쪽|짧은 쪽"),      # 팔처럼 길다
    (("charger", rect(0.45, 0.0, 0.072, 0.040, 0.3), 0.140), "높이"),
    (("bottle", rect(0.20, 0.0, 0.400, 0.070, 0.0), 0.062), "화면 끝")])
def test_wrong_things_are_refused_with_a_reason(thing, why):
    depth, dets = scene(thing)
    found, skipped = locate(dets, depth, K, T, CFG)
    assert not found and len(skipped) == 1
    import re
    assert re.search(why, skipped[0][2]), skipped


def test_low_score_and_double_detection():
    depth, ((_, _, m),) = scene(("cup", disc(0.5, 0.0, 0.039), CUP))
    found, skipped = locate([("cup", 0.9, m), ("bottle", 0.8, m), ("cup", CFG["min_conf"] - 0.01, m)], depth, K, T, CFG)
    assert [f.label for f in found] == ["cup"] and "같은 자리" in skipped[0][2] and len(skipped) == 1


def test_missing_depth_and_missing_table_are_refused():
    depth, dets = scene(("cup", disc(0.5, 0.0, 0.039), CUP))
    found, skipped = locate(dets, np.where(dets[0][2], 0, depth), K, T, CFG)
    assert not found and "거리값" in skipped[0][2]
    with pytest.raises(NotGraspable, match="테이블"):
        locate(dets, np.zeros(SHAPE), K, T, CFG)


def test_wrong_camera_pose_is_refused():
    depth, dets = scene(("cup", disc(0.5, 0.0, 0.039), CUP))
    a = np.radians(5)
    bad = T.copy()
    bad[:3, :3] = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ T[:3, :3]
    with pytest.raises(NotGraspable, match="테이블"):
        locate(dets, depth, K, bad, CFG)


def test_outline_lands_on_the_mask():
    depth, dets = scene(("tissue_box", rect(0.45, 0.0, 0.112, 0.108, 0.5), 0.116))
    (f,), _ = locate(dets, depth, K, T, CFG)
    uv = np.vstack(outline(f, K, T))
    ys, xs = np.nonzero(dets[0][2])
    assert np.abs([uv[:, 0].min() - xs.min(), uv[:, 0].max() - xs.max(), uv[:, 1].min() - ys.min(), uv[:, 1].max() - ys.max()]).max() < 6


# ── 누운 컵 ──
def cup_scene(pose, x, y, yaw):
    """cup_pose의 모양으로 만든 장면. 가장자리의 깊이는 실물처럼 뒤와 섞는다."""
    import cv2
    from bedside_perception import cup_pose
    size, d, o = CFG["sizes"]["cup"]["shape"], rays(), T[:3, 3]
    table = (ground(o[0], o[1]) - o[2]) / (d[..., 2] - PLANE[0] * d[..., 0] - PLANE[1] * d[..., 1])
    far = cup_pose.reach(pose, (x, y, yaw), PLANE, size, o, d.reshape(-1, 3)).reshape(SHAPE)
    m = ~np.isnan(far)
    depth = cv2.GaussianBlur(np.where(m, far, table), (0, 0), 2)
    return depth + np.random.default_rng(0).normal(0, 0.002, SHAPE), m


@pytest.mark.parametrize("yaw", np.arange(0, 6.2, 0.7).round(1).tolist())
@pytest.mark.parametrize("x,y", [(0.42, 0.12), (0.55, -0.10)])
def test_a_lying_cup_is_told_from_a_standing_one(x, y, yaw):
    depth, m = cup_scene("lying", x, y, yaw)
    (f,), skipped = locate([("cup", 0.9, m)], depth, K, T, CFG)
    assert not skipped and f.posture == "lying" and np.hypot(f.x - x, f.y - y) < 0.008 and turn(f.yaw, yaw) < 0.15
    assert f.top_z - ground(x, y) == pytest.approx(0.078, abs=0.006)


@pytest.mark.parametrize("x,y", [(0.40, 0.10), (0.50, 0.0), (0.60, -0.12), (0.63, 0.10)])
def test_a_standing_cup_is_not_called_lying(x, y):
    depth, m = cup_scene("standing", x, y, 0.0)
    (f,), skipped = locate([("cup", 0.9, m)], depth, K, T, CFG)
    assert not skipped and f.posture == "standing" and np.hypot(f.x - x, f.y - y) < 0.008


def test_a_half_hidden_cup_is_refused():
    depth, m = cup_scene("lying", 0.5, 0.0, 1.0)
    v = np.nonzero(m)[0]
    m[: int(np.median(v))] = False                        # 위 절반이 다른 물건에 가렸다
    found, skipped = locate([("cup", 0.9, m)], depth, K, T, CFG)
    assert not found and skipped


@pytest.mark.parametrize("top,pose", [(0.086, "standing"), (0.070, "lying"), (0.058, "lying")])
def test_height_settles_what_wild_depth_at_the_mouth_confuses(monkeypatch, top, pose):
    """실물 2026-12-27: 세운 컵(위 끝 86mm)의 깊이가 튀어 누웠다고 했다. 진짜 누운 컵의 위 끝은 58~74mm."""
    from bedside_perception import cup_pose
    monkeypatch.setattr(cup_pose, "compare", lambda *a: {"standing": (0.983, 0.0140, 0.65, 0.02, 0.0), "lying": (0.947, 0.0068, 0.66, 0.02, 0.1)})
    c = CFG["sizes"]["cup"]
    assert cup_pose.decide(None, None, None, None, None, c["shape"], None, c["posture"])[0] == "lying"
    assert (cup_pose.decide(None, None, None, None, None, c["shape"], None, c["posture"], top)[0] or "standing") == pose


# ── 세운 컵의 높이 (실물 2026-12-29: 안쪽이 번들거리는 컵이 35mm로 재져 건네지 못했다) ──
def shiny_cup(keep):
    """안쪽 벽의 깊이가 바닥 가까이로 낮게 재지고, 테두리는 keep만큼만 제 높이로 남은 세운 컵."""
    depth, m = cup_scene("standing", 0.52, -0.12, 0.0)
    d, o = rays(), T[:3, 3]
    h = (o + d * depth[..., None])[..., 2] - ground(0.52, -0.12)
    low = (ground(0.52, -0.12) + 0.030 - o[2]) / d[..., 2]
    high = m & (h > 0.075)
    cut = np.quantile(np.nonzero(high)[1], keep)
    return np.where(m & ~(high & (np.mgrid[0:SHAPE[0], 0:SHAPE[1]][1] < cut)), low, depth), m


def test_a_shiny_cup_is_measured_by_its_rim():
    from bedside_perception import objects
    depth, m = shiny_cup(0.35)
    h = (T[:3, 3] + rays() * depth[..., None])[..., 2][m] - ground(0.52, -0.12)
    assert np.percentile(h, 90) < 0.068 < np.percentile(h, 98)                       # 이 시험이 그 상황인지
    cfg = {**CFG, "sizes": {**CFG["sizes"], "cup": {k: v for k, v in CFG["sizes"]["cup"].items() if k != "lying"}}}
    (f,), skipped = locate([("cup", 0.9, m)], depth, K, T, cfg)
    assert not skipped and f.posture == "standing" and np.hypot(f.x - 0.52, f.y + 0.12) < 0.008


@pytest.mark.parametrize("height", [0.035, 0.055, 0.125])
def test_a_thing_of_another_height_is_still_not_a_cup(height):
    depth, dets = scene(("cup", disc(0.5, 0.0, 0.039), height))
    found, skipped = locate(dets, depth, K, T, CFG)
    assert not found and skipped


@pytest.mark.parametrize("yaw", np.arange(0, 6.2, 0.7).round(1).tolist())
@pytest.mark.parametrize("x,y", [(0.42, 0.12), (0.55, -0.10)])
def test_without_the_lying_rule_a_fallen_cup_is_refused(x, y, yaw):
    """통합 프로그램은 컵을 늘 세워진 것으로 본다 (stations.py). 넘어진 컵을 세운 컵으로 알고 잡으러 가면 안 된다."""
    cfg = {**CFG, "sizes": {**CFG["sizes"], "cup": {k: v for k, v in CFG["sizes"]["cup"].items() if k != "lying"}}}
    depth, m = cup_scene("lying", x, y, yaw)
    found, skipped = locate([("cup", 0.9, m)], depth, K, T, cfg)
    assert not found and skipped
