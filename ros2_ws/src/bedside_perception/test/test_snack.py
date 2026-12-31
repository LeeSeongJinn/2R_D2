"""접시에 세운 과자 찾기 (snack.py). 깊이 그림은 여기서 광선으로 그린다 (테이블, 접시, 세운 상자)."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from bedside_perception import snack  # noqa: E402

K = np.array([[603.0, 0, 423.0], [0, 603.0, 247.0], [0, 0, 1.0]])
SIZE = (848, 480)
PLATE = {"at": [0.50, 0.00], "radius": 0.080, "top": 0.015}
SNACK = {"width": 0.030, "thick": 0.015, "top": 0.165}
AREA = {"min": [0.40, -0.12], "max": [0.52, 0.05]}
FIND = {"area": AREA, "radius": 0.080, "height": 0.015}                  # 여기서 테이블은 z 0
C = {"edge_px": 8, "plate_area_tol": 0.35, "plate_r_tol_m": 0.015, "flat_below_m": 0.012, "rim_m": 0.005, "plate_tol_m": 0.012, "min_plate_points": 300, "rise_m": 0.03, "cell_m": 0.006, "min_points": 40,
     "top_tol_m": 0.02, "top_band_m": 0.012, "min_top_points": 20, "size_tol_m": 0.012, "size_under_m": 0.020, "ghost_z_m": 0.08, "ghost_points": 300, "sure_m": 0.006, "seen_px": 6, "other_px": 8, "skirt_m": 0.020, "edge_pct": 3, "edge_scale": 1.064,
     "frames": 3, "still_m": 0.004, "still_deg": 10, "timeout_s": 0.5}


def camera(at=(0.0, -0.03, 0.69), look=(0.50, 0.0, 0.02)) -> np.ndarray:
    """at에서 look을 보는 카메라 (홈 자세와 비슷하게 위 뒤에서)."""
    z = np.subtract(look, at) / np.linalg.norm(np.subtract(look, at))
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([x, np.cross(z, x), z]), at
    return T


def _box(o, d, b):
    """세운 상자 (x, y, yaw[도], 가로 절반,세로 절반, 아래, 위)에 닿는 거리. 안 닿으면 inf."""
    x, y, yaw, hx, hy, lo, hi = b
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    r = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    oo, dd = r @ (o - [x, y, 0]), d @ r.T
    lo3, hi3 = np.array([-hx, -hy, lo]), np.array([hx, hy, hi])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo3 - oo) / dd, (hi3 - oo) / dd
    near, far = np.nanmax(np.minimum(t1, t2), 1), np.nanmin(np.maximum(t1, t2), 1)
    return np.where((near <= far) & (near > 0), near, np.inf)


def depth(T, boxes=(), plate=PLATE, noise=0.0, seed=0) -> np.ndarray:
    u, v = np.meshgrid(np.arange(SIZE[0]) + 0.5, np.arange(SIZE[1]) + 0.5)
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    d, o = ray @ T[:3, :3].T, T[:3, 3]
    t = -o[2] / d[:, 2]                                                    # 테이블 z 0
    tp = (plate["top"] - o[2]) / d[:, 2]                                   # 접시 면
    hit = o[:2] + tp[:, None] * d[:, :2]
    t = np.where(np.linalg.norm(hit - plate["at"], axis=1) <= plate["radius"], tp, t)
    t = np.where(t > 0, t, np.inf)
    for b in boxes:
        t = np.minimum(t, _box(o, d, b))
    z = np.where(np.isfinite(t), t, 0.0)                                   # 광선의 z가 1이라 t가 곧 깊이
    z = z + np.random.default_rng(seed).normal(0, noise, z.shape) * (z > 0)
    return z.reshape(SIZE[1], SIZE[0])


def bar(dx=0.0, dy=0.0, yaw=0.0, top=SNACK["top"], w=SNACK["width"], th=SNACK["thick"]):
    return (PLATE["at"][0] + dx, PLATE["at"][1] + dy, yaw, w / 2, th / 2, PLATE["top"], top)


@pytest.mark.parametrize("dx, dy, yaw", [(0, 0, 0), (0.02, -0.03, 25), (-0.03, 0.02, -60), (0.0, 0.03, 85), (0.03, 0.0, -10)])
@pytest.mark.parametrize("noise", [0.0015, 0.004])
def test_finds_a_standing_bar(dx, dy, yaw, noise):
    T = camera()
    s = snack.measure(depth(T, [bar(dx, dy, yaw)], noise=noise), K, T, PLATE, SNACK, C)
    assert math.hypot(s.x - PLATE["at"][0] - dx, s.y - PLATE["at"][1] - dy) < 0.004
    assert min((s.yaw - yaw) % 180, (yaw - s.yaw) % 180) < 8
    assert -90 <= s.yaw < 90 and abs(s.top - SNACK["top"]) < 0.01


@pytest.mark.parametrize("boxes, plate, word", [
    ([], PLATE, "안 보여요"),                                                            # 과자가 없다
    ([bar(-0.03, -0.03), bar(0.03, 0.03, 30)], PLATE, "2개"),                           # 둘
    ([bar(top=0.115)], PLATE, "높이가 과자와"),                                          # 짧은 것 (쓰러진 것은 rise_m보다 낮아 안 보인다)
    ([bar(w=0.07, th=0.07, top=0.11)], PLATE, "높이가 과자와"),                          # 컵 같은 것
    ([bar(w=0.07, th=0.05)], PLATE, "크기가 과자와"),                                     # 높이는 같지만 굵다
    ([bar(w=0.016, th=0.015)], PLATE, "어느 쪽으로"),                                     # 꼭대기가 네모라 방향을 모른다
    ([bar()], {**PLATE, "top": 0.040}, "접시"),                                          # 접시 높이가 설정과 다르다 (보정이 틀림)
])
def test_refuses_what_is_not_one_snack(boxes, plate, word):
    T = camera()
    d = depth(T, boxes, plate={**PLATE, "top": 0.015} if plate["top"] != PLATE["top"] else PLATE, noise=0.0015)
    with pytest.raises(snack.NotSeen, match=word):
        snack.measure(d, K, T, plate, SNACK, C)


def test_plate_must_be_in_view():
    T = camera(look=(0.50, 0.45, 0.02))
    with pytest.raises(snack.NotSeen, match="화면"):
        snack.measure(depth(T, [bar()]), K, T, PLATE, SNACK, C)


def test_find_needs_frames_that_agree():
    T = camera()
    shots = iter([depth(T, [bar(yaw=y)], noise=0.0015, seed=i) for i, y in enumerate([0, 2, -1])])
    s = snack.find(lambda: snack.measure(next(shots), K, T, PLATE, SNACK, C), C)
    assert abs(s.yaw) < 5
    moving = iter([depth(T, [bar(dx=0.008 * (i % 3))], seed=i) for i in range(60)])          # 접시 위에서 8mm씩 오간다
    with pytest.raises(snack.NotSeen, match="흔들려요"):
        snack.find(lambda: snack.measure(next(moving), K, T, PLATE, SNACK, C), {**C, "timeout_s": 0.3})


def test_yaw_near_the_wrap_is_averaged():
    got = [snack.Snack(0.5, 0, y, 0.165, 0.03, 0.015) for y in (89.0, -89.0, 88.0)]
    assert abs(abs(snack.settled(got, C).yaw) - 89.3) < 1.0


@pytest.mark.parametrize("at", [(0.50, 0.00), (0.42, -0.10), (0.46, 0.04), (0.51, -0.05)])
def test_finds_the_plate_anywhere_in_its_area_then_the_snack_on_it(at):
    T, plate = camera(look=(at[0], at[1], 0.02)), {**PLATE, "at": list(at)}
    d = depth(T, [(at[0] + 0.01, at[1] - 0.01, 30, 0.025, 0.005, 0.015, 0.060)], plate=plate, noise=0.003)
    s = snack.look(d, K, T, FIND, {**SNACK, "width": 0.050, "thick": 0.010, "length": 0.045}, C)
    assert math.hypot(s.plate.x - at[0], s.plate.y - at[1]) < 0.006 and abs(s.plate.top - 0.015) < 0.004 and abs(s.plate.table) < 0.004
    assert math.hypot(s.x - at[0] - 0.01, s.y - at[1] + 0.01) < 0.004 and min((s.yaw - 30) % 180, (30 - s.yaw) % 180) < 8


@pytest.mark.parametrize("plate, word", [
    ({**PLATE, "at": [0.50, 0.12]}, "둘 수 있는 곳 밖"),                   # 구역 밖 (로봇 왼쪽으로 12cm)
    ({**PLATE, "radius": 0.050}, "평평한 면이 없어요|크기가 설정과"),       # 작은 접시
    ({**PLATE, "radius": 0.0}, "접시가 안 보여요|평평한 면이 없어요"),       # 접시 없음
])
def test_refuses_a_plate_that_is_not_the_one(plate, word):
    T = camera(look=(0.50, 0.03, 0.02))
    d = depth(T, [bar()] if plate["radius"] else [], plate=plate, noise=0.002)
    with pytest.raises(snack.NotSeen, match=word):
        snack.look(d, K, T, FIND, {**SNACK, "length": SNACK["top"] - PLATE["top"]}, C)



FLAT = {"area": AREA, "radius": 0.090, "height": 0.004}                     # 지름 18cm, 거의 납작 (사용자 2026-12-28)
REAL = {**SNACK, "width": 0.050, "thick": 0.010, "length": 0.045}


@pytest.mark.parametrize("at, yaw", [((0.46, -0.03), 30), ((0.41, -0.11), -60), ((0.51, 0.04), 85)])
def test_a_flat_plate_is_not_looked_for_but_the_snack_on_it_is_found(at, yaw):
    """접시가 4mm면 깊이로 테이블과 구별되지 않는다. 구역 안에서 솟은 과자를 바로 찾는다."""
    T, plate = camera(look=(0.46, -0.035, 0.0)), {**PLATE, "at": [at[0] + 0.02, at[1]], "radius": 0.09, "top": 0.004}
    d = depth(T, [(at[0], at[1], yaw, 0.025, 0.005, 0.004, 0.049)], plate=plate, noise=0.003)
    s = snack.look(d, K, T, FLAT, REAL, C)
    assert math.hypot(s.x - at[0], s.y - at[1]) < 0.004 and min((s.yaw - yaw) % 180, (yaw - s.yaw) % 180) < 8
    assert abs(s.plate.table) < 0.004 and abs(s.plate.top - 0.004) < 0.004 and (s.plate.x, s.plate.y) == (s.x, s.y)


@pytest.mark.parametrize("boxes, word", [
    ([(0.50, 0.10, 0, 0.025, 0.005, 0.004, 0.049)], "둘 수 있는 곳 밖|안 보여요"),                    # 구역 밖 (왼쪽 10cm)
    ([(0.44, -0.08, 0, 0.025, 0.005, 0.004, 0.049), (0.50, 0.02, 40, 0.025, 0.005, 0.004, 0.049)], "2개"),
    ([(0.46, -0.03, 0, 0.04, 0.04, 0.0, 0.10)], "높이가 과자와"),                                      # 컵 같은 것
    ([], "안 보여요"),
])
def test_a_flat_plate_refuses_what_is_not_one_snack(boxes, word):
    T = camera(look=(0.46, -0.035, 0.0))
    d = depth(T, boxes, plate={**PLATE, "at": [0.46, -0.03], "radius": 0.09, "top": 0.004}, noise=0.003)
    with pytest.raises(snack.NotSeen, match=word):
        snack.look(d, K, T, FLAT, REAL, C)


def _flat_scene(*more, w=0.050):
    T = camera(look=(0.46, -0.035, 0.0))
    plate = {**PLATE, "at": [0.46, -0.03], "radius": 0.09, "top": 0.004}
    return T, depth(T, [(0.44, -0.01, 5, w / 2, 0.005, 0.004, 0.049), *more], plate=plate, noise=0.0015)


def test_a_few_ghost_points_in_the_air_are_ignored():
    """실물 D435: 과자 위 15cm쯤에 점 수십~180개가 떠서 "2개예요"·"높이가 달라요"로 거부됐다 (2026-12-28)."""
    T, d = _flat_scene((0.41, -0.06, 0, 0.005, 0.005, 0.150, 0.155))
    p = snack.cloud(d, K, T)
    assert C["min_points"] <= (p[:, 2] > 0.10).sum() < C["ghost_points"]
    s = snack.look(d, K, T, FLAT, REAL, C)
    assert math.hypot(s.x - 0.44, s.y + 0.01) < 0.004


def test_a_hand_over_the_plate_is_still_refused():
    T, d = _flat_scene((0.41, -0.06, 0, 0.03, 0.03, 0.150, 0.170))
    with pytest.raises(snack.NotSeen):
        snack.look(d, K, T, FLAT, REAL, C)


def test_a_snack_that_looks_narrow_is_found_but_not_a_much_narrower_one():
    T, d = _flat_scene(w=0.036)
    assert snack.look(d, K, T, FLAT, REAL, C).long < 0.050 - 0.012
    T, d = _flat_scene(w=0.024)
    with pytest.raises(snack.NotSeen, match="크기가 과자와"):
        snack.look(d, K, T, FLAT, REAL, C)


BOX, CUP, HAND = (0.38, 0.03, 0, 0.06, 0.05, 0.0, 0.118), (0.53, -0.17, 0, 0.035, 0.035, 0.0, 0.10), (0.50, -0.10, 0, 0.03, 0.03, 0.05, 0.07)


def _pointed(snack_at, known=(), unknown=(), told=True):
    """그린 장면과, 모델이 주었을 윤곽들. known: 모델이 아는 물건, unknown: 모르는 것."""
    T, plate = camera(look=(0.46, -0.035, 0.0)), {**PLATE, "at": list(snack_at), "radius": 0.09, "top": 0.004}
    bar_ = (*snack_at, 5, 0.025, 0.005, 0.004, 0.049)
    draw = lambda *b: depth(T, b, plate=plate)  # noqa: E731
    full, bare = draw(bar_, *known, *unknown), draw()
    masks = lambda b: np.abs(draw(b) - bare) > 1e-6  # noqa: E731
    return snack.look(full, K, T, FLAT, REAL, C, ([masks(bar_)] if told else [], [masks(b) for b in known]))


def test_the_model_points_at_the_snack_among_other_things():
    """실물 2026-12-31: 물통, 휴지 갑, 컵의 가장자리를 세어 "선 것이 3개예요"라고 했다. 과자는 하나였다."""
    s = _pointed((0.47, -0.06), known=(BOX, CUP))
    assert math.hypot(s.x - 0.47, s.y + 0.06) < 0.004


def test_an_unknown_thing_near_the_snack_or_no_snack_is_refused():
    with pytest.raises(snack.NotSeen, match="모르는 것"):
        _pointed((0.47, -0.03), known=(CUP,), unknown=(HAND,))
    with pytest.raises(snack.NotSeen, match="과자가 안 보여요"):
        _pointed((0.47, -0.03), known=(BOX, CUP), told=False)


def test_a_plate_too_far_is_told_where_it_is():
    with pytest.raises(snack.NotSeen, match="앞 58, 오른쪽 1cm"):
        _pointed((0.58, -0.01), known=(CUP,))


def test_depth_smeared_off_the_snack_is_the_snack_but_a_hand_touching_it_is_not():
    """2026-12-31 사용자: 다른 물건과 가까운지는 과자만 보고. 과자 옆 1.5cm까지 번진 깊이는 과자, 거기서 이어진 손은 모르는 것."""
    smear, hand = (0.47, -0.041, 5, 0.020, 0.004, 0.004, 0.045), (0.47, 0.0, 0, 0.03, 0.045, 0.0, 0.06)
    s = _pointed((0.47, -0.06), unknown=(smear,))
    assert math.hypot(s.x - 0.47, s.y + 0.06) < 0.006
    with pytest.raises(snack.NotSeen, match="모르는 것"):
        _pointed((0.47, -0.06), unknown=(hand,))
