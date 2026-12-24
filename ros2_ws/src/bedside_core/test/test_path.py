import math

from bedside_core.safety import path

CFG = {"workspace": {"min": [0.15, -0.45, 0.0], "max": [0.75, 0.45, 0.5]},
       "forbidden_boxes": [{"min": [0.68, -0.45, 0.0], "max": [0.9, 0.45, 0.5]}],
       "motion": {"vel": 0.2},
       "safety": {"min_z": 0.005, "person_clearance": 0.15, "hand_radius": 0.08, "head_radius": None,
                  "body_radius": None, "stop_latency_s": 0.15, "monitor_period_s": 0.1, "object_shift": 0.03}}
A, B = (0.3, -0.2, 0.25), (0.5, 0.2, 0.25)


def test_clear_path():
    assert path.check_path([A, B], CFG)[0]


def test_middle_of_segment_in_box_is_refused():
    cfg = dict(CFG, forbidden_boxes=[{"min": [0.38, -0.02, 0.2], "max": [0.42, 0.02, 0.3]}])
    ok, why = path.check_path([A, B], cfg)
    assert not ok and "지나" in why


def test_outside_low_or_bad_points():
    for p in ((0.8, 0, 0.2), (0.3, 0, 0.001), (math.nan, 0, 0.2), (0.3, 0)):
        assert not path.check_path([A, p], CFG)[0]


def test_missing_values_refuse():
    for key in ("workspace", "forbidden_boxes", "safety"):
        assert not path.check_path([A, B], dict(CFG, **{key: None}))[0]


def test_hand_distance_includes_delay():
    # 손은 길에서 0.29. 필요한 거리 = 반경 0.08 + 여유 0.15 + 감시 주기·정지 지연 0.05 = 0.28. 1초 늦게 봤으면 0.2m 더 필요
    start, end = (0.3, 0.0, 0.2), (0.5, 0.0, 0.2)
    hand = [("hand", (0.4, 0.0, 0.49))]
    assert path.check_people([start, end], hand, CFG)[0]
    assert not path.check_people([start, end], hand, CFG, age_s=1.0)[0]


def test_unknown_size_or_position_refuses():
    assert not path.check_people([A, B], [("head", (5, 5, 5))], CFG)[0]
    assert not path.check_people([A, B], [("hand", (math.nan, 0, 0))], CFG)[0]
    assert not path.check_people(None, [("hand", (5, 5, 5))], CFG)[0]
    assert path.check_people(None, [], CFG)[0]


def test_object_moved_or_gone():
    seen = {"1": ("water", (0.5, 0.0, 0.1))}
    assert path.check_object("1", (0.5, 0.0, 0.1), seen, CFG)[0]
    assert not path.check_object("1", (0.45, 0.0, 0.1), seen, CFG)[0]
    assert not path.check_object("1", (0.5, 0.0, 0.1), {}, CFG)[0]


def test_zone_name_is_told():
    cfg = dict(CFG, forbidden_boxes=[{"name": "환자 다리", "min": [0.38, -0.02, 0.2], "max": [0.42, 0.02, 0.3]}])
    assert "환자 다리" in path.check_path([(0.4, -0.2, 0.25), (0.4, 0.2, 0.25)], cfg)[1]


def test_arm_thickness_needs_more_room():
    cfg = {"motion": {"vel": 0.0}, "safety": {"monitor_period_s": 0.1, "stop_latency_s": 0.15, "person_clearance": 0.15, "hand_radius": 0.08}}
    line, hand = [(0.0, 0.0, 0.5), (0.4, 0.0, 0.5)], [("hand", (0.2, 0.28, 0.5))]
    assert path.check_people(line, hand, cfg)[0] and not path.check_people(line, hand, cfg, thick=0.08)[0]


def test_many_people_points_are_fast():
    import time
    cfg = {"motion": {"vel": 0.1}, "safety": {"monitor_period_s": 0.1, "stop_latency_s": 0.15, "person_clearance": 0.15, "hand_radius": 0.08}}
    t = time.perf_counter()
    path.check_people([(0.01 * i, 0, 0.3) for i in range(60)], [("hand", (0.3, 2.0, 0.3))] * 400, cfg)
    assert time.perf_counter() - t < 0.05


def test_straight_up_and_sideways_segments_against_a_box():
    """곧게 내려가거나 옆으로만 가는 선은 두 축이 멈춰 있다. 상자 옆을 지나면 안 닿고, 상자를 꿰뚫으면 닿는다."""
    lo, hi = (0.4, 0.4, 0.4), (0.6, 0.6, 0.6)
    for k in range(3):
        for v, hit in ((0.5, True), (0.3, False), (0.7, False)):
            for other in range(3):
                if other == k:
                    continue
                a, b = [0.5] * 3, [0.5] * 3
                a[k], b[k], a[other], b[other] = 0.0, 1.0, v, v
                assert path.seg_hits_box(a, b, lo, hi) is hit and path.seg_hits_box(b, a, lo, hi) is hit
    assert path.seg_hits_box([0.5] * 3, [0.5] * 3, lo, hi) and not path.seg_hits_box([0.3] * 3, [0.3] * 3, lo, hi)
    assert not path.seg_hits_box([0.5, 0.5, 0.0], [0.5, 0.5, 0.3], lo, hi)          # 상자에 닿기 전에 끝난다


def test_a_point_already_inside_a_box_is_refused_as_such():
    ok, why = path.check_path([(0.7, 0, 0.2)], CFG)
    assert not ok and why.startswith("금지 구역이에요")


def test_each_missing_value_refuses_instead_of_raising():
    ws = CFG["workspace"]
    for bad in ({"workspace": {**ws, "min": None}}, {"workspace": {**ws, "max": None}}, {"safety": {**CFG["safety"], "min_z": None}}):
        assert path.check_path([A, B], {**CFG, **bad}) == (False, "설정값이 없어요")
    who, s = [("hand", (0.4, 0.0, 0.9))], CFG["safety"]
    assert path.check_people([A, B], who, CFG)[0]
    for bad in ({"motion": None}, {"motion": {"vel": None}}, {"safety": None}, *({"safety": {**s, k: None}} for k in ("person_clearance", "monitor_period_s", "stop_latency_s"))):
        assert path.check_people([A, B], who, {**CFG, **bad}) == (False, "설정값이 없어요")
    for bad in ({"safety": None}, {"safety": {**s, "object_shift": None}}):
        assert path.check_object("1", (0.4, 0, 0), {"1": ("cup", (0.4, 0, 0))}, {**CFG, **bad}) == (False, "설정값이 없어요")


def test_values_that_are_not_numbers_refuse():
    who = [("hand", (0.4, 0.0, 0.9))]
    assert not path.check_people([A, (math.nan, 0, 0)], who, CFG)[0] and not path.check_people([A, B], [("hand", (math.nan, 0, 0))], CFG)[0]
    assert not path.check_object("1", (0.4, 0, 0), {"1": ("cup", (0.4, 0, math.nan))}, CFG)[0]
