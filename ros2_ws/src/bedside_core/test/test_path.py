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
