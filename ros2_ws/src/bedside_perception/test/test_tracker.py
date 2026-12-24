"""프레임 사이에서 같은 물건에 같은 id를 준다."""
from bedside_perception.tracker import Tracker


def tracker():
    return Tracker(match_m=0.03, forget_s=5.0)


def test_small_move_keeps_the_id():
    t = tracker()
    assert t.assign([("cup", 0.4, 0.0)], 0.0) == ["1"]
    assert t.assign([("cup", 0.41, 0.0)], 0.5) == ["1"]


def test_big_move_is_a_new_thing():
    t = tracker()
    t.assign([("cup", 0.4, 0.0)], 0.0)
    assert t.assign([("cup", 0.5, 0.0)], 0.5) == ["2"]


def test_two_close_things_get_different_ids():
    t = tracker()
    assert t.assign([("cup", 0.40, 0.0), ("cup", 0.42, 0.0)], 0.0) == ["1", "2"]
    # 순서가 바뀌어도 가까운 짝을 따라간다
    assert t.assign([("cup", 0.42, 0.0), ("cup", 0.40, 0.0)], 0.5) == ["2", "1"]


def test_closest_pair_is_matched_first():
    t = tracker()
    t.assign([("cup", 0.40, 0.0)], 0.0)
    assert t.assign([("cup", 0.425, 0.0), ("cup", 0.405, 0.0)], 0.5) == ["2", "1"]


def test_other_label_gets_another_id():
    t = tracker()
    t.assign([("cup", 0.4, 0.0)], 0.0)
    assert t.assign([("water", 0.4, 0.0)], 0.5) == ["2"]


def test_forgotten_thing_gets_a_new_id():
    t = tracker()
    t.assign([("cup", 0.4, 0.0)], 0.0)
    assert t.assign([("cup", 0.4, 0.0)], 5.1) == ["2"]
