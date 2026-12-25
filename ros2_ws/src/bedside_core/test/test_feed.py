import pytest

from bedside_core.safety import feed

MOUTH = (1.02, 0.0, 0.37)     # 사람은 +x 쪽에 있고 로봇은 -x 쪽에서 다가간다


def test_stop_point_keeps_the_stick_tip_d_before_the_mouth():
    tcp = feed.stop_point(MOUTH, gap=0.15, stick=0.12)
    assert tcp == pytest.approx((0.75, 0.0, 0.37))


def test_path_that_keeps_the_gap_is_allowed():
    assert feed.check_tip([(0.6, 0.0, 0.37), (0.75, 0.0, 0.37)], 0.12, MOUTH, 0.14)[0]


def test_path_that_brings_the_tip_too_close_is_refused():
    assert not feed.check_tip([(0.6, 0.0, 0.37), (0.80, 0.0, 0.37)], 0.12, MOUTH, 0.14)[0]


def test_segment_passing_the_mouth_is_refused_even_if_both_ends_are_far():
    path = [(0.9, -0.5, 0.37), (0.9, 0.5, 0.37)]
    assert not feed.check_tip(path, 0.12, MOUTH, 0.14)[0]


@pytest.mark.parametrize("bad", [None, (float("nan"), 0, 0)])
def test_unknown_mouth_is_refused(bad):
    assert not feed.check_tip([(0.6, 0.0, 0.37)], 0.12, bad, 0.14)[0]


def test_head_moved():
    assert not feed.mouth_moved(MOUTH, (1.02, 0.04, 0.37), 0.05)
    assert feed.mouth_moved(MOUTH, (1.02, 0.06, 0.37), 0.05)
    assert feed.mouth_moved(MOUTH, None, 0.05)


def test_person_on_the_right_side():
    mouth, right = (0.40, -0.70, 0.37), (0.0, -1.0, 0.0)      # 로봇 오른쪽(-y)
    tcp = feed.stop_point(mouth, 0.15, 0.12, right)
    assert tcp == pytest.approx((0.40, -0.43, 0.37))
    assert feed.check_tip([(0.40, -0.2, 0.37), tcp], 0.12, mouth, 0.14, right)[0]
    assert not feed.check_tip([(0.40, -0.48, 0.37)], 0.12, mouth, 0.14, right)[0]
