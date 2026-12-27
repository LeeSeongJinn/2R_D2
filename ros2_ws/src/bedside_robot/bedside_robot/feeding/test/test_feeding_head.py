"""머리가 움직였는지 (계산만)."""
import numpy as np
import pytest

from bedside_gaze.people import spread
from bedside_robot.feeding.head import HeadWatch, split

MOUTH = np.array([0.72, -0.70, 0.44])
CAM = np.array([0.72 - 1.5, -0.70 - 1.0, 1.0])          # 옆에서 보는 고정 카메라


def seen(head):
    """그 카메라가 내는 점들 (사람 감시가 쓰는 함수 그대로)."""
    return list(CAM + spread([np.asarray(head) - CAM], 0.25))


HEAD = MOUTH + [0.05, -0.08, 0.05]


def watch():
    w = HeadWatch(0.05)
    assert w.start(seen(HEAD), MOUTH) == ""
    return w


@pytest.mark.parametrize("d, moved", [([0, 0, 0.03], False), ([0, 0, 0.06], True), ([0.05, -0.05, 0], True), ([0.02, 0, 0], False)])
def test_limit(d, moved):
    assert bool(watch().moved(seen(HEAD + d))) is moved


def test_losing_the_head_counts_as_moved():
    assert watch().moved([]) and HeadWatch(0.05).moved(seen(HEAD))


def test_other_people_are_ignored():
    far = seen(HEAD + [0.9, 0.5, 0.0])
    assert len(split([*far, *seen(HEAD)])) == 2
    w = HeadWatch(0.05)
    assert w.start([*far, *seen(HEAD)], MOUTH) == "" and w.moved([*seen(HEAD), *far]) == ""


def test_cameras_that_disagree_or_see_nobody():
    assert "고정 카메라" in HeadWatch(0.05).start([], MOUTH)
    assert "다시 재" in HeadWatch(0.05).start(seen(HEAD + [0, 0, 0.5]), MOUTH)
    assert HeadWatch(0.05).start([[np.nan, 0, 0]], MOUTH)
