import math

import numpy as np
import pytest

import cup_side
from bedside_core.safety import joint_path


def test_grasp_is_the_pose_that_ran_in_r_d2():
    legs, c, m = cup_side.plan()
    tip = joint_path.pose(legs["down"][-1], m["links"])[0] * 1000
    assert np.linalg.norm(tip - c["pose"][:3]) < 5.0


def test_every_leg_passes_the_cup_limits():
    legs, c, m = cup_side.plan()
    assert list(legs) == ["to_above", "down", "lift", "set_down", "leave", "home"]
    assert cup_side.why_not(legs, c, m) == ""


@pytest.mark.parametrize("key,value", [("floor", 40.0), ("gap", 20.0)])
def test_a_tighter_limit_refuses_the_path(key, value):
    legs, c, m = cup_side.plan()
    assert cup_side.why_not(legs, dict(c, **{key: value}), m) != ""


def test_a_joint_outside_the_cup_range_is_refused():
    legs, c, m = cup_side.plan()
    narrow = [math.radians(v) for v in (-75, -52, 25, -26, 35, -70)]     # 병 옆 잡기의 5번 범위
    assert "5번" in cup_side.why_not(legs, c, dict(m, limits=dict(m["limits"], joint_min=narrow)))


def test_a_forbidden_box_on_the_path_is_refused():
    legs, c, m = cup_side.plan()
    box = {"min": [0.68, -0.12, 0.0], "max": [0.76, -0.04, 0.30]}
    assert "금지" in cup_side.why_not(legs, c, dict(m, limits=dict(m["limits"], forbidden_boxes=[box])))


class Hand:
    def __init__(self, width):
        self.w = width

    def open(self):
        pass

    def close(self):
        pass

    def width(self):
        return self.w


def test_an_empty_grasp_goes_back_home():
    legs, c, m = cup_side.plan()
    moves = []

    class Bot:
        hand = Hand(0.0)

        def home(self, j):
            moves.append(("home", list(np.round(j))))

        def line(self, xyz, abc, vel):
            moves.append(("line", xyz[2]))

        def tcp(self):
            return [c["pose"][0], c["pose"][1], c["pose"][2] + c["above"]]

    with pytest.raises(SystemExit):
        cup_side.run(Bot(), legs, c, m, lambda msg: None)
    assert moves[-1] == ("home", list(np.round(cup_side.pick.HOME_J)))


def test_the_bottle_limits_are_untouched():
    side = cup_side.load_config(cup_side.config_path(cup_side.ROOT, "side.yaml"))
    assert side["side"]["floor"] == 0.050
    assert math.isclose(side["limits"]["joint_min"][4], 0.6109)


def test_the_same_pose_is_used_at_a_measured_position():
    legs, c, m = cup_side.plan([735.0, -40.0])
    tip = joint_path.pose(legs["down"][-1], m["links"])[0] * 1000
    assert np.linalg.norm(tip - [735, -40, 71.7]) < 5.0
    assert cup_side.why_not(legs, c, m) == ""


def test_a_cup_standing_on_the_bare_table_is_not_taken_from_the_side():
    with pytest.raises(SystemExit, match="받침"):
        cup_side.pick.standing_cup([{"height": 85.0, "xy": np.array([600.0, 0.0])}], 0, {}, None)


def test_a_cup_too_close_to_the_robot_is_refused_by_the_third_joint():
    assert "3번" in cup_side.why_not(*cup_side.plan([650.0, 0.0]))
