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
    assert np.linalg.norm(tip - [735, -40, 65.0]) < 5.0
    assert cup_side.why_not(legs, c, m) == ""


def test_a_cup_too_close_to_the_robot_is_refused_by_the_third_joint():
    assert "3번" in cup_side.why_not(*cup_side.plan([550.0, 0.0]))


@pytest.mark.parametrize("xy", [[600.0, -77.0], [600.0, 100.0], [650.0, 0.0]])
def test_the_side_grasp_reaches_down_to_600mm(xy):
    """3번 140도, 5번 -90도 (사용자 결정 2026-12-26). 잡아서 건네는 곳까지 길 전체."""
    assert cup_side.why_not(*cup_side.plan(xy, give=True)) == ""


@pytest.mark.parametrize("xy", [None, [720.0, 0.0], [740.0, 0.0], [720.0, 77.0]])
def test_a_standing_cup_can_be_carried_upright_to_the_person(xy):
    legs, c, m = cup_side.plan(xy, give=True)
    assert cup_side.why_not(legs, c, m) == ""
    for q in legs["carry"]:                                     # 가는 내내 손가락은 수평, 컵은 선 채
        r = joint_path.frame(q, m["links"])[1]
        assert abs(r[2, 2] - joint_path.frame(legs["lift"][-1], m["links"])[1][2, 2]) < 0.02     # 숙인 각이 그대로
    assert np.linalg.norm(joint_path.pose(legs["carry"][-1], m["links"])[0] * 1000 - c["give"]["xyz"]) < 5.0


def test_the_standing_cup_is_held_out_and_opened_after_the_person_has_it():
    legs, c, m = cup_side.plan(give=True)
    log, asked = [], []

    class Bot:
        def __init__(self):
            self.hand = Hand(0.072)
            self.hand.open = lambda: log.append("open")
            self.at = None

        def home(self, j):
            log.append("home")

        def line(self, xyz, abc, vel):
            self.at = xyz
            log.append(("line", round(xyz[1]), round(xyz[2])))

        def tcp(self):
            return [c["pose"][0], c["pose"][1], c["pose"][2] + c["above"]]

    cup_side.run(Bot(), legs, c, m, lambda msg, always=False, hand=False: asked.append((always, hand, len(log))))
    at = log.index(("line", -250, 250))
    assert log[at + 1] == "open" and log[-1] == "home"
    assert [a for a in asked if a[1]] == [(True, True, at + 1)]


def test_turning_the_wrist_is_a_turn_about_the_vertical_only():
    abc, t = [178.03, -90.83, -89.53], math.radians(-40)
    rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    out = cup_side.turned(abc, -40)
    assert np.allclose(cup_side.pick.zyz(out), rz @ cup_side.pick.zyz(abc)) and out[1:] == abc[1:]


def test_the_cup_is_gripped_with_10_newton():
    legs, c, m = cup_side.plan()
    hand = Hand(0.0)
    hand.g = {"force_n": 20}

    class Bot:
        def __init__(self):
            self.hand = hand

        def home(self, j):
            pass

        def line(self, xyz, abc, vel):
            pass

        def tcp(self):
            return [c["pose"][0], c["pose"][1], c["pose"][2] + c["above"]]

    with pytest.raises(SystemExit):
        cup_side.run(Bot(), legs, c, m, lambda msg, **_: None)
    assert hand.g["force_n"] == 10


TUMBLER_SIZE = {"z": 85.0, "above": 146.0, "radius": 37.5, "height": 190.0, "hold": [45.0, 80.0], "force_n": 20}


def test_a_measured_size_changes_only_the_grasp_and_the_thing_not_the_safety_limits():
    _, c, m = cup_side.plan([650.0, 0.0])
    legs, t, mt = cup_side.plan([650.0, 0.0], give=True, size=TUMBLER_SIZE)
    assert cup_side.why_not(legs, t, mt) == ""
    assert t["pose"][2] == 85.0 and t["cup"] == {"radius": 37.5, "height": 190.0}
    assert {k: t[k] for k in ("floor", "tip_min", "gap", "tilt", "joint_min", "joint_max", "arm_radius")} == \
           {k: c[k] for k in ("floor", "tip_min", "gap", "tilt", "joint_min", "joint_max", "arm_radius")}
    assert mt["limits"] == m["limits"]


def test_without_a_size_the_cup_is_as_before():
    _, c, _ = cup_side.plan()
    assert c["cup"] == {"radius": 39.0, "height": 94.0} and c["pose"][2] == 65.0 and c["force_n"] == 10 and c["above"] == 80.0


def test_a_tumbler_as_wide_as_the_fingers_is_refused():
    assert cup_side.why_not(*cup_side.plan([650.0, 0.0], size=dict(TUMBLER_SIZE, radius=45.0))) != ""
