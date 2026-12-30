"""모델에 물건 자리를 같이 주는 것: 배울 때와 로봇에서 같은 숫자여야 하고, 자리를 안 배운 모델에는 전과 똑같이 보낸다."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools/act")]
import convert  # noqa: E402
import pour_trial as pt  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402

Q = [19.0, -48.0, 67.0, -22.0, 124.0, 91.0]
META = {"home_xy": [500.0, -20.0], "xy": [510.0, -25.0], "top_z": 90.0, "cup_xy": [600.0, 50.0], "cup_top_z": 88.0}


class Client:
    def __init__(self, m):
        self.m, self.sent = m, []

    def ask(self, *a):
        self.sent.append(dict(self.m))


def tasks(place: bool):
    m = {"tasks": {"cup": "c", "cup_reach": "move to the cup", "carry": "carry the bottle to the cup"}, "place": place, "tissue_z": 0.118}
    return pt.Tasks(Client(m), m["tasks"], convert._links())


def test_the_robot_sends_the_same_numbers_the_model_learned():
    at = convert.place_of(META, "reach", {})
    learned = convert.with_place(np.array([[*Q, 1.0]], np.float32), at)[0]
    t = tasks(True)
    t.at("cup").step("reach", at=at).ask(None, np.radians(Q), 0.1)
    assert learned.shape == (10,) and t.client.sent[0]["task"] == "move to the cup"
    np.testing.assert_allclose(t.client.sent[0]["toward"], learned[7:], atol=1e-4)


def test_pouring_goes_to_the_cup_and_picking_to_the_bottle():
    assert convert.place_of(META, "close", {}) == [0.5, -0.02, 0.09]
    assert convert.place_of(META, "tilt", {}) == [0.6, 0.05, 0.088]
    assert convert.place_of({"xy": [430.0, -62.6]}, "reach", {"many": {"tissue_z": 0.118}}) == [0.43, -0.0626, 0.118]


def test_the_numbers_shrink_to_zero_as_the_hand_arrives():
    tip = joint_path.frame(np.radians(Q), convert._links())[0]
    np.testing.assert_allclose(joint_path.toward(np.radians(Q), tip, convert._links()), 0, atol=1e-9)


def test_a_model_without_places_is_asked_as_before():
    t = tasks(False)
    t.at("cup").step("reach").ask(None, np.radians(Q), 0.1)
    assert "toward" not in t.client.sent[0]


def test_it_never_asks_a_place_model_without_the_place():
    with pytest.raises(ValueError):
        tasks(True).at("cup").step("reach").ask(None, np.radians(Q), 0.1)
