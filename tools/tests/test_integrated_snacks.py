"""과자를 다른 물건 옆에서도 과자로 보는지 (tools/integrated/snacks.py). 그린 깊이만 쓴다."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools/act"), str(ROOT / "tools/grasp"), str(ROOT / "ros2_ws/src/bedside_perception/test")]
import test_snack as draw  # noqa: E402
import spot as sp  # noqa: E402
from eyes import Seen  # noqa: E402
from integrated import snacks  # noqa: E402
from integrated.stations import Station  # noqa: E402

T, K4 = draw.camera(), (603.0, 603.0, 423.0, 247.0)
DISH = {"at": [0.47, -0.06], "radius": 0.090, "top": 0.0}      # 그린 책상은 z 0, 설정의 책상은 -0.005
BAR = (0.47, -0.06, 5, 0.025, 0.005, 0.0, 0.045)


def scene(*boxes):
    return draw.depth(T, boxes, plate=DISH)


def mask(*boxes):
    return np.abs(scene(*boxes) - scene()) > 1e-6


def dish():
    """접시까지 넣은 윤곽."""
    return np.abs(draw.depth(T, (), plate={**DISH, "top": 0.005}) - scene()) > 1e-6


class Fake:
    knows = ["snack"]

    def __init__(self, *found):
        self.found = found

    def find(self, img, whole=False):
        return list(self.found)

    def close(self):
        pass


def seen(label, m):
    return Seen(label, 0.9, [0, 0, 1, 1], m)


def test_only_the_standing_snack_is_measured_not_its_plate():
    o, = snacks.posts([mask(BAR) | dish()], scene(BAR), K4, T)
    assert abs(o.x - 0.47) < 0.006 and abs(o.y + 0.06) < 0.006
    assert max(o.half, o.half2) < 0.035 and abs(o.top - 0.045) < 0.006


def test_a_plate_with_a_snack_called_a_charger_is_dropped_but_a_real_charger_stays():
    both, far = mask(BAR) | dish(), mask((0.40, 0.15, 0, 0.02, 0.02, 0.0, 0.05))
    e = snacks.WithSnack(Fake(seen("charger", both), seen("charger", far)), Fake(seen("snack", both)))
    got = e.find(None)
    assert len(got) == 1 and got[0].mask is far and len(e.masks) == 1


def test_a_snack_beside_the_cup_is_not_a_hand_but_a_hand_still_is():
    cup, hand = (0.58, 0.02, 0, 0.036, 0.036, 0.0, 0.094), (0.62, -0.10, 0, 0.05, 0.03, 0.0, 0.07)
    st = object.__new__(Station)
    st.names, st.pcfg, st.k, st.thing = {}, {}, K4, {}
    st.c = {"blur_px": 17, "around": 0.22, "around_points": 150, "paper": {"label": "tissue_box"}}
    spot = SimpleNamespace(x=0.58, y=0.02, table=0.0, top=0.094)
    sp_paper, sp.paper = sp.paper, lambda found, d, *a: np.zeros(d.shape, bool)
    try:
        def crowded(masks, posts, *boxes):
            st.eyes, st.fixed, d = SimpleNamespace(masks=masks), posts, scene(cup, *boxes)
            return st._crowded(spot, [(st._known([seen("cup", mask(cup))], d, T), d, T)])
        m = [mask(BAR) | dish()]
        post = snacks.posts(m, scene(cup, BAR), K4, T)
        assert crowded([], [], BAR)                                # 전에는 이래서 출발하지 않았다
        assert not crowded(m, post, BAR)
        assert crowded(m, post, BAR, hand)
    finally:
        sp.paper = sp_paper
