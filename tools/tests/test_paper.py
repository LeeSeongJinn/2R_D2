"""티슈 갑 위로 나온 휴지는 손으로 세지 않고, 갑 위에 올린 손은 그대로 알아본다. 가짜 팔과 만들어 낸 그림만 쓴다. 장비를 안 움직인다.
실물 2026-12-27 10:55: 갑이 컵 옆 19cm에 있을 때 나온 휴지(570점)를 손으로 보고 컵을 가지러 가지 않았다."""
import pytest
from test_clutter import ft, sc, station

CUP, BOX = (0.595, -0.21), (0.535, -0.03, 0.0)


def look(label, *extra):
    """extra: 카메라가 이름을 모르는 것들 (x, y, 반폭 x, 반폭 y, 아래, 위)."""
    st, w, _ = station(label, {"cup": CUP, "tissue_box": BOX})
    w.bodies += [sc.Body("", x, y, 0.0, [("box", hx, hy, lo, hi, (235, 235, 235))]) for x, y, hx, hy, lo, hi in extra]
    return st.look()


PAPER = (BOX[0] + 0.04, BOX[1] - 0.01, 0.045, 0.045, 0.114, 0.140)              # 잰 것: 갑 가운데에서 11cm, 윗면 위 3cm까지


@pytest.mark.parametrize("label", ["cup", "tissue_box"])
def test_paper_standing_out_of_the_box_is_not_a_hand(label):
    s = look(label, PAPER)
    assert (s.x, s.y) == pytest.approx({"cup": CUP, "tissue_box": BOX[:2]}[label], abs=0.010)


@pytest.mark.parametrize("hand", [
    (BOX[0] + 0.13, BOX[1], 0.15, 0.035, 0.114, 0.150),        # 갑 뒤에서 뻗어 갑 위에 얹은 팔
    (BOX[0], BOX[1], 0.045, 0.045, 0.114, 0.220),              # 갑 위에 세운 손 (휴지보다 높다)
    (BOX[0] + 0.02, BOX[1] - 0.10, 0.04, 0.025, 0.0, 0.100),   # 갑과 컵 사이에 놓인 손
], ids=["arm_over_box", "tall", "between"])
@pytest.mark.parametrize("label", ["cup", "tissue_box"])
def test_a_hand_on_or_by_the_box_still_keeps_the_robot_home(label, hand):
    with pytest.raises(ft.rp.sp.NotYet, match="바로 옆에"):
        look(label, hand)


def test_a_hand_over_the_paper_is_still_a_hand():
    with pytest.raises(ft.rp.sp.NotYet, match="바로 옆에"):
        look("cup", PAPER, (BOX[0] + 0.13, BOX[1], 0.15, 0.035, 0.140, 0.180))


def test_one_wild_depth_picture_does_not_change_the_measure():
    import numpy as np
    a = np.full((2, 2), 700)
    wild = a.copy()
    wild[0, 0], wild[1, 1] = 900, 0
    assert (ft.rp.sp.middle([a, wild, a]) == 700).all() and (ft.rp.sp.middle([a * 0] * 3) == 0).all()
