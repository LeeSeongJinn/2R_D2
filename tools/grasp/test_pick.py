import math

import numpy as np

import pytest

import pick
from pick import HOME_J, approach_of, choose, describe, go_home, grip_span, match_target, nearest, outside_ratio

K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
VIEW = {"T": np.eye(4), "K": K}


def blob(x):
    """카메라 앞 500mm, 가로 위치 x[mm]의 작은 점 덩어리."""
    g = np.linspace(-10, 10, 5)
    return {"points": np.array([[x + a, b, 500.0] for a in g for b in g])}


def mask_at(u):
    m = np.zeros((480, 640), bool)
    m[220:260, u - 20:u + 20] = True
    return m


def test_picks_cluster_under_mask():
    assert match_target([blob(-100), blob(100)], VIEW, mask_at(420)) == 1


def test_none_when_mask_is_elsewhere():
    assert match_target([blob(-100), blob(100)], VIEW, mask_at(320)) is None


def test_none_without_clusters():
    assert match_target([], VIEW, mask_at(420)) is None


def test_outside_ratio_catches_attached_thing():
    clean, stuck = blob(100)["points"], np.vstack([blob(100)["points"], blob(-100)["points"]])
    assert outside_ratio(clean, VIEW, mask_at(420)) == 0
    assert outside_ratio(stuck, VIEW, mask_at(420)) == pytest.approx(0.5)


def test_nearest_takes_least_turning_solution():
    now = [0, 0, 90, 0, 90, 90]
    assert nearest([([0, 0, 90, 0, 90, -163], 0), ([0, 0, 90, 0, 90, 17], 1), ([180, 0, -90, 0, -90, 90], 2)], now) == 1


def box(lx, ly, height):
    """테이블(z=0) 위 상자 윗면의 점."""
    gx, gy = np.meshgrid(np.linspace(-lx / 2, lx / 2, 41), np.linspace(-ly / 2, ly / 2, 41))
    return np.c_[500 + gx.ravel(), gy.ravel(), np.full(gx.size, float(height))]


def test_describe_lying_object_uses_short_side():
    it = describe([box(60, 230, 60)], np.array([0.0, 0, 1]), 0.0)[0]
    assert it["size"] == pytest.approx(60, abs=1) and abs(it["across"][0]) == pytest.approx(1, abs=0.01)


def test_describe_round_object_is_unchanged():
    it = describe([box(70, 75, 190)], np.array([0.0, 0, 1]), 0.0)[0]
    assert it["across"] is None and it["size"] == pytest.approx(75, abs=1)


def test_grip_span_depends_on_finger_direction():
    pts, tip = box(60, 230, 60), np.array([500.0, 0, 30])
    assert grip_span(pts, tip, np.array([1.0, 0, 0])) == pytest.approx(60, abs=1)
    assert grip_span(pts, tip, np.array([0.0, 1, 0])) == pytest.approx(230, abs=1)


def test_choose_refuses_long_and_far():
    long_item = describe([box(230, 230, 40)], np.array([0.0, 0, 1]), 0.0)
    assert choose(long_item, None)[0] is None
    far = describe([box(60, 60, 100) + [400, 0, 0]], np.array([0.0, 0, 1]), 0.0)
    assert choose(far, None)[0] is None


class FakeBot:
    def __init__(self, joints, z, width):
        self.j, self.p, self.log = list(joints), [480.0, -57.0, z, 29.0, -172.0, 120.0], []
        self.hand = type("H", (), {"width": lambda _: width, "open": lambda _: self.log.append("open")})()

    def joints(self): return self.j
    def tcp(self): return self.p
    def connect_gripper(self): pass
    def path_low(self, a, b): return 400.0
    def line(self, xyz, abc, vel): self.log.append(f"up {xyz[2]:.0f}")
    def home(self, j): self.log.append("home")


def test_go_home_does_nothing_when_already_there():
    bot = FakeBot(HOME_J, 498.0, 0.1)
    go_home(bot, lambda *a, **k: bot.log.append("ask"))
    assert bot.log == []


def test_go_home_from_low_holding_releases_in_place_then_lifts_straight_up():
    """컵을 잡은 채 낮은 곳에서 멈췄을 때: 높이 들고 가서 열면 떨어지므로 제자리에서 연다."""
    bot = FakeBot([-4.8, 26.7, 86.4, -4.6, 73.4, 88.2], 25.0, 0.0706)
    go_home(bot, lambda *a, **k: bot.log.append("ask"))
    assert bot.log == ["ask", "open", "ask", "up 350", "home"]


def test_go_home_quit_moves_nothing():
    bot = FakeBot([0, 0, 90, 0, 90, 0], 25.0, 0.0706)

    def quit_(*a, **k):
        raise SystemExit("그만둡니다")
    with pytest.raises(SystemExit):
        go_home(bot, quit_)
    assert bot.log == []


def test_go_home_at_home_holding_asks_before_opening():
    """홈에서 컵을 든 채 다시 시작: 말없이 열면 높은 곳에서 떨어진다."""
    bot = FakeBot(HOME_J, 498.0, 0.0706)
    go_home(bot, lambda *a, **k: bot.log.append("ask"))
    assert bot.log == ["ask", "open"]


def test_gripper_safety_error_stops_instead_of_pretending_to_move():
    """안전 스위치가 걸리면(상태 76) 명령이 먹지 않는다: 움직인 것처럼 넘어가지 않는다."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ros2_ws/src/bedside_robot"))
    from bedside_robot.rg2 import Rg2, RobotError

    class Reply:
        registers = [76]

        def isError(self):
            return False

    class Client:
        def write_register(self, reg, val, slave=None):
            return Reply()

        def read_holding_registers(self, reg, count=1, slave=None):
            return Reply()

    g = Rg2({"unit": 65, "force_n": 20, "width_open": 0.1, "settle_s": 0, "poll_s": 0, "cmd_timeout_s": 1}, client=Client())
    with pytest.raises(RobotError, match="안전"):
        g.open()




@pytest.mark.parametrize("target,height,way", [("bottle", 196.0, "side"), ("bottle", 62.0, "top"), (None, 196.0, "top")])
def test_a_standing_bottle_is_taken_from_the_side(target, height, way):
    assert approach_of(target, height) == way


def test_a_lying_bottle_is_taken_across_at_its_middle(monkeypatch):
    f = type("F", (), {"x": 0.45, "y": 0.05, "width": 0.062, "yaw": np.radians(45), "posture": "lying"})()
    monkeypatch.setattr(pick.objects, "measure", lambda *a: f)
    monkeypatch.setattr(pick.objects, "table_plane", lambda *a: np.zeros(3))
    view = {"T": np.eye(4), "K": K, "depth": np.zeros((480, 640))}
    it = pick.lying_bottle({"xy": np.array([400.0, 0.0]), "size": 115.0, "across": None, "height": 62.0}, view, mask_at(320))
    assert it["xy"] == pytest.approx([450, 50]) and it["size"] == pytest.approx(62)
    assert it["across"] == pytest.approx([-np.sqrt(0.5), np.sqrt(0.5), 0])


def test_a_lying_bottle_that_cannot_be_measured_is_refused(monkeypatch):
    def no(*a):
        raise pick.objects.NotGraspable("길이가 이상해요")
    monkeypatch.setattr(pick.objects, "table_plane", lambda *a: np.zeros(3))
    monkeypatch.setattr(pick.objects, "measure", no)
    with pytest.raises(SystemExit, match="길이가 이상해요"):
        pick.lying_bottle({"height": 62.0}, {"T": np.eye(4), "K": K, "depth": np.zeros((480, 640))}, mask_at(320))


def test_the_second_width_check_is_skipped_only_for_a_measured_bottle():
    pts = np.array([[x, 0.0, 40.0] for x in np.linspace(340, 460, 30)])     # 손가락 방향(x)으로 120mm
    it = {"xy": np.array([400.0, 0.0]), "table": 0.0, "height": 62.0, "size": 62.0, "across": np.array([1.0, 0, 0]), "points": pts}
    tcp = [400, 0, 500, 0, 180, 0]
    with pytest.raises(SystemExit, match="폭이"):
        pick.plan_grasp(it, tcp)
    assert pick.plan_grasp({**it, "measured": True}, tcp)["tip"][:2] == pytest.approx([400, 0])


def lying_plan():
    it = {"xy": np.array([400.0, 0.0]), "table": 0.0, "height": 62.0, "size": 62.0, "across": np.array([1.0, 0, 0]), "measured": True, "points": np.zeros((1, 3))}
    return it, pick.plan_grasp(it, [400, 0, 500, 0, 180, 0])


def test_the_grasp_follows_what_was_measured_from_above():
    it, plan = lying_plan()
    new = pick.refine(plan, {**it, "xy": np.array([412.0, -9.0])}, plan["abc"])
    assert new["tip"][:2] == pytest.approx([412, -9]) and new["hover"][:2] == pytest.approx([412, -9])


@pytest.mark.parametrize("xy,why", [([445.0, 0.0], "옮겨"), ([290.0, 0.0], "작업 범위")])
def test_the_arm_does_not_go_down_when_the_second_look_is_too_different(xy, why):
    it, plan = lying_plan()
    if why == "작업 범위":
        plan = {**plan, "tip": np.array([305.0, 0.0, 30.0])}
    with pytest.raises(SystemExit, match=why):
        pick.refine(plan, {**it, "xy": np.array(xy)}, plan["abc"])


def test_the_second_look_happens_above_the_thing_before_going_down(monkeypatch):
    it, plan = lying_plan()
    plan["goal"], moves = [0] * 6, []
    bot = type("B", (), {"connect_gripper": lambda s: None, "home": lambda s, j: moves.append("joint"), "line": lambda s, p, a, v: moves.append(tuple(np.round(p[:2]).tolist())),
                         "hand": type("H", (), {"open": lambda s: None, "close": lambda s: None, "width": lambda s: 0.06})()})()
    look_again = lambda: moves.append("look") or pick.refine(plan, {**it, "xy": np.array([410.0, 0.0])}, plan["abc"])
    pick.execute(bot, plan, [0] * 6, lambda *a, **k: None, look_again)
    assert moves[:4] == ["joint", "look", (410.0, 0.0), (410.0, 0.0)]       # 위로 → 다시 보기 → 새 자리 위 → 내려가기


@pytest.mark.parametrize("measured,height,posture", [(True, 85.0, "standing"), (False, 64.0, "lying"), (False, 90.0, None)])
def test_cup_posture_comes_from_its_round_top_and_height(monkeypatch, measured, height, posture):
    def measure(*a):
        if not measured:
            raise pick.objects.NotGraspable("윗면이 둥글지 않아요")
    monkeypatch.setattr(pick.objects, "table_plane", lambda *a: np.zeros(3))
    monkeypatch.setattr(pick.objects, "measure", measure)
    view = {"T": np.eye(4), "K": K, "depth": np.zeros((480, 640))}
    assert pick.cup_posture(height, view, mask_at(320)) == posture


@pytest.mark.parametrize("deg", [0, 30, 120])
def test_a_lying_cup_is_grasped_across_its_long_axis(deg):
    g = np.mgrid[-47:48:3, -36:37:3].reshape(2, -1).T.astype(float)         # 긴 95, 넓은 72
    a = math.radians(deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    center, across = pick.lying_axis(g @ R.T + [500.0, 20.0])
    assert np.allclose(center, [500, 20], atol=4)
    assert abs(across[:2] @ R[:, 0]) < 0.1 and across[2] == 0


def test_a_lying_cup_with_no_clear_axis_is_refused():
    g = np.mgrid[-40:41:3, -40:41:3].reshape(2, -1).T.astype(float)
    assert pick.lying_axis(g) is None
