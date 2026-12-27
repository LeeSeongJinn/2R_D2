from types import SimpleNamespace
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
        return SimpleNamespace(posture="standing")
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


def test_a_lying_cup_is_taken_higher_than_other_things():
    item = {"xy": np.array([500.0, 0.0]), "height": 75.0, "size": 78.0, "across": np.array([0.0, 1.0, 0.0]),
            "table": -5.0, "measured": True, "points": None}
    tcp = [500.0, 0.0, 400.0, 0.0, 180.0, 0.0]
    assert pick.plan_grasp(item, tcp)["tip"][2] == 35.0
    assert pick.plan_grasp({**item, "down": pick.CUP_LYING_DOWN}, tcp)["tip"][2] == 45.0


class PlaceBot:
    """놓을 자리 검사와 실행 순서만 보는 가짜 팔."""

    def __init__(self, low=400.0):
        self.low, self.log = low, []
        self.hand = self

    def ik(self, pos, sol):
        return [pos[0], pos[1], pos[2], 0, 0, 0] if sol == 0 else None

    def path_low(self, start, goal):
        return self.low

    def connect_gripper(self):
        pass

    def open(self):
        self.log.append("open")

    def close(self):
        self.log.append("close")

    def width(self):
        return 0.07

    def home(self, j):
        self.log.append(("home", tuple(j[:2])))

    def line(self, xyz, abc, vel):
        self.log.append(("line", tuple(float(round(v)) for v in xyz)))


def place_plan():
    return {"tip": np.array([500.0, 0.0, 34.0]), "abc": [0.0, 180.0, 0.0], "hover": np.array([500.0, 0.0, 209.0]),
            "goal": [500, 0, 209, 0, 0, 0], "table": -5.0, "height": 64.0}


def test_the_give_spot_is_the_team_value():
    assert pick.give_xyz() == [450.0, -250.0, 250.0]


def test_the_cup_is_held_out_and_opened_only_after_the_person_has_it():
    bot, plan, asked = PlaceBot(), place_plan(), []
    plan["give"] = {"xyz": [450.0, -250.0, 250.0], "above": [450.0, -250.0, 380.0], "goal": [450, -250, 380, 0, 0, 0]}

    def ask(msg, always=False, hand=False):
        asked.append((msg, always, len(bot.log)))

    pick.execute(bot, plan, [1, 1, 0, 0, 0, 0], ask)
    after = bot.log[bot.log.index("close") + 1:]
    assert after == [("line", (500, 0, 209)), ("home", (1, 1)), ("home", (450, -250)),
                     ("line", (450, -250, 250)), "open", ("line", (450, -250, 380)), ("home", (1, 1))]
    before_open = [a for a in asked if "받쳐" in a[0]]
    assert before_open and before_open[0][1] and bot.log[before_open[0][2]] == "open"


def test_go_never_asks_and_waits_only_before_opening_the_hand(monkeypatch):
    waited = []
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("--go인데 물었어요"))
    monkeypatch.setattr(pick.time, "sleep", waited.append)
    ask = pick.make_ask(SimpleNamespace(go=True, auto=False), wait_s=5)
    ask("1) 물건 위로 이동")
    ask("비상정지 옆에 사람이 있나요?", always=True)
    assert waited == []
    ask("7) 받쳐 잡았나요?", always=True, hand=True)
    assert waited == [5]


def test_go_stops_if_the_cup_slips_out_while_lifting():
    class Slips(PlaceBot):
        def width(self):
            return 0.07 if sum(1 for x in self.log if x[0] == "line") < 2 else 0.0

    bot, plan = Slips(), place_plan()
    with pytest.raises(SystemExit, match="놓쳤"):
        pick.execute(bot, plan, [1, 1, 0, 0, 0, 0], lambda *a, **k: None)
    assert bot.log[-1] == ("line", (500, 0, 209))


def test_a_held_cup_goes_straight_to_the_person_without_stopping_at_home():
    bot, plan = PlaceBot(), place_plan()
    plan["give"] = {"xyz": [450.0, -250.0, 250.0], "above": [450.0, -250.0, 365.0], "goal": [450, -250, 365, 0, 0, 0], "direct": True}
    pick.execute(bot, plan, [1, 1, 0, 0, 0, 0], lambda *a, **k: None)
    after = bot.log[bot.log.index("close") + 1:]
    assert after == [("line", (500, 0, 209)), ("home", (450, -250)), ("line", (450, -250, 250)), "open",
                     ("line", (450, -250, 365)), ("home", (1, 1))]


def test_only_one_pick_program_talks_to_the_driver(tmp_path):
    first = pick.only_one(tmp_path / "lock")
    with pytest.raises(SystemExit, match="다른 pick.py"):
        pick.only_one(tmp_path / "lock")
    first.close()
    pick.only_one(tmp_path / "lock").close()


def cup_picture(cx, cy, table=-5.0):
    """위에서 비스듬히 본 선 컵의 윤곽 (윗지름 78, 밑지름 55, 높이 94)."""
    import cv2
    eye, look = np.array([300.0, 0.0, 600.0]), np.array([520.0, 0.0, 0.0])
    z = (look - eye) / np.linalg.norm(look - eye)
    x = np.cross(z, [0.0, 0.0, 1.0]); x /= np.linalg.norm(x)
    T = np.eye(4); T[:3, :3] = np.column_stack([x, np.cross(z, x), z]); T[:3, 3] = eye
    K = np.array([[600.0, 0, 424], [0, 600.0, 240], [0, 0, 1]])
    t = np.linspace(0, 2 * np.pi, 200)
    ring = lambda r, h: np.stack([cx + r * np.cos(t), cy + r * np.sin(t), np.full(len(t), table + h)], 1)
    c = (np.vstack([ring(39, 94), ring(27.5, 0)]) - eye) @ T[:3, :3]
    px = (c @ K.T)[:, :2] / c[:, 2:]
    mask = np.zeros((480, 848), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(px.astype(np.float32)).astype(np.int32), 1)
    return {"T": T, "K": K}, mask > 0


@pytest.mark.parametrize("cx,cy", [(640.0, 100.0), (500.0, -20.0), (700.0, -77.0)])
def test_the_cup_centre_is_found_from_the_far_rim_in_the_picture(cx, cy):
    view, mask = cup_picture(cx, cy)
    assert np.linalg.norm(pick.rim_center(view, mask, -5.0) - [cx, cy]) < 3.0


def test_an_outline_that_is_not_a_cup_mouth_is_refused():
    view, _ = cup_picture(640.0, 100.0)
    mask = np.zeros((480, 848), bool)
    mask[150:170, 200:600] = True
    with pytest.raises(SystemExit, match="테두리"):
        pick.rim_center(view, mask, -5.0)


def test_a_lying_cup_is_also_gripped_with_10_newton():
    bot = PlaceBot()
    bot.g = {"force_n": 20}
    pick.execute(bot, {**place_plan(), "force": pick.cup_force()}, [1, 1, 0, 0, 0, 0], lambda *a, **k: None)
    assert bot.g["force_n"] == 10


TUMBLER = {"lying_ratio": 2.0, "standing_ratio": 1.2, "lying_round": 0.6}


def cylinder(length, dia, upright: bool):
    """책상(z 0) 위의 원통 겉면 점 [mm]."""
    a = np.linspace(0, 2 * np.pi, 60)
    t = np.linspace(0, length, 60)
    A, T = np.meshgrid(a, t)
    r = dia / 2
    if upright:
        p = np.c_[600 + r * np.cos(A).ravel(), r * np.sin(A).ravel(), T.ravel()]
    else:
        p = np.c_[500 + T.ravel(), r * np.cos(A).ravel(), r + r * np.sin(A).ravel()]
    return p, {"table": 0.0, "height": length if upright else dia}


@pytest.mark.parametrize("upright,way", [(True, "standing"), (False, "lying")])
def test_tumbler_posture_from_the_shape_alone(upright, way):
    points, item = cylinder(180.0, 70.0, upright)
    got, (mid, *_) = pick.tumbler_posture(item, points, TUMBLER)
    assert got == way
    assert np.allclose(mid, [600, 0] if upright else [590, 0], atol=6)


def test_a_squat_thing_is_neither_standing_nor_lying():
    points, item = cylinder(80.0, 75.0, True)
    with pytest.raises(SystemExit, match="모르겠어요"):
        pick.tumbler_posture(item, points, TUMBLER)


@pytest.mark.parametrize("flag", ["--go", "--auto"])
def test_the_tumbler_path_always_asks(monkeypatch, flag):
    monkeypatch.setattr("sys.argv", ["pick.py", "--tumbler", flag])
    with pytest.raises(SystemExit, match="tumbler"):
        pick.parse_args()


LYING = {"width_margin": 8.0, "lying_width": [45.0, 85.0], "lying_height": [45.0, 95.0], "lying_length": [150.0, 300.0]}


def test_a_lying_tumbler_is_held_in_the_middle_across_its_axis():
    it = pick.lying_item({"height": 60.0}, np.array([500.0, 0.0]), 200.0, 62.0, 0.0, LYING)
    assert it["measured"] and np.allclose(it["across"], [0, 1, 0]) and np.allclose(it["xy"], [500, 0])


@pytest.mark.parametrize("height,long,short,what", [(60, 200, 80, "폭"), (60, 200, 30, "폭"), (100, 250, 60, "높이"),
                                                    (40, 200, 60, "높이"), (60, 140, 60, "길이"), (60, 310, 60, "길이")])
def test_a_lying_thing_outside_the_limits_is_refused(height, long, short, what):
    with pytest.raises(SystemExit, match=what):
        pick.lying_item({"height": float(height)}, np.zeros(2), float(long), float(short), 0.0, LYING)


@pytest.mark.parametrize("dia,passes", [(55.0, True), (60.0, True), (75.0, False)])
def test_a_standing_tumbler_is_measured_and_checked_against_the_fingers(dia, passes):
    """비스듬히 본 원통 (높이 180mm)을 만들어, 잰 값으로 길 검사까지 지난다."""
    import cv2

    import cup_side
    height, mid, r = 180.0, np.array([650.0, 0.0]), dia / 2
    eye, aim = np.array([350.0, 0.0, 550.0]), np.array([650.0, 0.0, 90.0])
    z = (aim - eye) / np.linalg.norm(aim - eye)
    x = np.cross(z, [0, 0, 1.0]) / np.linalg.norm(np.cross(z, [0, 0, 1.0]))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.c_[x, np.cross(z, x), z], eye
    K = np.array([[600.0, 0, 424], [0, 600, 240], [0, 0, 1]])
    a, t = np.meshgrid(np.linspace(0, 2 * np.pi, 180), np.linspace(0, height, 90))
    side = np.c_[mid[0] + r * np.cos(a).ravel(), mid[1] + r * np.sin(a).ravel(), t.ravel()]
    q, w = np.meshgrid(np.linspace(0, 2 * np.pi, 120), np.linspace(0, r, 25))
    top = np.c_[mid[0] + (w * np.cos(q)).ravel(), mid[1] + (w * np.sin(q)).ravel(), np.full(q.size, height)]
    cam = (np.vstack([side, top]) - eye) @ T[:3, :3]
    mask = np.zeros((480, 848), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(cam[:, :2] / cam[:, 2:] * 600 + [424, 240]).astype(np.int32)), 1)
    seen = side[(side[:, :2] - mid) @ (eye[:2] - mid) > 0]                      # 카메라 쪽 몸통과 뚜껑
    points = np.vstack([seen, top])
    c = pick.load_config(pick.config_path(pick.ROOT, "cup_side.yaml"))
    xy, size = pick.tumbler_size({"height": height, "table": 0.0}, mask > 0, points, {"T": T, "K": K},
                                 c["tumbler"], c["pose"][2], c["table"])
    assert np.linalg.norm(xy - mid) < 3.0 and abs(size["z"] - 85.0) < 2.0
    assert size["hold"][0] < dia < size["hold"][1]
    assert (cup_side.why_not(*cup_side.plan(xy, give=True, size=size)) == "") is passes


@pytest.mark.parametrize("x,y", [(748.0, 0.0), (500.0, 349.0)])
def test_a_thing_cut_by_the_view_range_is_refused(x, y):
    with pytest.raises(SystemExit, match="끝에 걸려"):
        pick.cut_off({"points": np.array([[x, y, 50.0], [500.0, 0.0, 50.0]])}, np.zeros((480, 848), bool))


SHOT = pick.ROOT / "vision/datasets/raw/20261224_val/train_bottle_lying/01"


@pytest.mark.skipif(not SHOT.exists(), reason="저장 사진이 없음")
def test_looking_again_at_the_same_picture_does_not_move_a_lying_tumbler(monkeypatch, capsys):
    pytest.importorskip("open3d")                    # venvs/grasp에만 있다
    shot, flange = pick.load_shot(str(SHOT))
    real = pick.look
    _, n, d, view = real(flange, shot)
    items = pick.describe(*real(flange, shot)[:3])
    a = SimpleNamespace(object=1 if len(items) == 1 else max(range(len(items)), key=lambda i: len(items[i]["points"])) + 1)
    i, standing = pick.tumbler(a, items, view)
    assert standing is None
    plan = pick.plan_grasp(items[i], [0, 0, 0, 0.0, 180.0, 0.0])
    monkeypatch.setattr(pick, "look", lambda f: real(f, shot))
    bot = SimpleNamespace(flange=lambda: flange, tcp=lambda: [0, 0, 0, *plan["abc"]])
    again = pick.look_again_tumbler(bot, plan)
    assert np.linalg.norm(again["tip"] - plan["tip"]) < 1.0


def test_the_only_vessel_is_chosen_and_two_parts_of_it_count_once():
    items = [blob(-100), blob(100)]
    assert pick.pick_vessel(items, VIEW, [("cup", 0.8, mask_at(420)), ("bottle", 0.5, mask_at(420))]) == 2


@pytest.mark.parametrize("found", [[], [("cup", 0.8, mask_at(420)), ("cup", 0.8, mask_at(220))], [("cup", 0.8, mask_at(320))]])
def test_none_or_two_vessels_are_left_to_the_person(found):
    with pytest.raises(SystemExit, match="object"):
        pick.pick_vessel([blob(-100), blob(100)], VIEW, found)


def test_a_vessel_with_a_hand_attached_is_refused():
    stuck = {"points": np.vstack([blob(100)["points"], blob(100)["points"], blob(-100)["points"]])}
    with pytest.raises(SystemExit, match="붙어"):
        pick.pick_vessel([stuck], VIEW, [("cup", 0.8, mask_at(420))])
