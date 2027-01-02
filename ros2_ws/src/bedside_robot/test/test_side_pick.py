"""옆에서 잡기의 길과 순서 (side_pick.py). 로봇을 움직이지 않는다."""
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from bedside_core.safety import joint_path
from bedside_robot import side_pick as sp
from bedside_robot.act_mock import MockJointArm

R = Path(__file__).resolve().parents[1]
CFG = sp.merge(*(yaml.safe_load((R / "config" / f).read_text(encoding="utf-8")) for f in ("act.yaml", "side.yaml")))
CFG["speed"]["tip_max"] = CFG["speed"]["low"]["tip_max"] = 1e9          # 가짜 팔은 시험 시간을 줄이려고 빠르게 움직인다
CFG["loop"]["settle_s"] = 0.0
BOTTLE, LINKS, HOME = CFG["things"]["bottle"], CFG["limits"]["links"], np.array(CFG["start_joints"])


def spot(r=0.68, y=0.0, yaw=0.3):
    return sp.Spot(math.sqrt(r * r - y * y), y, -0.005 + BOTTLE["height"] / 2, yaw, -0.005 + BOTTLE["height"])


def middle(p, s, tip):
    """닫는 자리(tip)에서 손끝이 향한 쪽으로 side.back만큼 간 점. RG2는 닫으면서 손끝이 그만큼 앞으로 나가 물건 가운데에 온다."""
    return np.asarray(tip) + sp.facing(math.atan2(s.y, s.x) + p.turn, p.tilt)[:, 2] * CFG["side"]["back"]


def z_of(arm):
    return joint_path.pose(arm.joints(), LINKS)[0][2]


@pytest.fixture(scope="module")
def way():
    s = spot()
    return s, sp.plan(s, BOTTLE, CFG)


@pytest.mark.parametrize("r,y", [(0.55, -0.2), (0.60, 0.2), (0.68, 0.0), (0.80, -0.2), (0.80, 0.2)])
@pytest.mark.parametrize("yaw", [0.6, 0.9])
def test_holds_the_middle_from_the_side_anywhere_in_the_area(r, y, yaw):
    """plan이 길 전체를 검사하므로, 길이 나오면 관절 한계·테이블·병과의 틈도 지킨 것이다."""
    s = spot(r, y, yaw)
    p = sp.plan(s, BOTTLE, CFG)
    tip, turn = joint_path.frame(p.legs["up"][0], LINKS)
    assert np.allclose(middle(p, s, tip), [s.x, s.y, s.z], atol=5e-4)                                # 병의 한가운데
    assert turn[2, 2] == pytest.approx(-math.sin(p.tilt), abs=1e-3) and p.tilt in CFG["side"]["tilt"] and turn[2, 1] > 0.9      # 눕혀서, 카메라가 위
    assert joint_path.pose(p.legs["up"][-1], LINKS)[0][2] == pytest.approx(tip[2] + CFG["side"]["lift"], abs=5e-4)
    assert -CFG["side"]["spread"] - 1e-6 <= p.turn - CFG["side"]["turn"] <= CFG["side"]["past"] + 1e-6           # 크게 돌아 들어가는 자세는 쓰지 않는다
    q = np.array([q for n in sp.LEGS for q in p.legs[n]])
    assert np.degrees(np.abs(np.diff(q, axis=0)).max()) < 8 and np.allclose(q[0], HOME)


SHOWN = np.radians([-44.6, 36.2, 127.8, 110.5, 84.1, -73.9])        # 사용자가 손으로 만들어 준 자세 (2026-12-24)


def test_goes_home_from_a_pose_set_by_hand():
    assert isinstance(sp.way_home(SHOWN, CFG), str)                                     # 3번 관절이 잡을 때 쓰는 범위 밖
    legs = sp.way_home(SHOWN, sp.widen(CFG, SHOWN))
    assert not isinstance(legs, str) and np.allclose(legs[-1][-1], HOME)
    far = SHOWN + np.radians([0, 0, 10, 0, 0, 0])
    assert sp.widen(CFG, far)["limits"]["joint_max"] == CFG["limits"]["joint_max"]       # 많이 벗어나면 넓히지 않는다


@pytest.mark.parametrize("by", CFG["side"]["glance"])
def test_goes_home_from_where_it_looked_around(by):
    """돌아보다 멈춘 자세에서만 1번 관절의 범위를 넓힌다. 보통 때 홈으로 돌아오는 길은 전과 같은 범위로 찾는다."""
    now = HOME + np.array([by, 0, 0, 0, 0, 0])
    legs = sp.way_home(now, sp.widen(CFG, now))
    assert not isinstance(legs, str) and np.allclose(legs[-1][-1], HOME)
    assert sp.widen(CFG, HOME)["limits"] == CFG["limits"]


def test_stops_when_joint_values_stop_coming(way):
    class Deaf(Arm):
        def joints_at(self):
            return 0.0, self.joints()
    arm = Deaf()
    assert "관절값이 오지 않아요" in sp.SideRun(CFG, arm, way[1], way[0], BOTTLE).pick()


def test_camera_sees_the_bottle_all_the_way(way):
    s, p = way
    hand = np.load(R.parent / "bedside_perception/config/flange_to_cam.npy")
    for q in [q for n in sp.LEGS[:3] for q in p.legs[n]][:-1]:                          # 잡는 자리에서는 병이 손 안에 있어 화면을 벗어난다
        t, r = joint_path.frame(q, LINKS)
        v = ([s.x, s.y, s.z] - (t - r[:, 2] * 0.213 + r @ hand[:3, 3] / 1000)) @ (r @ hand[:3, :3])
        assert v[2] > 0 and 0 < v[0] / v[2] * 603 + 423 < 848 and 0 < v[1] / v[2] * 603 + 247 < 480


def test_says_to_turn_the_bottle_when_no_side_faces_the_hand():
    c = sp.merge(CFG, {"side": {"spread": 0.0, "past": 0.0, "skew": 0.0}})
    with pytest.raises(sp.NoWay, match="조금 돌리거나 옮겨"):
        sp.plan(spot(yaw=0.0), BOTTLE, c)


def test_undo_narrows_the_space_to_neighbours_only_when_it_must():
    """되돌리기(side.spaces): 넓은 틈부터 찾고, 없을 때만 좁힌다. 다른 일은 side.space 하나 그대로 거절한다 (2027-01-02 사용자)."""
    def find(c):
        tried.append(c["side"]["space"])
        if c["side"]["space"] > room:
            raise sp.NoWay("좁다")
        return c["side"]["space"]
    undo = {"side": {"spaces": [0.015, 0.010, 0.0], "space": 0.0}}
    for room, want, n in ((0.020, 0.015, 1), (0.012, 0.010, 2), (0.004, 0.0, 3)):
        tried = []
        assert sp.roomiest(undo, find) == want and len(tried) == n
    tried, room = [], -0.001                                      # 정말 겹치면 끝까지 안 된다
    with pytest.raises(sp.NoWay):
        sp.roomiest(undo, find)
    tried, room = [], 0.004
    with pytest.raises(sp.NoWay):
        sp.roomiest({"side": {"space": 0.010}}, find)
    assert tried == [0.010]


def test_too_far_is_refused_before_moving():
    with pytest.raises(sp.NoWay):
        sp.plan(spot(r=0.95), BOTTLE, CFG)


class Arm(MockJointArm):
    """그리퍼를 연 높이를 적어 두는 가짜 팔."""

    def __init__(self, held=0.06, fast=30.0):
        super().__init__(HOME, held_width=held, fast=fast)
        self.opened = []

    def open_gripper(self):
        self.opened.append(z_of(self))
        super().open_gripper()


class Rec:
    def __init__(self):
        self.names = []

    def event(self, name, **kw):
        self.names.append(name)


def run_of(way, arm, watch=lambda: "", **kw):
    rec = Rec()
    return sp.SideRun(CFG, arm, way[1], way[0], BOTTLE, watch, rec=rec, **kw), rec


def test_pick_lifts_and_leave_puts_it_back(way):
    arm = Arm()
    run, rec = run_of(way, arm)
    assert run.pick() == "" and rec.names == ["close", "close_done", "lift_done"]
    assert z_of(arm) == pytest.approx(way[1].grasp[2] + CFG["side"]["lift"], abs=2e-3) and arm.width() == 0.06
    assert run.leave() == "" and np.abs(arm.joints() - HOME).max() < 0.01 and arm.width() == 0.1
    assert arm.opened == [pytest.approx(way[1].grasp[2] + CFG["side"]["drop"], abs=2e-3)]     # 들고 있다가 테이블에서 놓았다


@pytest.mark.parametrize("dx,dy,turned", [(-0.019, -0.042, -0.25), (0.03, 0.05, 0.4)])
def test_follows_a_bottle_that_was_moved_after_it_left_home(way, dx, dy, turned):
    """2026-12-24 19:35 실물: 출발한 뒤 병이 4.6cm 옮겨져 빈손으로 닫았다. 가까이에서 다시 재서 따라간다. 묻는 것은 다시 재기 전에 한 번만."""
    s, order = way[0], []
    moved = sp.Spot(s.x + dx, s.y + dy, s.z, s.yaw + turned, s.top)

    def aim(q):
        order.append("재기")
        assert np.allclose(q, way[1].legs["far"][-1], atol=0.02)
        return moved
    arm = Arm()
    run, rec = run_of(way, arm, before=lambda text: order.append(text) or "", aim=aim, ahead=lambda q: order.append("손 앞 보기") or "")
    assert run.pick() == "" and rec.names == ["look", "close", "close_done", "lift_done"] and run.spot is moved
    assert np.allclose(middle(run.p, moved, run.r.closed_at), [moved.x, moved.y, moved.z], atol=2e-3)
    assert order == ["병 쪽으로 가기", "병 앞에 서기", "재기", "곧게 다가가기", "손 앞 보기", "그리퍼 닫기", "들어 올리기"]
    assert run.leave() == "" and np.abs(arm.joints() - HOME).max() < 0.01 and arm.opened == [pytest.approx(run.p.grasp[2] + CFG["side"]["drop"], abs=2e-3)]


def cannot(q):
    raise RuntimeError("병이 안 보여요")


@pytest.mark.parametrize("kw,why,leg", [({"aim": cannot}, "안 보여요", "far"), ({"ahead": lambda q: "병이 손 가운데에서 44mm 벗어나 있어요"}, "44mm", "front")])
def test_does_not_reach_for_a_bottle_it_cannot_confirm(way, kw, why, leg):
    arm = Arm()
    run, rec = run_of(way, arm, **kw)
    assert why in run.pick() and isinstance(run.why, sp.Miss) and run.leg == leg and "close" not in rec.names
    assert run.leave() == "" and np.abs(arm.joints() - HOME).max() < 0.01 and arm.opened == []


def test_empty_hand_is_a_miss_and_comes_home(way):
    arm = Arm(held=0.001)
    run, _ = run_of(way, arm)
    assert "빈손" in run.pick() and isinstance(run.why, sp.Miss) and not run.lost
    assert run.leave() == "" and np.abs(arm.joints() - HOME).max() < 0.01


def test_dropped_bottle_must_be_cleared_first(way):
    class Slip(Arm):
        def width(self):
            return 0.0 if self.w < 0.09 and z_of(self) > way[0].z + 0.11 else self.w
    arm = Slip()
    run, _ = run_of(way, arm)
    assert "놓쳤" in run.pick() and run.lost
    q = arm.joints()
    assert "치워" in run.leave() and np.allclose(arm.joints(), q) and arm.opened == []


def test_stopped_while_lifting_sets_it_down_before_opening(way):
    arm, said = Arm(fast=6.0), []

    def watch():
        if not said and arm.width() < 0.09 and z_of(arm) > way[0].z + 0.05:
            said.append(1)
            return "사람이 멈춤"
        return ""
    run, _ = run_of(way, arm, watch)
    assert run.pick() == "사람이 멈춤" and way[0].z + 0.04 < z_of(arm) < way[0].z + 0.115
    assert run.leave() == "" and arm.opened == [pytest.approx(way[1].grasp[2] + CFG["side"]["drop"], abs=2e-3)]
    assert np.abs(arm.joints() - HOME).max() < 0.01


def test_stopped_on_the_way_goes_back_the_way_it_came(way):
    arm, said, seen = Arm(fast=6.0), [], []
    mid = way[1].legs["front"][len(way[1].legs["front"]) // 2]

    def watch():
        seen.append(arm.joints())
        if not said and np.abs(arm.joints() - mid).max() < 0.12:
            said.append(len(seen))
            return "사람이 멈춤"
        return ""
    run, _ = run_of(way, arm, watch)
    assert run.pick() == "사람이 멈춤" and run.leg == "front"
    assert run.leave() == "" and np.abs(arm.joints() - HOME).max() < 0.01
    came = np.array([q for n in sp.LEGS[:2] for q in way[1].legs[n]])
    assert max(np.abs(came - q).max(1).min() for q in seen[said[0]:]) < math.radians(5) and arm.opened == []


def test_bottle_touching_the_table_early_counts_as_set_down(way):
    class Slipped(Arm):
        def force(self):
            return np.array([0, 0, 20.0]) if self.w < 0.09 and z_of(self) < way[0].z + 0.010 else np.zeros(3)
    arm = Slipped(fast=6.0)
    run, _ = run_of(way, arm)
    assert run.pick() == "" and run.leave() == ""
    assert way[0].z < arm.opened[0] < way[0].z + CFG["side"]["slip"] and np.abs(arm.joints() - HOME).max() < 0.01


def test_way_home_without_knowing_the_path(way):
    for name, n in (("up", 2), ("near", 2), ("far", 1)):
        now = way[1].legs[name][0] if name != "far" else way[1].legs["far"][-1]
        legs = sp.way_home(now, CFG)
        assert not isinstance(legs, str) and len(legs) == n and np.allclose(legs[-1][-1], HOME)
    assert isinstance(sp.way_home(np.array([0.5, 1.4, 2.1, -0.3, 0.7, 1.6]), CFG), str)       # 테이블 아래로 들어간 자세는 거부
