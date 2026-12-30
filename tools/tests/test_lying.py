"""누운 병과 컵: 알아서 위에서 잡고, 선 것은 옆에서 잡는다. 가짜 팔과 만들어 낸 카메라만 쓴다 (로봇을 움직이지 않는다)."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/act"))
import fake_episodes as fe  # noqa: E402
import fetch_server as fs  # noqa: E402
import fetch_thing as ft  # noqa: E402

KINDS = {k: v for f in ("side.yaml", "top.yaml") for k, v in fs.load_config(fs.config_path(fs.ROOT, f))["things"].items()}


class Hold:
    def begin(self) -> None:
        pass

    def __call__(self) -> str:
        return ""


def backend(lay: str = "bottle_lying", at=(0.50, -0.05, 0.7)):
    c = copy.deepcopy(fs.load_config(fs.config_path(fs.ROOT, "act.yaml")))
    c["fetch"]["mock"].update(fast=60.0, lift_s=0.05, lay={"bottle": lay})
    c["fetch"]["mock"]["things"]["bottle"] = list(at)
    c["fetch"]["mock"]["put"]["bottle"] = [0.48, 0.10, 1.9]
    c["give"].update(after_open_s=0.01)
    return fs.MockBackend(c)


def bring(b, note=lambda spot, scene: None, said=None):
    return b.run("bottle", lambda: "", (said if said is not None else []).append, lambda s: None, Hold(), note)


@pytest.mark.parametrize("yaw", [0.0, 0.8, 1.6, 2.6])
def test_a_lying_bottle_is_picked_from_above_and_handed_over(yaw):
    b, spots = backend(at=(0.50, -0.05, yaw)), []
    res, msg = bring(b, lambda spot, scene: spots.append((spot, scene)))
    assert res == "handed", msg
    assert b.world.grips == ["close", "open"]
    (spot, scene), = spots                                 # 되돌리기용 기록은 한 번만, 누운 자리로
    assert spot.top - spot.table == pytest.approx(0.06, abs=0.008) and scene[0]["posture"] == "lying"
    off = (spot.yaw - yaw + np.pi / 2) % np.pi - np.pi / 2
    assert abs(off) < 0.1


def test_a_standing_bottle_is_still_picked_from_the_side():
    b, spots = backend(lay="bottle", at=(0.65, -0.05, 0.4)), []
    res, msg = bring(b, lambda spot, scene: spots.append(spot))
    assert res == "handed", msg
    assert spots[0].top - spots[0].table > 0.17


def test_nothing_moves_when_the_lying_way_is_not_allowed():
    """승인하지 않았으면 (실제 팔) 세워 달라고 하고 출발하지 않는다."""
    b, asked = backend(), []

    def make(name):
        asked.append(name)
        return (b._station(name)[1], "") if name == "bottle" else (None, "승인하지 않았습니다")
    res, msg = ft.either(make, "bottle", lambda st: ft.fetch(st, lambda: "", lambda t: None, lambda s: None))
    assert (res, asked) == ("refused", ["bottle", "bottle_lying"]) and "세워 주세요" in msg
    assert not b.arm.log and not b.arm.grips


def test_someone_who_keeps_turning_it_does_not_loop_forever():
    turns = []

    def todo(st):
        turns.append(st)
        raise ft.sp.Turned("병이 누워 있어요. 세워 주세요", "bottle" if st == "bottle_lying" else "bottle_lying")
    assert ft.either(lambda name: (name, ""), "bottle", todo)[0] == "refused" and len(turns) == 3


def test_a_lying_bottle_goes_back_lying():
    b, spots = backend(), []
    assert bring(b, lambda spot, scene: spots.append(spot))[0] == "handed"
    kind = ft.as_it_was("bottle", spots[0], KINDS)
    assert kind == "bottle_lying"
    res, msg = b.undo(kind, spots[0], lambda: "", lambda t: None, lambda s: None, lambda spot, scene: None)
    assert res == "returned", msg
    assert np.hypot(b.at["bottle"][0] - 0.50, b.at["bottle"][1] + 0.05) < 0.03


def test_a_bottle_that_was_stood_up_is_not_put_back_lying():
    b, spots = backend(), []
    assert bring(b, lambda spot, scene: spots.append(spot))[0] == "handed"
    b.cfg["fetch"]["mock"]["lay"], n = {}, len(b.arm.log)
    res, msg = b.undo("bottle_lying", spots[0], lambda: "", lambda t: None, lambda s: None, lambda spot, scene: None)
    assert res == "refused" and "눕혀 주세요" in msg and len(b.arm.log) == n


def test_height_tells_how_it_was_lying():
    up, down = ft.side_pick.Spot(0.6, 0.0, 0.09, 0.0, 0.19, -0.005), ft.side_pick.Spot(0.5, 0.0, 0.03, 0.0, 0.055, -0.005)
    assert ft.as_it_was("bottle", up, KINDS) == "bottle" and ft.as_it_was("bottle", down, KINDS) == "bottle_lying"
    assert ft.as_it_was("cup", up, KINDS) == "cup"


@pytest.mark.parametrize("yaw", [0.0, 0.8, 1.6, 2.4])
def test_the_whole_bottle_is_in_the_picture_for_the_second_look(yaw):
    """바로 위에서 보면 화면 끝에 걸려 두 번 다 못 집었다 (물리 시뮬 2026-12-26: 10번 중 4번)."""
    cfg = fs.thing_config("bottle_lying", moves=False)
    th, top = cfg["things"]["bottle_lying"], fe.fs.TABLE + 0.060
    s = ft.side_pick.Spot(0.55, -0.10, ft.top_pick.grasp_z(fe.fs.TABLE, top, th), yaw, top, fe.fs.TABLE)
    p = ft.top_pick.plan(s, th, cfg)
    px = ft.sp.pixels(ft.side_pick.body.shell(ft.side_pick.post_of(s, th), s.table), fe.fs.K, ft.rp.eye_of(cfg["limits"]["links"])(p.legs["far"][-1]))
    assert px.min(0).min() > 15 and px[:, 0].max() < 848 - 15 and px[:, 1].max() < 480 - 15
    tip = ft.rp.joint_path.frame(p.legs["near"][-1], cfg["limits"]["links"])[0]
    assert np.hypot(tip[0] - s.x, tip[1] - s.y) < 0.002           # 내려갈 때는 바로 위에서


# ── 컵 ──
def cups(lay: str, at):
    c = copy.deepcopy(fs.load_config(fs.config_path(fs.ROOT, "act.yaml")))
    c["fetch"]["mock"].update(fast=60.0, lift_s=0.05, lay={"cup": lay})
    c["fetch"]["mock"]["things"]["cup"] = list(at)
    c["fetch"]["mock"]["put"]["cup"] = [0.48, 0.10, 1.9]
    c["give"].update(after_open_s=0.01)
    return fs.MockBackend(c)


@pytest.mark.parametrize("yaw", [0.3, 1.9, 3.4, 5.1])
def test_a_lying_cup_is_picked_from_above_and_handed_over(yaw):
    b, spots = cups("cup_lying", (0.50, 0.0, yaw)), []
    res, msg = b.run("cup", lambda: "", lambda t: None, lambda s: None, Hold(), lambda spot, scene: spots.append((spot, scene)))
    assert res == "handed", msg
    assert b.world.grips == ["close", "open"]
    (spot, scene), = spots
    assert spot.top - spot.table == pytest.approx(KINDS["cup_lying"]["mid"], abs=0.004) and scene[0]["posture"] == "lying"
    assert np.hypot(spot.x - 0.50, spot.y) < 0.008 and abs((spot.yaw - yaw + np.pi / 2) % np.pi - np.pi / 2) < 0.15
    assert ft.as_it_was("cup", spot, KINDS) == "cup_lying"


def test_a_standing_cup_is_still_picked_from_the_side():
    b, spots = cups("cup", (0.60, 0.05, 0.0)), []
    res, msg = b.run("cup", lambda: "", lambda t: None, lambda s: None, Hold(), lambda spot, scene: spots.append(spot))
    assert res == "handed", msg
    assert spots[0].top - spots[0].table > 0.085 and ft.as_it_was("cup", spots[0], KINDS) == "cup"
    assert spots[0].z - spots[0].table == pytest.approx(KINDS["cup"]["grip"], abs=0.004)


def test_the_standing_cup_is_held_the_way_the_team_tried_on_the_real_arm():
    """cup_side.yaml(팀이 실물로 맞춘 값)과 음성으로 가져올 때의 값이 서로 달라지지 않게."""
    team, c = fs.load_config(fs.config_path(fs.ROOT, "cup_side.yaml")), fs.thing_config("cup", moves=False)
    th, side = c["things"]["cup"], c["side"]
    assert th["grip"] == pytest.approx((team["pose"][2] - team["table"]) / 1000)
    assert th["force_n"] == team["force_n"] and th["hold"] == [v / 1000 for v in team["hold"]]
    assert side["above"] == team["above"] / 1000 and side["floor"] == team["floor"] / 1000
    assert side["give"]["xyz"] == [v / 1000 for v in team["give"]["xyz"]] and c["limits"]["arm_radius"] == team["arm_radius"]
    assert np.degrees(side["tilt"][0]) == pytest.approx(abs(team["pose"][4]) - 90, abs=0.05)


@pytest.mark.parametrize("x,y", [(0.50, 0.0), (0.60, 0.20), (0.70, -0.20)])
def test_the_hand_comes_straight_down_over_the_standing_cup_and_straight_up(x, y):
    c = ft.slow_cfg(fs.thing_config("cup", moves=False))
    th, links = c["things"]["cup"], c["limits"]["links"]
    p = ft.side_pick.plan(ft.side_pick.Spot(x, y, -0.005 + th["grip"], 0.0, 0.089, -0.005), th, c)
    for leg in ("near", "up"):
        tips = np.array([ft.side_pick.joint_path.frame(q, links)[0] for q in p.legs[leg]])
        assert np.ptp(tips[:, :2], axis=0).max() < 0.003 and np.ptp(tips[:, 2]) == pytest.approx(0.080, abs=0.003)


@pytest.mark.parametrize("table", [0.0, -0.005, -0.008, -0.011, -0.014])
def test_a_table_measured_too_low_does_not_push_the_hand_under_its_limit(table):
    """실물 2026-12-27: 책상이 낮게 재지면 "손끝이 허용 범위를 벗어나요", "테이블에 너무 가까워요 (손목)"로 출발하지 않았다."""
    c = fs.thing_config("cup", moves=False)
    th = c["things"]["cup"]
    z = ft.side_pick.grip_z(table, table + 0.094, th)
    assert z >= th["lowest"] > c["limits"]["low"]["min"][2] and z - table <= th["body_z"][1]
    ft.side_pick.plan(ft.side_pick.Spot(0.67, 0.0, z, 0.0, table + 0.094, table), th, c)


def test_the_bottle_is_still_held_in_the_middle_from_the_front():
    c = fs.thing_config("bottle", moves=False)
    assert "above" not in c["side"] and "arm_radius" not in fs.load_config(fs.config_path(fs.ROOT, "side.yaml"))["limits"]
    assert ft.side_pick.grip_z(-0.005, 0.190, c["things"]["bottle"]) == pytest.approx(0.0925)


def test_the_real_arm_refuses_a_cup_until_a_person_approves_it():
    """사람이 true로 바꾸면 이 시험은 그 물건을 건너뛴다."""
    for name in ("cup", "cup_lying"):
        if not KINDS[name].get("approved", True):
            with pytest.raises(ft.top_pick.NotApproved):
                fs.thing_config(name, moves=True)


def test_the_fingertips_stay_above_the_height_that_jammed_the_gripper():
    """누운 컵: 손끝이 테이블 위 3.0cm일 때 그리퍼 안전 오류가 났다 (실물 2026-12-24). 3.9cm는 잡혔다 (2026-12-26)."""
    th = KINDS["cup_lying"]
    assert ft.top_pick.grasp_z(0.0, th["mid"], th) == pytest.approx(0.0385, abs=0.002)


def test_a_put_down_height_just_under_the_workspace_is_lifted_onto_it():
    """실물 2026-12-28: 내려놓을 높이 67mm, 작업 영역 아래 끝 70mm로 컵을 쥔 채 멈췄다. 많이 낮은 것은 올리지 않는다."""
    import fetch_thing
    low = ft.side_pick.Spot(0.65, -0.08, 0.065, 0.0, 0.085, -0.009)
    up = fetch_thing.inside(low, 0.07)
    assert up.z == pytest.approx(0.072) and (up.x, up.y, up.top, up.table) == (low.x, low.y, low.top, low.table)
    for z in (0.04, 0.09):
        spot = ft.side_pick.Spot(0.65, 0.0, z, 0.0, z + 0.02)
        assert fetch_thing.inside(spot, 0.07) is spot
