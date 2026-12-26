"""누운 병과 컵: 알아서 위에서 잡고, 선 것은 옆에서 잡는다. 가짜 팔과 만들어 낸 카메라만 쓴다 (로봇을 움직이지 않는다)."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/act"))
import fake_episodes as fe  # noqa: E402
import fake_scene as scene  # noqa: E402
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


# ── 로봇 서버의 컵 (cup_fetch.py). 실제 팔에서 선 컵은 이 길로 간다 ──
class _Still:
    """움직이면 안 되는 팔. 홈에 서 있고 그리퍼는 열려 있다."""

    def __init__(self, cfg):
        self.q = np.array(cfg["start_joints"], float)

    def joints(self):
        return self.q

    def width(self):
        return 0.110


def cup_job(lay: str, at):
    import cup_fetch
    import spot
    from bedside_core.config import config_path, load_config
    cfg = copy.deepcopy(load_config(config_path(fs.ROOT, "act.yaml")))
    vis = fs.ROOT / "vision/config"
    hand = np.load((vis.parent / load_config(vis / "config.yaml")["capture"]["hand_eye_file"]).resolve())
    tcp = load_config(config_path(fs.ROOT, "real.yaml"))["arm"]["tcp_length"]
    arm = _Still(cfg)
    pose = spot.camera_pose(arm.joints(), cfg["limits"]["links"], hand, tcp)
    img, depth, masks = scene.render(pose, [getattr(scene, lay)(*at)])

    class Cam:
        def read(self):
            return img, depth * 1000.0, 0.0

        def depth(self):
            return depth, scene.K

    class Eyes:
        def find(self, _):
            return [SimpleNamespace(label="cup", conf=0.9, mask=masks[0])]
    return cup_fetch.CupFetch(arm, Cam(), Eyes(), cfg, hand, tcp, True)


@pytest.mark.parametrize("yaw", [0.3, 1.9, 3.4, 5.1])
def test_the_side_grasp_never_goes_for_a_lying_cup(yaw):
    """누운 컵도 재어지게 된 뒤로, 재기만 되면 선 컵으로 알고 옆에서 잡으러 갈 수 있었다 (2026-12-26 병합에서 찾음)."""
    with pytest.raises(ft.sp.Turned) as e:
        cup_job("cup_lying", (0.62, 0.0, yaw)).measure(lambda t: None)
    assert e.value.other == "cup_lying"


def test_the_side_grasp_still_measures_a_standing_cup():
    xy = cup_job("cup", (0.62, 0.0, 0.0)).measure(lambda t: None)
    assert np.hypot(xy[0] - 620, xy[1]) < 6
