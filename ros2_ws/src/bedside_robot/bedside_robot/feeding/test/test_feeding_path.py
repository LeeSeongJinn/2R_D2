"""먹여주기의 길과 재는 자세 (계산만, 로봇 없음)."""
import copy
import math
from pathlib import Path

import numpy as np
import pytest

from bedside_core.config import config_path, load_config
from bedside_core.safety import joint_path
from bedside_core.safety import path as people_path
from bedside_robot.feeding import look, path

ROOT = Path(__file__).resolve().parents[6]
C = path.settings(ROOT)
LEGS = path.pick(C)
MID = look.corners(C["seat"]).mean(0)


def facing(deg):
    """로봇 쪽을 마주 보는 얼굴. deg: 과자가 오는 방향."""
    a = math.radians(deg)
    return np.array([-math.cos(a), -math.sin(a), 0.0])


def with_(**kw):
    c = copy.deepcopy(C)
    for k, v in kw.items():
        c[k] = {**c[k], **v}
    return c


def person(mouth, face):
    """입 자리에 맞춰 앉은 사람의 머리와 몸 (people.py가 내는 점들)."""
    up, side = np.array([0, 0, 1.0]), np.array([-face[1], face[0], 0])
    sh = [mouth - face * 0.10 + side * s * 0.18 - up * 0.20 for s in (1, -1)]
    return [("head", mouth - face * 0.09 + up * 0.06), *(("body", p) for p in (*sh, (sh[0] + sh[1]) / 2))]


def test_limits_are_never_looser_than_the_arm():
    act = load_config(config_path(ROOT, "act.yaml"))
    assert C["speed"]["joint"] <= act["speed"]["joint"] and C["speed"]["tip_max"] <= act["speed"]["tip_max"] and C["near_tip"] <= C["speed"]["tip"]
    assert all(C["force"][k] <= act["force"][k] for k in ("down", "travel", "total"))
    assert C["limits"]["forbidden_boxes"] == act["limits"]["forbidden_boxes"]


def test_real_arm_is_off_until_a_person_approves():
    assert C["approved"] is False


@pytest.mark.parametrize("corner", [*look.corners(C["seat"]), MID], ids=str)
def test_every_seat_has_a_way_that_stops_in_front_of_the_mouth(corner):
    out = path.offer(corner, facing(-55), LEGS, C)
    end = out["near"][-1]
    tip = path.tips([end], C)[0]
    assert np.linalg.norm(tip - corner) == pytest.approx(C["stop"]["gap"], abs=0.004)
    every = path.tips(joint_path.split(LEGS["up"][-1], [*out["carry"], *out["near"]], path.STEP), C)
    assert min(np.linalg.norm(p - corner) for p in every) >= C["stop"]["gap"] - C["stop"]["slack"]
    assert path.bad(LEGS["up"][-1], out, C, corner) == ""


def test_person_guard_lets_the_arm_reach_the_stop():
    """처음 설계(손끝에서 과자 끝까지 12cm)로는 사람 감시(팔 굵기까지)가 닿기 전에 세웠다. 지금 길이로는 감시가 늦어도 지나가야 한다."""
    cfg = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "real.yaml"))
    thick, links, face = C["limits"]["arm_radius"], C["limits"]["links"], facing(-55)

    def ok(reach, age):
        """reach: 손끝에서 입까지."""
        q = path.offer(MID, face, LEGS, {**C, "stick": reach - C["stop"]["gap"]})["near"][-1]
        return people_path.check_people(joint_path.bones(q, links), person(MID, face), cfg, age, thick)[0]
    assert ok(C["stick"] + C["stop"]["gap"], 0.3) and not ok(0.36, 0.15)


@pytest.mark.parametrize("mouth, face, word", [
    (MID + [0.5, 0, 0], facing(-55), "자리"),
    (MID, -facing(-55), "로봇 쪽"),
    (MID, np.array([0, 0, 1.0]), "상체"),
    ([np.nan, 0, 0], facing(-55), "입 위치"),
])
def test_refuses(mouth, face, word):
    with pytest.raises(path.NoWay, match=word):
        path.offer(mouth, face, LEGS, C)


def test_box_on_the_way_is_refused():
    c = copy.deepcopy(C)
    near = path.offer(MID, facing(-55), LEGS, C)["near"]
    at = path.tips(near[-1:], C)[0]               # 팔은 안 닿고 과자 끝만 닿는 벽
    c["limits"]["forbidden_boxes"] = [{"name": "벽", "min": (at - 0.01).tolist(), "max": (at + 0.01).tolist()}]
    assert "벽" in path.bad(near[-2], {"near": near[-1:]}, c, MID)


def test_holder_out_of_reach():
    with pytest.raises(path.NoWay):
        path.pick(with_(holder={"at": [1.3, 0.0, 0.17]}))


def test_look_pose_sees_every_seat():
    q = look.way(C)[0]
    hand = np.load(config_path(ROOT, "perception.yaml").parent / "flange_to_cam.npy")
    T = joint_path.camera(q, C["limits"]["links"], hand, load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"])
    assert all(look.sees(T, p) for p in [*look.corners(C["seat"]), MID])
    far = load_config(config_path(ROOT, "perception.yaml"))["mouth"]["range_m"]
    assert all(far[0] < np.linalg.norm(p - T[:3, 3]) < far[1] for p in look.corners(C["seat"]))


def test_no_look_pose_is_refused():
    with pytest.raises(path.NoWay, match="자세"):
        look.way(with_(look={"joints_deg": None}))
