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
START = path.rise(LEGS["up"][-1], C)[-1]           # 과자를 들고 손을 눕혀 올라온 재는 자세
MID = look.corners(C["seat"]).mean(0)
AZ = math.degrees(math.atan2(MID[1], MID[0]))      # 받침에서 seat 가운데 쪽. 얼굴은 이쪽을 마주 본다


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
    edge = [b for b in act["limits"]["forbidden_boxes"] if path._edge(b)]       # 책상 앞 끝 너머 구역만 윗면을 0.46으로 (사용자 결정 2026-12-28). 다른 구역은 그대로
    assert len(edge) == 1 and len(C["limits"]["forbidden_boxes"]) == len(act["limits"]["forbidden_boxes"])
    for a, b in zip(act["limits"]["forbidden_boxes"], C["limits"]["forbidden_boxes"]):
        assert b == a if not path._edge(a) else (b["min"] == a["min"] and b["max"][:2] == a["max"][:2] and b["max"][2] == 0.46)


def test_a_person_approved_feeding_for_the_real_arm():
    assert C["approved"] is True                         # 2026-12-30 사용자 결정. false일 때 거부하는 것은 test_feeding_run.py가 본다


@pytest.mark.parametrize("corner", [*look.corners(C["seat"]), MID], ids=str)
def test_every_seat_has_a_way_that_stops_in_front_of_the_mouth(corner):
    out = path.offer(corner, facing(AZ), START, C)
    end = out["near"][-1]
    tip = path.tips([end], C)[0]
    assert np.linalg.norm((tip - corner)[:2]) == pytest.approx(C["stop"]["gap"], abs=0.004)     # 앞뒤로 gap. 입이 높으면 과자 끝이 그만큼 낮다
    assert np.linalg.norm(tip - corner) >= C["stop"]["gap"] - 0.004
    assert joint_path.frame(end, C["limits"]["links"])[0][2] <= C["limits"]["high"]["max"][2]
    every = path.tips(joint_path.split(START, [*out["carry"], *out["near"]], path.STEP), C)
    assert min(np.linalg.norm(p - corner) for p in every) >= C["stop"]["gap"] - C["stop"]["slack"]
    assert path.bad(START, out, C, corner) == ""


def test_fixed_camera_guard_stops_a_hand_held_snack_short():
    """고정 카메라 사람 감시(팔 굵기까지)는 손끝에서 입까지 36cm보다 가까우면 세운다 (홀더+대롱 46cm일 때는 지나갔다).
    과자를 직접 쥐면 31cm(stick 13 + gap 18)라 이 감시로는 입 앞에 닿기 전에 선다. 손목 카메라 감시로 바꾸기 전까지는 그렇다 (2026-12-28)."""
    cfg = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "real.yaml"))
    thick, links, face = C["limits"]["arm_radius"], C["limits"]["links"], facing(AZ)

    def ok(reach, age):
        """reach: 손끝에서 입까지."""
        q = path.offer(MID, face, START, {**C, "stick": reach - C["stop"]["gap"]})["near"][-1]
        return people_path.check_people(joint_path.bones(q, links), person(MID, face), cfg, age, thick)[0]
    assert C["stick"] + C["stop"]["gap"] < 0.36 and not ok(C["stick"] + C["stop"]["gap"], 0.3)


@pytest.mark.parametrize("mouth, face, word", [
    (MID + [0.5, 0, 0], facing(AZ), "자리"),
    (MID, -facing(AZ), "로봇 쪽"),
    (MID, np.array([0, 0, 1.0]), "상체"),
    ([np.nan, 0, 0], facing(AZ), "입 위치"),
])
def test_refuses(mouth, face, word):
    with pytest.raises(path.NoWay, match=word):
        path.offer(mouth, face, START, C)


def test_box_on_the_way_is_refused():
    c = copy.deepcopy(C)
    near = path.offer(MID, facing(AZ), START, C)["near"]
    at = path.tips(near[-1:], C)[0]               # 팔은 안 닿고 과자 끝만 닿는 벽
    c["limits"]["forbidden_boxes"] = [{"name": "벽", "min": (at - 0.01).tolist(), "max": (at + 0.01).tolist()}]
    assert "벽" in path.bad(near[-2], {"near": near[-1:]}, c, MID)


def test_snack_out_of_reach():
    with pytest.raises(path.NoWay):
        path.pick(path.snack_settings(C, (1.3, 0.0)))


def test_the_snack_is_lifted_straight_off_the_plate():
    """쥔 뒤 아래 끝이 접시보다 clear만큼 위로 올 때까지 똑바로 든다. 그 뒤에야 손을 눕힌다."""
    links = C["limits"]["links"]
    tips = [joint_path.frame(q, links)[0] for q in LEGS["up"]]
    assert np.abs(np.array(tips)[:, :2] - C["grip_at"][:2]).max() < 0.005
    end = path.tips(LEGS["up"][-1:], C)[0]
    assert end[2] >= C["plate"]["top"] + C["snack"]["clear"] - 0.003
    assert path.bad(LEGS["up"][-1], {"rise": path.rise(LEGS["up"][-1], C)}, C) == ""


def test_look_pose_sees_every_seat():
    q = look.way(C)[-1]
    hand = np.load(config_path(ROOT, "perception.yaml").parent / "flange_to_cam.npy")
    T = joint_path.camera(q, C["limits"]["links"], hand, load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"])
    assert all(look.sees(T, p) for p in [*look.corners(C["seat"]), MID])
    far = load_config(config_path(ROOT, "perception.yaml"))["mouth"]["range_m"]
    assert all(far[0] < np.linalg.norm(p - T[:3, 3]) < far[1] for p in look.corners(C["seat"]))


def test_no_look_pose_is_refused():
    with pytest.raises(path.NoWay, match="자세"):
        look.way(with_(look={"joints_deg": None, "rise": None}))


def test_the_carry_rises_before_going_forward():
    """대각선으로 곧게 가면 6번 관절이 한계를 넘는다 (tools/sim/feed_front.py). 홀더 위에서 먼저 올린다."""
    out, links = path.offer(MID, facing(AZ), START, C), C["limits"]["links"]
    p0 = joint_path.frame(START, links)[0]
    tips = [joint_path.frame(q, links)[0] for q in out["carry"]]
    high = max(p[2] for p in tips)
    top = next(i for i, p in enumerate(tips) if p[2] > high - 0.002)
    assert np.abs(tips[top][:2] - p0[:2]).max() < 0.01        # 가장 높이 오를 때까지 홀더 위에 있다
    assert high >= p0[2] - 1e-3
    assert tips[-1][2] == pytest.approx(tips[top][2], abs=0.005)


def test_a_high_mouth_keeps_the_hand_under_the_height_limit():
    hi = MID + [0, 0, 0.04]
    end = path.offer(hi, facing(AZ), START, C)["near"][-1]
    tip = path.tips([end], C)[0]
    assert joint_path.frame(end, C["limits"]["links"])[0][2] <= C["limits"]["high"]["max"][2] - C["stop"]["below_top"] + 1e-3
    assert hi[2] - tip[2] > 0.05                               # 과자 끝은 입보다 낮다


def test_look_pose_keeps_the_arm_away_from_a_seated_person():
    """재러 가는 자세에서 사람 감시(팔 굵기까지)가 세우지 않는다. 물리 시뮬에서 52cm 자세는 12번 중 3번 섰다 (2026-12-28)."""
    cfg = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "real.yaml"))
    q, links = look.way(C)[-1], C["limits"]["links"]
    for corner in look.corners(C["seat"]):
        for deg in (AZ - 15, AZ, AZ + 15):
            assert people_path.check_people(joint_path.bones(q, links), person(corner, facing(deg)), cfg, 0.3, C["limits"]["arm_radius"])[0]


def test_a_found_snack_is_picked_where_it_stands():
    """카메라로 찾은 자리와 방향으로 쥔다 (RF-DETR. 초코바 학습은 나중, 2026-12-28)."""
    c = path.snack_settings(C, (C["plate"]["at"][0] + 0.02, C["plate"]["at"][1] - 0.02), 10.0)
    legs, links = path.pick(c), C["limits"]["links"]
    p, r = joint_path.frame(legs["down"][-1], links)
    assert np.linalg.norm(p - c["grip_at"]) < 0.003 and r[2, 2] < -0.99
    assert math.degrees(math.atan2(r[1, 1], r[0, 1])) == pytest.approx(10.0, abs=1.0)    # 카메라 쪽(y)이 쥘 방향


def test_at_the_mouth_only_the_wrist_turns():
    """입 앞에 선 뒤 6번 관절만 90도 돌려 과자의 넓은 면을 가로로 (사용자 2026-12-28). 과자 끝은 제자리, 사람 쪽으로 다가가지 않는다."""
    mouth = MID
    out = path.offer(mouth, facing(math.degrees(math.atan2(mouth[1], mouth[0]))), START, C)
    q0, q1 = out["near"][-1], out["turn"][-1]
    assert np.allclose(q0[:5], q1[:5]) and abs(abs(math.degrees(q1[5] - q0[5])) - C["stop"]["turn_deg"]) < 1e-6
    links = C["limits"]["links"]
    tips = [path.tips([q], C)[0] for q in [q0, *out["turn"]]]
    assert max(np.linalg.norm(t - tips[0]) for t in tips) < 0.001          # 손끝점이 손목 축에서 아주 조금 벗어나 0.05mm쯤 움직인다
    x0, x1 = joint_path.frame(q0, links)[1][:, 0], joint_path.frame(q1, links)[1][:, 0]
    assert abs(x0[2]) < 0.2 and abs(x1[2]) > 0.95                 # 닫히는 방향이 가로에서 세로로 → 넓은 면이 가로
