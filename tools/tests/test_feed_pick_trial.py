"""과자 집기 시험 프로그램 (tools/act/feed_pick_trial.py). 가짜 팔만 쓴다."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/act"))
import feed_pick_trial as t  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot.act_mock import MockJointArm  # noqa: E402

PLATE = {"at": [0.44, -0.01], "radius": 0.09, "top": 0.0}


def setup(width=0.010, yaw=10.0):
    c = t.path.settings(ROOT)
    c["loop"].update(poll_s=0.002, start_wait_s=0.02)
    c["find"].update(wait_s=0.0, tell_s=0.0)
    for s in (c["speed"], c["speed"]["low"]):
        s["tip_max"] = 1e9
    arm = MockJointArm(c["start_joints"], held_width=width, fast=600.0)
    return t.PickTrial(arm, c, None, find=lambda: (0.44, -0.01, yaw, PLATE)), arm      # approved는 false 그대로


def slow():
    """힘을 보는 시험용. 가짜 팔이 너무 빠르면 PC가 바쁠 때 힘을 한 번도 안 읽고 구간이 끝난다."""
    f, arm = setup()
    f.c["loop"]["start_wait_s"], arm.fast = 1.0, 20.0
    return f, arm


def home(f, arm):
    return np.abs(arm.joints() - f.c["start_joints"]).max() < 0.02 and arm.width() > 0.09


def tips(arm, f):
    return np.array([joint_path.frame(q, f.c["limits"]["links"])[0] for _, pts, _ in arm.log for q in pts])


def test_picks_lifts_puts_back_and_never_goes_to_the_person():
    f, arm = setup()
    assert f.trial(lambda: "")[0] == "ok"
    assert arm.grips == ["close", "open"] and home(f, arm)
    assert tips(arm, f)[:, 0].max() < 0.60                   # 사람은 x 1.14m부터


def test_hover_never_goes_down_or_closes():
    f, arm = setup()
    assert f.trial(lambda: "", "hover")[0] == "ok"
    assert arm.grips == [] and home(f, arm) and tips(arm, f)[:, 2].min() > f.c["grip_at"][2] + 0.09


@pytest.mark.parametrize("width", [0.001, 0.030])
def test_nothing_or_something_else_in_the_hand_is_let_go_there(width):
    f, arm = setup(width)
    res, msg = f.trial(lambda: "")
    assert res == "missed" and "쥐지 못" in msg and arm.grips[-1] == "open" and home(f, arm)


def test_stops_where_it_is_when_told_and_comes_back_after_asking():
    f, arm = setup()
    n = iter(range(10 ** 9))
    res, msg = f.trial(lambda: "사람이 멈춤" if next(n) > 3 else "")
    assert (res, msg) == ("halted", "사람이 멈춤 (단계: scan)") and arm.stops and not home(f, arm)
    assert not f.recover(lambda text: False, lambda: "") and f.recover(lambda text: True, lambda: "") and home(f, arm)


def test_refuses_a_direction_it_cannot_hold():
    f, arm = setup(yaw=-18.0)
    res, msg = f.trial(lambda: "")
    assert res == "missed" and "돌려" in msg and arm.grips == [] and home(f, arm)


def test_scan_only_measures_from_above_and_comes_home():
    f, arm = setup()
    at, find = [], f.find
    f.find = lambda: (at.append(arm.joints()), find())[1]
    assert f.trial(lambda: "", "scan")[0] == "ok" and arm.grips == [] and home(f, arm)
    p = joint_path.frame(at[0], f.c["limits"]["links"])[0]
    assert len(at) == 1 and np.allclose(p, f.c["scan"]["at"], atol=0.005) and tips(arm, f)[:, 2].min() > 0.20


def test_the_whole_area_is_in_view_from_the_scan_place():
    from bedside_core.config import config_path, load_config
    from bedside_perception import snack
    f, _ = setup()
    hand = np.load(config_path(ROOT, "perception.yaml").parent / "flange_to_cam.npy")
    T = joint_path.camera(f.way()[-1], f.c["limits"]["links"], hand, load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"])
    K = np.array([[612.0, 0, 424], [0, 612.0, 240], [0, 0, 1]])
    assert all(snack.area_in_view(f.c["plate"]["area"], z, K, T, (848, 480), 40) for z in (-0.005, 0.045))


def test_a_lost_camera_at_the_scan_place_means_home():
    f, arm = setup()

    def lost():
        raise RuntimeError("카메라 사진이 오지 않아요")
    f.find = lost
    assert f.trial(lambda: "") == ("missed", "카메라 사진이 오지 않아요") and arm.grips == [] and home(f, arm)


def test_measures_again_above_the_snack_and_follows_a_small_move():
    f, arm = setup()
    f.near = lambda at: (at[0] + 0.012, at[1] - 0.008, 12.0, {"at": at, "radius": 0.09, "top": 0.03})      # 가까이서 잰 높이는 쓰지 않는다
    assert f.trial(lambda: "")[0] == "ok" and home(f, arm)
    low = tips(arm, f)[tips(arm, f)[:, 2].argmin()]
    assert np.allclose(low, [0.452, -0.018, 0.045], atol=0.004)


def test_goes_home_without_gripping_when_it_moved_too_far():
    f, arm = setup()

    def gone(at):
        raise t.path.NoWay("과자가 둘 수 있는 곳 밖에 있어요")
    f.near = gone
    res, msg = f.trial(lambda: "")
    assert res == "missed" and "다시 재지" in msg and arm.grips == [] and home(f, arm)


def test_a_gripper_error_stops_there_and_can_come_back():
    f, arm = setup()
    close = arm.close_gripper

    def broken():
        close()
        raise t.RobotError("그리퍼 안전 오류")
    arm.close_gripper = broken
    assert f.trial(lambda: "") == ("halted", "그리퍼 안전 오류 (단계: down)") and f.done
    assert f.recover(lambda text: True, lambda: "") and home(f, arm)


class Reg:
    """늘 '움직이는 중'이라고 답하는 그리퍼. 폭은 3초쯤 줄다가 10mm에서 멈춘다."""

    def __init__(self):
        self.t0 = t.time.monotonic()

    def write_register(self, reg, val, device_id=0):
        return type("R", (), {"isError": lambda s: False})()

    def read_holding_registers(self, reg, count=1, device_id=0):
        w = max(100, 1000 - int((t.time.monotonic() - self.t0) * 900))
        return type("R", (), {"isError": lambda s: False, "registers": [w if reg == 275 else 1]})()


def test_closing_has_no_time_limit_but_ends_when_the_width_is_still():
    from bedside_robot.rg2 import Rg2
    g = {"unit": 65, "force_n": 5, "settle_s": 0.01, "poll_s": 0.02, "width_close": 0.0, "width_open": 0.1, "close_timeout_s": 0.3, "cmd_timeout_s": 0.3, "holding_min": 0.005}
    with pytest.raises(t.RobotError, match="시간 초과"):
        Rg2(g, Reg()).close()                                # 다른 물건은 그대로
    r = Rg2({**g, "close_still_s": 0.3}, Reg())
    assert r.close() and r.width() == 0.010
    with pytest.raises(t.RobotError, match="시간 초과"):
        Rg2(g, Reg()).open()
    Rg2({**g, "close_still_s": 0.3}, Reg()).open()            # 여는 것도 (실물 2026-12-28: 3초에 폭 67.6mm)


STUCK = [-0.06602167338132858, 0.2971002459526062, 1.7094323635101318, -1.8903934687841684e-05, 1.1351470947265625, 1.5533573627471924]


def test_goes_straight_up_then_home_from_where_the_gripper_error_left_it():
    """실물 2026-12-28: 과자를 쥐던 자리에서 끝나, 티슈용 관절 범위로는 홈에 못 갔다 (5번 관절 65도)."""
    f, arm = setup()
    arm.q = np.array(STUCK)
    start = joint_path.frame(arm.q, f.c["limits"]["links"])[0]
    assert start[2] < 0.05 and f.go_home(lambda: "") == "" and home(f, arm)
    p = tips(arm, f)
    first = p[p[:, 2] < 0.24]
    assert np.linalg.norm(first[:, :2] - start[:2], axis=1).max() < 0.005 and p[:, 2].min() >= start[2] - 0.002


def test_going_home_stops_when_told():
    f, arm = setup()
    arm.q = np.array(STUCK)
    assert f.go_home(lambda: "사람이 멈춤") == "사람이 멈춤" and not home(f, arm)


def test_writes_down_where_and_how_hard_it_touched():
    f, arm = slow()

    def force():
        z = joint_path.frame(arm.q, f.c["limits"]["links"])[0][2]
        return np.array([0.0, 0.0, 12.0 if arm.w > 0.05 and z < 0.08 else 0.0])      # 내려가다 닿음
    arm.force = force
    res, msg = f.trial(lambda: "")
    assert res == "halted" and "닿은" in msg and "단계: down" in msg
    assert f.trace[-1]["leg"] == "down" and f.trace[-1]["peak_n"] == 12.0 and f.trace[-1]["tip"][2] < 0.09 and arm.force is force


def pushed(arm, n, when):
    """움직이는 동안 when()이면 n[N]만큼 힘이 달라진 것처럼."""
    arm.force = lambda: np.array([0.0, 0.0, n if arm.path is not None and when() else 0.0])


@pytest.mark.parametrize("n, ok", [(15.0, True), (25.0, False)])
def test_moving_with_an_empty_hand_allows_20N(n, ok):
    f, arm = slow()
    high = lambda: joint_path.frame(arm.q, f.c["limits"]["links"])[0][2] > 0.20
    pushed(arm, n, high)
    before = f.c["force"]
    res, msg = f.trial(lambda: "")
    assert (res == "ok") == ok, msg
    assert f.c["force"] == before and before["travel"] == 10 and before["down"] == 8


def test_near_or_holding_the_snack_keeps_the_low_limit():
    f, arm = slow()
    pushed(arm, 12.0, lambda: arm.w < 0.05)                   # 과자를 쥔 채
    res, msg = f.trial(lambda: "")
    assert res == "halted" and "단계: up" in msg
    f, arm = slow()
    pushed(arm, 9.0, lambda: joint_path.frame(arm.q, f.c["limits"]["links"])[0][2] < 0.10)      # 내려가는 중
    res, msg = f.trial(lambda: "")
    assert res == "halted" and "단계: down" in msg


def test_going_home_from_a_high_place_is_not_stopped_by_12N():
    f, arm = slow()
    arm.q = f.way()[-1].copy()
    pushed(arm, 12.3, lambda: True)
    assert f.go_home(lambda: "") == "" and home(f, arm)


def test_goes_2cm_less_deep_and_counts_it_in_the_stop_distance():
    """실물 2026-12-28: 예상보다 깊게 잡는다. 덜 내려가되, 과자의 아래 끝 자리는 그대로여야 한다."""
    c = t.path.settings(ROOT)
    old = t.path.snack_settings({**c, "snack": {**c["snack"], "tip_deeper": 0.0}})
    assert c["grip_at"][2] - old["grip_at"][2] == pytest.approx(0.020) and c["stick"] - old["stick"] == pytest.approx(0.020)
    assert c["grip_at"][2] - c["stick"] == pytest.approx(old["grip_at"][2] - old["stick"])
