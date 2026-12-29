"""고정대의 충전기를 카메라로 재고 집기 (tools/act/plug_see.py, plug_trial.py --see). 가짜 카메라와 가짜 팔만 쓴다."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in ("tools/act", "ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot", "ros2_ws/src/bedside_perception", "ros2_ws/src/bedside_vla"):
    sys.path.insert(0, str(ROOT / p))
import fake_scene as sc  # noqa: E402
import plug_see  # noqa: E402
import plug_trial  # noqa: E402

yes = lambda t: True  # noqa: E731


def rig(x=0.43, y=0.17, yaw=0.0):
    cfg, arm, thing = plug_trial.table()
    thing["plug"]["see"]["frames"] = 3
    b = arm.bodies[0]
    b.x, b.y, b.yaw = x, y, yaw
    return cfg, arm, plug_trial.fake_eye(cfg, arm, thing)


@pytest.mark.parametrize("x, y, deg", [(0.43, 0.17, 0), (0.36, 0.14, 30), (0.50, 0.05, 75), (0.45, -0.02, 120), (0.55, 0.15, 160)])
def test_the_place_and_direction_are_measured_from_home(x, y, deg):
    """홈에서는 대략만. 멀면 방향이 7도까지 틀린다. 집기 직전 값은 아래 시험이 본다."""
    cfg, arm, eye = rig(x, y, math.radians(deg))
    o = eye.measure(arm.joints())
    turn = (math.degrees(o.yaw) - deg + 90) % 180 - 90
    assert math.hypot(o.x - x, o.y - y) < 0.006 and abs(turn) < 10 and abs(o.top - 0.103) < 0.004


@pytest.mark.parametrize("x, y, deg", [(0.43, 0.17, 0), (0.36, 0.14, 30), (0.50, 0.05, 75), (0.55, 0.15, 160), (0.626, -0.061, 4)])
def test_it_is_picked_and_put_back_where_it_was(x, y, deg):
    cfg, arm, eye = rig(x, y, math.radians(deg))
    run, b = plug_trial.seen_run(cfg, arm, eye), arm.bodies[0]
    assert plug_trial.trial(run, "hold", yes)[0] == "ok"
    turn = (math.degrees(run.spot.yaw) - deg + 90) % 180 - 90
    assert math.hypot(run.spot.x - x, run.spot.y - y) < 0.002 and abs(turn) < 4 and abs(run.spot.top - 0.103) < 0.003      # 집기 직전에 다시 잰 값
    assert math.hypot(b.x - x, b.y - y) < 0.002 and arm.got is None
    assert np.abs(arm.joints() - np.array(cfg["start_joints"])).max() < 0.01


@pytest.mark.parametrize("by, res", [(0.012, "ok"), (0.045, "missed")])
def test_a_holder_moved_after_the_first_look(by, res):
    """조금 옮겨졌으면 다시 잰 자리로 가고, 많이 옮겨졌으면 집지 않고 홈으로 온다."""
    cfg, arm, eye = rig()
    run = plug_trial.seen_run(cfg, arm, eye)
    arm.bodies[0].y += by
    arm.bodies[-1].y += by
    got, msg = plug_trial.trial(run, "hold", yes)
    assert got == res, msg
    assert bool(run.r.closed_at) == (res == "ok")


@pytest.mark.parametrize("off", [-18, 18])
def test_a_wrong_direction_from_home_is_corrected_before_gripping(off, monkeypatch):
    """실물 2026-12-29: 멀리 두면 홈에서 잰 방향이 18도까지 튄다. 가까이에서 다시 잰 방향으로 집는다."""
    cfg, arm, eye = rig(0.626, -0.061, math.radians(4))
    true, bad = eye.measure, []

    def once(q, rough=False):
        o = true(q, rough)
        if rough:
            o.yaw = (o.yaw + math.radians(off)) % math.pi
            bad.append(1)
        return o
    monkeypatch.setattr(eye, "measure", once)
    run = plug_trial.seen_run(cfg, arm, eye)
    assert plug_trial.trial(run, "hold", yes)[0] == "ok" and len(bad) == 1
    assert abs((math.degrees(run.spot.yaw) - 4 + 90) % 180 - 90) < 4


def _white(b):
    b.parts = [(*p[:5], (240, 222, 212)) for p in b.parts]


def _change(arm, what: str) -> None:
    b = arm.bodies[0]
    if what == "없음":
        b.x = 1.5
    elif what == "두 개":
        other = sc.adapter(b.x + 0.12, b.y, 0.3, 0.0)
        other.up = b.up
        arm.bodies.append(other)
    elif what == "높은 블록":
        arm.bodies[-1] = sc.blocks(b.x, b.y, b.yaw, 0.088)
    elif what == "멀티탭에 꽂힘":
        s = arm.bodies[1]
        s.x, s.y = b.x, b.y
        _white(s)
        arm.bodies.pop()


@pytest.mark.parametrize("what", ["없음", "두 개", "높은 블록", "멀티탭에 꽂힘"])
def test_it_refuses_when_unsure(what):
    cfg, arm, eye = rig()
    _change(arm, what)
    with pytest.raises(plug_see.Unsure):
        eye.measure(arm.joints())


def test_frames_that_disagree_are_not_used():
    _, arm, eye = rig()
    a = eye.measure(arm.joints())
    far = plug_see.Seen(a.x + 0.006, a.y, a.yaw, a.top, a.fit, a.around, a.outline)
    with pytest.raises(plug_see.Unsure):
        plug_see.middle([a, far], eye.thing)
    turned = plug_see.Seen(a.x, a.y, (a.yaw + math.pi - 0.02) % math.pi, a.top, a.fit, a.around, a.outline)      # 0도와 179도는 같은 방향이다
    plug_see.middle([a, turned], eye.thing)
    odd = plug_see.Seen(a.x, a.y, a.yaw + math.radians(12), a.top, a.fit, a.around, a.outline)
    plug_see.middle([a, a, odd], eye.thing, rough=True)
    with pytest.raises(plug_see.Unsure):                       # 집기 직전에는 받지 않는다
        plug_see.middle([a, a, odd], eye.thing)
