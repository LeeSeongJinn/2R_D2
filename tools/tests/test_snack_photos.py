"""과자 학습 사진 촬영 (tools/act/snack_photos.py). 가짜 팔과 그린 사진만 쓴다."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/act"))
import snack_photos as t  # noqa: E402
from bedside_robot.act_mock import MockJointArm  # noqa: E402

PHOTO = {**t.load_config(ROOT / "tools/config/snack_photos.yaml"), "settle_s": 0.0}
HAND = np.load(t.config_path(ROOT, "perception.yaml").parent / "flange_to_cam.npy")
TCP = t.load_config(t.config_path(ROOT, "real.yaml"))["arm"]["tcp_length"]


def setup(at=(0.47, -0.05)):
    c = t.path.settings(ROOT)
    for s in (c["speed"], c["speed"]["low"]):
        s["tip_max"] = 1e9
    f = t.Photos(MockJointArm(c["start_joints"], fast=600.0), c, None, PHOTO, HAND, TCP)
    f.cam = t.Drawn(f.arm, f.eye, at)
    return f


@pytest.mark.parametrize("place", PHOTO["places"], ids=lambda p: str(p["at"]))
def test_every_place_has_sixteen_stops_that_look_at_the_snack(place):
    f = setup(place["at"])
    at = f.spot()
    assert np.hypot(at[0] - place["at"][0], at[1] - place["at"][1]) < 0.02
    stops = f.tour(at)
    assert len(stops) == 16 and stops[-1][0] is None and {w["side"] for w, _ in stops[:-1]} == {"top", "left", "right"}
    for w, q in stops[:-1]:
        K, T = f.eye(q)
        p = (np.array([*at, 0.03]) - T[:3, 3]) @ T[:3, :3]
        u, v = (K @ (p / p[2]))[:2]
        assert abs(u - 424) < 5 and abs(v - 240) < 5 and 0.25 < p[2] < 0.65      # 화면 가운데
        assert (T[1, 3] - at[1]) * {"left": 1, "right": -1, "top": 0}[w["side"]] >= 0      # +y가 왼쪽
    assert not f.arm.log and not f.arm.grips


@pytest.mark.parametrize("place", PHOTO["places"], ids=lambda p: str(p["at"]))
def test_a_round_saves_sixteen_and_never_uses_the_gripper(tmp_path, place):
    f = setup(place["at"])
    at = f.spot()
    res, msg = f.round(tmp_path / "place1_x", PHOTO["places"][0], at, f.tour(at), lambda: "")
    assert res == "ok", msg
    assert all(g["limit_n"] == f.c["empty"]["n"] and g["tip"][2] >= PHOTO["min_tip"] - 1e-3 for g in f.trace)      # 모든 구간이 높은 빈손 이동 (feeding.yaml empty)
    metas = sorted((tmp_path / "place1_x").glob("*/meta.json"))
    assert len(metas) == 16 and json.loads(metas[0].read_text())["stop"]["side"] == "home" and f._home() and not f.arm.grips
    assert [n for n, _ in t.left(tmp_path, PHOTO["places"])] == [2, 3, 4, 5]


def test_stopping_keeps_the_arm_there_and_does_not_count_the_round(tmp_path):
    f, n = setup(), [0]
    at = f.spot()
    stops = f.tour(at)

    def watch():
        n[0] += 1
        return "사람이 멈춤" if len(f.done) >= 3 else ""
    res, msg = f.round(tmp_path / "place1_x", PHOTO["places"][0], at, stops, watch)
    assert res == "halted" and "사람이 멈춤" in msg and not f._home() and len(t.left(tmp_path, PHOTO["places"])) == 5
    assert f.recover(lambda text: True, lambda: "") and f._home()


def test_outside_the_table_is_covered():
    f = setup()
    K, T = f.eye(np.asarray(f.c["start_joints"], float))
    gone = t.off_table((480, 848), K, T, PHOTO["table"])
    for (x, y), out in {(0.47, -0.05): False, (0.70, 0.30): False, (1.0, 0.0): True, (0.5, -0.40): True}.items():
        p = (np.array([x, y, 0.0]) - T[:3, 3]) @ T[:3, :3]
        u, v = (K @ (p / p[2]))[:2]
        if 0 <= u < 848 and 0 <= v < 480:
            assert gone[int(v), int(u)] == out, (x, y)


def test_nothing_or_two_things_do_not_start():
    f = setup()
    K, T = f.eye(f.arm.joints())
    with pytest.raises(t.path.NoWay, match="찾지 못했"):
        t.rough(np.zeros((480, 848), np.uint16), K, T, f.c["plate"]["area"], PHOTO["find"])
    a, b = t.Drawn(f.arm, f.eye, (0.42, -0.12)).read()[1], t.Drawn(f.arm, f.eye, (0.53, 0.03)).read()[1]
    with pytest.raises(t.path.NoWay, match="다른 것"):
        t.rough(np.minimum(a, b), K, T, f.c["plate"]["area"], PHOTO["find"])
