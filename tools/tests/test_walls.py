"""벽·기기 자리(common.yaml forbidden_boxes)를 실제 팔을 움직이는 프로그램이 모두 읽고, 튀어나온 카메라까지 보는지. 로봇 없음."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/act"))
import fake_episodes as fe  # noqa: E402
import fetch_server as srv  # noqa: E402
import fetch_thing as ft  # noqa: E402
import real_trial as rt  # noqa: E402
import record_pick as rp  # noqa: E402
import sweep  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot import side_pick, top_pick  # noqa: E402
from bedside_robot.act_mock import MockJointArm  # noqa: E402

WALL = {"name": "벽", "min": [-0.6, 0.27, -0.005], "max": [1.0, 0.32, 1.2]}


def test_the_camera_side_counts_when_choosing_a_way():
    """충전기를 집을 때 손끝은 벽에서 12cm 떨어져 있어도 카메라가 닿는 자리 (시뮬에서 119N으로 부딪힌 자리)."""
    cfg = srv.thing_config("charger", moves=False)
    thing, top = cfg["things"]["charger"], fe.fs.TABLE + fe.MAKE["charger"](0, 0, 0).height
    spot = side_pick.Spot(0.44, 0.15, top_pick.grasp_z(fe.fs.TABLE, top, thing), 1.2, top)
    top_pick.plan(spot, thing, cfg)
    cfg["limits"]["forbidden_boxes"] = [WALL]
    with pytest.raises(side_pick.NoWay, match="금지 구역"):
        top_pick.plan(spot, thing, cfg)


def rightmost(p, hand, cfg) -> float:
    """건네러 가서 홈까지 오는 동안 그리퍼·손목·카메라가 가장 오른쪽으로 나가는 y."""
    there = hand.there(p.legs["up"][-1], cfg)
    ys = []
    for q in np.concatenate([np.atleast_2d(v) for v in (there, *hand.home(there[-1], cfg))]):
        at, rot = joint_path.frame(q, cfg["limits"]["links"])
        ys += [(np.array([[x, y, z] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])]) @ rot.T + at)[:, 1].min() for bs in cfg["body"].values() for a, b in bs]
    return min(ys)


@pytest.mark.parametrize("label", ["charger", "cup"])
def test_carrying_and_going_home_look_at_the_camera_too(label, monkeypatch):
    """건네러 가는 길과 돌아오는 길에서 카메라·손목만 벽에 닿는 경우."""
    make = srv.thing_config

    def one_place(*a, **k):                                             # 아래 두 곳이 같은 자리 하나를 보게 한다. 넓힌 area의 구석에는 길이 없다
        c = make(*a, **k)
        c["side"]["area"] = {"r": [{"charger": 0.38, "cup": 0.55}[label], 0.60], "y": 0.20}
        return c
    monkeypatch.setattr(srv, "thing_config", one_place)
    out, ways, _ = sweep.sweep(label, 1, 1, (0.0,))
    assert ways == 1
    cfg = ft.slow_cfg(srv.thing_config(label, moves=False))
    thing, top, up = cfg["things"][label], ft.top_pick.from_top(cfg["things"][label]), fe.fs.TABLE + fe.MAKE[label](0, 0, 0).height
    a = cfg["side"]["area"]
    r, y = a["r"][0] + 0.005, -a["y"] * 0.95
    spot = side_pick.Spot(float(np.sqrt(r * r - y * y)), y, top_pick.grasp_z(fe.fs.TABLE, up, thing) if top else side_pick.grip_z(fe.fs.TABLE, up, thing), 0.0, up)
    p = (top_pick if top else side_pick).plan(spot, thing, cfg)
    hand = ft.Straight() if top else ft.Sideways()
    assert hand.lifted(p, cfg) == ""
    far = min(v[0][1] for n, v in out.items() if n != "팔")
    arm = out["팔"][0][1]
    cfg["limits"]["forbidden_boxes"] = [{"name": "벽", "min": [-0.6, -2.0, -0.005], "max": [1.0, far + 0.01, 1.2]}]
    if far < arm - 0.02:                                               # 팔 선은 안 닿고 튀어나온 것만 닿을 때
        assert "금지 구역" in (hand.lifted(p, cfg) or "") or rightmost(p, hand, cfg) > far + 0.01      # 컵은 손을 돌려 벽을 피하는 길이 있다
    cfg["limits"]["forbidden_boxes"][0]["max"][1] = min(far, arm) - 0.03
    assert hand.lifted(p, cfg) == ""


def test_home_from_above_does_not_swing_the_camera_into_a_wall(monkeypatch):
    cfg = srv.thing_config("charger", moves=False)
    thing, top = cfg["things"]["charger"], fe.fs.TABLE + fe.MAKE["charger"](0, 0, 0).height
    p = top_pick.plan(side_pick.Spot(0.44, 0.15, top_pick.grasp_z(fe.fs.TABLE, top, thing), 1.2, top), thing, cfg)
    arm = MockJointArm(p.legs["up"][-1], fast=30)
    cfg["limits"]["forbidden_boxes"] = [WALL]
    monkeypatch.setattr(rt, "go", lambda *a: pytest.fail("출발하면 안 된다"))
    assert "금지 구역" in rt.go_home(arm, cfg, srv._Watch(lambda: ""))


def test_every_program_that_moves_the_arm_reads_the_walls(monkeypatch, capsys):
    """2026-12-24 19:19에 부딪힌 record_pick.py는 벽 자리를 적어도 읽지 않았다."""
    load, box = srv.load_config, dict(WALL)
    fake = lambda *p: {**load(*p), "forbidden_boxes": [box]} if p[0].name == "common.yaml" else load(*p)  # noqa: E731
    for m in (srv, rt, rp):
        monkeypatch.setattr(m, "load_config", fake)

    class Stop(Exception):
        pass
    got = {}

    def seen(cfg, *a):
        got["cfg"] = cfg
        raise Stop
    monkeypatch.setattr(rt, "connect", seen)
    monkeypatch.setattr(rt, "pick_model", lambda *a: {"name": "x", "version": 0})
    monkeypatch.setattr(rt, "PolicyClient", lambda *a: None)
    monkeypatch.setattr(sys, "argv", ["real_trial.py"])
    with pytest.raises(Stop):
        rt.main()
    assert box in got["cfg"]["limits"]["forbidden_boxes"]

    def camera():
        got["cam"] = sys._getframe(1).f_locals["cfg"]
        raise Stop
    monkeypatch.setattr(rp, "topic_camera", camera)
    monkeypatch.setattr(sys, "argv", ["record_pick.py", "--check", "--thing", "bottle"])
    with pytest.raises(Stop):
        rp.main()
    assert box in got["cam"]["limits"]["forbidden_boxes"]
    assert "벽을 모릅니다" not in capsys.readouterr().out


def test_it_says_so_when_no_wall_is_written(monkeypatch, capsys):
    load = rt.load_config
    for v, said in ((None, True), ([], False)):
        monkeypatch.setattr(rt, "load_config", lambda *p, v=v: {**load(*p), "forbidden_boxes": v})
        rt.warn_zones()
        assert ("벽을 모릅니다" in capsys.readouterr().out) is said
