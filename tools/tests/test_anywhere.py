"""놓아도 되는 곳의 가장자리에 놓은 물건도 집어 건넨다 (가짜 팔. 로봇이 움직이지 않는다). 2026-12-25"""
import dataclasses
import math
import pathlib

import numpy as np
import fetch_thing as ft
import pytest
import real_trial as rt
from bedside_core.config import config_path, load_config
from bedside_core.safety import body, joint_path
from bedside_robot import side_pick, top_pick
from test_clutter import bring, station

ROOT = pathlib.Path(__file__).resolve().parents[2]
EDGES = {"charger": [(0.62, -0.15), (0.59, 0.24), (0.35, 0.24), (0.36, 0.0)], "airpods": [(0.62, 0.15), (0.59, -0.24)],
         "cup": [(0.75, 0.24), (0.50, -0.24), (0.45, 0.0)], "bottle": [(0.76, 0.20), (0.76, -0.22), (0.50, 0.0)]}


@pytest.mark.parametrize("label,x,y", [(k, *at) for k, v in EDGES.items() for at in v])
def test_brings_it_from_the_edge_of_the_area(label, x, y):
    (state, text), w, cfg = bring(label, {label: (x, y, 0.7)})
    assert state == "handed", text
    assert np.abs(w.joints() - cfg["start_joints"]).max() < 0.05


def test_far_things_are_approached_low_but_near_ones_from_high():
    """멀 때만 낮게 다가간다. 전에는 35cm보다 낮게 다가가지 않아 52cm보다 먼 충전기를 모두 거부했다."""
    tips = {}
    for x in (0.42, 0.62):
        st, _, cfg = station("charger", {"charger": (x, 0.05, 0.4)})
        tips[x] = joint_path.pose(st.measure()[1].legs["far"][-1], st.links)[0][2]
    assert tips[0.42] == pytest.approx(cfg["side"]["hover"][0], abs=2e-3) and 0.17 < tips[0.62] < 0.30


def test_a_few_mm_farther_when_measured_again_is_still_reached():
    """물리 시뮬에서 가장 먼 끝의 2번이 다시 재니 몇 mm 멀어져 돌아왔다. 같은 높이로 못 가면 조금 더 낮춘다."""
    st, _, cfg = station("charger", {"charger": (0.6, 0.0, 0.0)})
    thing, seen = st.thing, st.measure()[0]
    for r in np.arange(0.55, 0.641, 0.01):
        spot = dataclasses.replace(seen, x=float(r))
        p = top_pick.plan(spot, thing, cfg)
        for more in (0.004, 0.008):
            top_pick.plan(dataclasses.replace(spot, x=float(r) + more), thing, cfg, p)          # 길이 없으면 NoWay


@pytest.mark.parametrize("x,y", [(0.625, 0.12), (0.58, -0.26)])
def test_it_can_go_home_from_anywhere_on_the_far_way(x, y):
    st, _, cfg = station("charger", {"charger": (x, y, 0.4)})
    p = st.measure()[1]
    for leg in ("far", "near", "up"):
        for q in joint_path.split(p.legs[leg][0], p.legs[leg][1:], 0.05)[::6]:
            legs, now = rt.home_paths(q, cfg), q
            assert not isinstance(legs, str), (leg, legs)
            for way in legs:
                assert not (joint_path.check(now, way, cfg["limits"]) or side_pick.guard(now, way, cfg))
                now = way[-1]


@pytest.mark.parametrize("x,y,deg", [(0.495, -0.07, 0), (0.512, 0.20, 30), (0.616, -0.07, 0)])
def test_a_near_bottle_is_taken_from_the_side_when_it_faces_the_wrong_way(x, y, deg):
    """옆에서 똑바로(93도까지) 들어가는 길도 찾는다. 전에는 68도까지여서 이 방향의 병은 관절 범위에 걸려 거부했다."""
    st, _, cfg = station("bottle", {"bottle": (x, y, math.radians(deg))})
    s, p = st.measure()
    old = {**cfg, "side": {**cfg["side"], "past": cfg["side"]["spread"]}}
    with pytest.raises(side_pick.NoWay, match="관절이 배운 범위"):
        side_pick.plan(s, st.thing, old)
    q = np.concatenate([np.array(v, float) for v in p.legs.values()])
    assert (q >= np.array(cfg["limits"]["joint_min"]) - 1e-6).all() and (q <= np.array(cfg["limits"]["joint_max"]) + 1e-6).all()


def test_the_hand_turns_back_on_the_way_when_it_could_not_leave_the_bottle():
    """옆에서 똑바로 잡은 채로는 건네준 뒤 물러날 수 없던 자리 (물리 시뮬 4016번). 손을 돌리며 가고, 병은 내내 서 있다."""
    st, _, cfg = station("bottle", {"bottle": (0.537, 0.029, -2.81)})
    hand, slow = ft.Sideways(), ft.slow_cfg(cfg)

    def ok(spot, plan):
        hand.held = side_pick.held_by(plan, spot, st.thing, st.links)
        return hand.lifted(plan, slow)
    p = st.measure(ok=ok)[1]
    up = np.asarray(p.legs["up"][-1], float)
    assert isinstance(hand.home(hand._over(up, slow, 0.0)[-1], slow), str)                # 돌리지 않으면 못 물러난다
    way = joint_path.split(up, hand.there(up, slow), 0.05)
    lean = [joint_path.pose(q, st.links)[1] for q in way]
    assert max(abs(v - lean[0]) for v in lean) < math.radians(1.5)
    assert not (joint_path.check(way[0], way[1:], slow["limits"]) or side_pick.guard(way[0], way[1:], slow, None, hand.held))


OUT = [("cup", 0.60, 0.33), ("cup", 0.70, -0.33), ("charger", 0.50, 0.32), ("charger", 0.50, -0.32), ("bottle", 0.62, 0.32), ("bottle", 0.62, -0.32)]


@pytest.mark.parametrize("label,x,y", OUT)
def test_looks_around_for_what_the_home_view_cuts_off(label, x, y):
    st, w, cfg = station(label, {label: (x, y, 0.4)})
    with pytest.raises(ft.sp.Unseen):
        st.look()
    assert not w.log                                                  # 그냥 볼 때는 움직이지 않는다
    s = st.glance(lambda: "")
    assert np.hypot(s.x - x, s.y - y) < 0.01 and rt.at_home(w, cfg)
    way = np.array([q for q, *_ in [np.atleast_2d(v[0] if isinstance(v, tuple) else v) for v in w.log]], float).reshape(-1, 6)
    assert len(way) and np.abs(way[:, 1:] - cfg["start_joints"][1:]).max() < 1e-6          # 1번 관절만 돈다
    for q in way:
        p, r = joint_path.frame(q, st.links)
        assert min((body.skin(b, 0.02) @ r.T + p)[:, 2].min() for bs in cfg["body"].values() for b in bs) > 0.45


@pytest.mark.parametrize("label,x,y", OUT[::2])
def test_brings_what_it_found_by_looking_around(label, x, y):
    (state, text), w, cfg = bring(label, {label: (x, y, 0.4)})
    assert state == "handed", text


def test_things_seen_from_home_are_still_avoided_after_looking_around():
    st, _, cfg = station("bottle", {"bottle": (0.65, 0.32, 1.0), "cup": (0.60, -0.20), "charger": (0.42, -0.24, 0.2)})
    st.glance(lambda: "")
    near = {o.name: o for o in cfg["others"]}
    assert set(near) == {"컵", "충전기"} and abs(near["컵"].y + 0.20) < 0.01
    assert sorted(o["label"] for o in st.scene) == ["bottle", "charger", "cup"]


def test_looks_both_ways_then_stays_home_when_there_is_nothing():
    (state, text), w, cfg = bring("cup", {"charger": (0.45, 0.0, 0.2)})
    assert (state, text) == ("refused", "컵이 안 보여요") and rt.at_home(w, cfg) and len(w.log) == 4


def test_a_stop_while_looking_around_halts_there_and_the_same_way_leads_home():
    st, w, cfg = station("cup", {"cup": (0.6, 0.33)})
    w.fast = 20.0
    stop = lambda: "정지 명령" if abs(w.joints()[0] - cfg["start_joints"][0]) > 0.15 else ""  # noqa: E731
    state, text = ft.fetch(st, stop, lambda s: None, lambda s: None)
    assert state == "halted" and "정지 명령" in text and w.stops and not rt.at_home(w, cfg)
    assert side_pick.retrace(w, cfg, st.came, lambda: "") == "" and rt.at_home(w, cfg)


def test_nothing_is_put_back_on_a_place_it_cannot_see_is_taken():
    """원래 자리가 홈의 화면 밖이면 돌아본 뒤에 정한다. 거기에 다른 물건이 있으면 집지 않는다."""
    thing = load_config(config_path(ROOT, "side.yaml"))["things"]["cup"]
    goal = side_pick.Spot(0.62, 0.33, side_pick.grip_z(-0.005, 0.089, thing), 0.0, 0.089, -0.005)
    for other, want in (({}, "returned"), ({"charger": (0.62, 0.33, 0.3)}, "refused")):
        st, w, cfg = station("cup", {"cup": (0.62, -0.05), **other})
        state, text = ft.put_back(st, goal, lambda: "", lambda s: None, lambda s: None)
        assert state == want, text
    assert "충전기" in text and rt.at_home(w, cfg)


def test_a_stop_before_looking_around_means_no_motion_at_all():
    st, w, _ = station("cup", {"cup": (0.6, 0.33)})
    calls = []
    state, _ = ft.fetch(st, lambda: "정지 명령" if calls.append(1) or len(calls) > 3 else "", lambda s: None, lambda s: None)
    assert state == "refused" and not w.log


@pytest.mark.parametrize("label,x,y,deg", [("cup", 0.54, -0.30, 45), ("bottle", 0.641, -0.124, 110), ("bottle", 0.65, -0.30, 0)])
def test_the_tip_stays_under_the_limit_however_the_robot_spreads_the_time(label, x, y, deg):
    """점마다 같은 시간이든, 관절이 도는 만큼이든 손끝이 멈추는 한계의 80% 안 (물리 시뮬 4034번: 101mm/s로 헛멈춤)."""
    st, _, cfg = station(label, {label: (x, y, math.radians(deg))})
    real = load_config(config_path(ROOT, "act.yaml"))["speed"]
    try:
        spot = st.look()
    except ft.sp.Unseen:
        spot = st.glance(lambda: "")
    for name, leg in st.measure(spot=spot)[1].legs.items():
        q = np.array([leg[0], *joint_path.even(leg[0], list(leg[1:]), cfg["limits"], real)])
        t, tips = joint_path.duration(q[0], list(q[1:]), cfg["limits"], real), np.array([joint_path.pose(v, st.links)[0] for v in q])
        dl, dq = np.linalg.norm(np.diff(tips, axis=0), axis=1), np.abs(np.diff(q, axis=0)).max(1)
        most = joint_path.speed_for(q[0], list(q[1:]), cfg["limits"], real)["tip_max"]
        assert max((dl / t * len(dl)).max(), (dl / dq).max() * dq.sum() / t) / 0.85 < 0.8 * most, name
