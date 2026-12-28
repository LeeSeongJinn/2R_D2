"""tools/act/pour_trial.py: 깊이로 재어 병을 집고 컵에 붓고 제자리에 놓는다. 가짜 팔과 만들어 낸 그림만 쓴다."""
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import fake_scene as sc  # noqa: E402
import pour_trial as pt  # noqa: E402

from bedside_robot import pour  # noqa: E402


class Watch:
    why = ""

    def __call__(self):
        return self.why


def make(tmp_path, angle=None, ask=lambda text: "", thing="bottle_open", **where):
    cfg = pt.config("mock", angle, True, thing)
    st, w = pt.mock_station(cfg, thing=thing, **where)
    st.watch = Watch()
    return pt.Trial(st, ask, say=lambda s: None, out=tmp_path), st, w


@pytest.mark.parametrize("angle,thing", [(45, "bottle_open"), (None, "bottle_open"), (45, "bottle")])
def test_picks_pours_and_puts_it_back(tmp_path, angle, thing):
    steps = []
    t, st, w = make(tmp_path, angle, lambda text: steps.append(text) or "", thing)
    assert t.once()[0] == "poured"
    b = w.bodies[0]
    assert np.hypot(b.x - 0.60, b.y) < 0.006 and w.width() == 0.1                          # 제자리에
    assert np.abs(w.joints() - st.cfg["start_joints"]).max() < 0.01                        # 홈에서 끝난다
    p = t.pouring.p
    axis = pour.mouth_in_hand(t.run.spot, t.run.p.legs["up"][0], st.links)[1]
    assert math.degrees(pour.lean(p.tilt[-1], axis, st.links)) == pytest.approx(angle or 125, abs=0.5)
    assert np.allclose(p.mouth[:2], [0.60, 0.20], atol=0.006)                              # 입구가 컵 가운데 위
    assert [e["event"] for e in t.events][-3:] == ["pour_tilt", "pour_upright", "pour_done"]
    assert list(tmp_path.glob("*_tilted.jpg"))
    assert steps == list(pt.ASK)                                                           # 집으러 갈 때는 묻지 않고, 붓기 전에만 묻는다


def test_the_rim_is_never_taken_lower_than_the_ruler_says():
    th = {"height": 0.094}
    low = pt.side_pick.Spot(0.6, 0.2, 0.039, 0.0, 0.084, -0.006)                           # 홈에서는 낮게 재진다
    assert pt.on_table(low, th, 0.001).top == pytest.approx(0.095)
    high = pt.side_pick.Spot(0.6, 0.2, 0.05, 0.0, 0.104, -0.006)
    assert pt.on_table(high, th, 0.001).top == pytest.approx(0.104)


@pytest.mark.parametrize("what,said", [("none", "컵이 안 보여요"), ("lying", "누워"), ("near", "")])
def test_nothing_moves_when_it_cannot_pour(tmp_path, what, said):
    t, st, w = make(tmp_path)
    if what == "none":
        w.bodies.pop()
    elif what == "lying":
        w.bodies[1] = sc.cup_lying(0.60, 0.20)
    else:
        w.bodies[1] = sc.cup(0.60, 0.085)                                                  # 병에 거의 붙은 컵
    result, why = t.once()
    assert result == "refused" and said in why and not w.log


def test_a_stop_while_tilted_stands_still_and_comes_back_only_when_asked(tmp_path):
    t, st, w = make(tmp_path)
    real = pt.Shots.event

    def event(self, name, **kw):
        real(self, name, **kw)
        if name == "pour_upright":
            st.watch.why = "사람이 멈춤"
    pt.Shots.event = event
    try:
        result, why = t.once()
    finally:
        pt.Shots.event = real
    assert result == "halted" and "사람이 멈춤" in why and w.width() < 0.09                 # 쥔 채로 섰다
    n = len(w.log)
    assert len(w.log) == n and np.abs(w.joints() - t.pouring.path[-1]).max() < 0.02
    assert t.back() == ""
    assert np.hypot(w.bodies[0].x - 0.60, w.bodies[0].y) < 0.006 and np.abs(w.joints() - st.cfg["start_joints"]).max() < 0.01


def test_angle_cannot_go_past_the_setting():
    with pytest.raises(SystemExit):
        pt.config("mock", 130, True)


def test_the_open_bottle_is_found_by_depth_when_the_detector_misses_it_up_close(tmp_path, monkeypatch):
    """실물 2026-12-27 17:02, 17:07: 홈에서는 0.97로 봤는데 가까이에서는 뚜껑 연 병을 못 알아봤다."""
    find = sc.FakeEyes.find
    monkeypatch.setattr(sc.FakeEyes, "find", lambda self, img, whole=False: [] if whole else find(self, img))
    t, st, w = make(tmp_path)
    assert t.once()[0] == "poured"
    t, st, w = make(tmp_path, thing="bottle")
    assert t.once() == ("missed", "집지 못했어요: 병이 안 보여요")


def test_an_empty_place_is_not_taken_for_the_bottle(tmp_path, monkeypatch):
    """출발한 뒤에 병을 치우면 집지 않고 돌아온다."""
    t, st, w = make(tmp_path)
    monkeypatch.setattr(st, "mode", "fetch")
    look = st.again
    monkeypatch.setattr(st, "again", lambda q: (w.bodies.pop(0) if len(w.bodies) > 1 else None, look(q))[1])
    result, why = t.once()
    assert result == "missed" and "안 보여요" in why and w.grips == []


@pytest.mark.parametrize("yaw", [20, 45, 65])
def test_the_open_bottle_is_taken_square_on(tmp_path, yaw):
    """실물 자리 2026-12-27 17:19: 붓기 직전 컵과 가까워, 병을 어떻게 놓아도 20도 비뚤게 잡았다."""
    t, st, w = make(tmp_path, bottle=(0.659, -0.158, math.radians(yaw)), cup=(0.750, 0.134))
    spot, plan = t.measure()
    skew = math.remainder(math.atan2(spot.y, spot.x) + plan.turn - spot.yaw, math.pi / 2)
    assert abs(math.degrees(skew)) < 3 and t._pour_way(spot, plan).moved


def near_run(tmp_path, monkeypatch, shift=0.0):
    """가까이에서 테두리를 못 재는 병. shift: 출발한 뒤 병이 옮겨진 거리."""
    t, st, w = make(tmp_path)
    monkeypatch.setattr(st, "mode", "fetch")
    monkeypatch.setattr(st, "_by_shape", lambda *a: None)                                  # 색으로도 못 쟀을 때
    monkeypatch.setattr(pt.sp, "again", lambda *a: (_ for _ in ()).throw(pt.sp.NotYet("윗면 테두리가 잘 안 보여요")))
    look = st.again
    monkeypatch.setattr(st, "again", lambda q: (setattr(w.bodies[0], "y", w.bodies[0].y + shift), look(q))[1])
    return t, st, w


def test_a_clear_rim_falls_back_to_the_place_seen_from_home(tmp_path, monkeypatch):
    """실물 2026-12-27 17:37: 입구가 투명해 가까이에서 "윗면 테두리가 잘 안 보여요"로 돌아왔다."""
    t, st, w = near_run(tmp_path, monkeypatch)
    assert t.once()[0] == "poured"
    assert list(tmp_path.glob("*_near.jpg")) and list(tmp_path.glob("*_near_depth.png"))


def test_a_bottle_that_moved_is_not_taken_from_the_old_place(tmp_path, monkeypatch):
    t, st, w = near_run(tmp_path, monkeypatch, shift=0.04)
    assert t.once()[0] == "missed" and w.grips == []


def test_seeing_only_part_of_the_clear_neck_is_enough(tmp_path, monkeypatch):
    """실물 2026-12-27 17:43: 몸통 깊이가 비고 입구 한쪽만 보여, 병이 있는데도 돌아왔다."""
    t, st, w = near_run(tmp_path, monkeypatch)
    new = st._new

    def half_blind(since):
        img, d, at = new(since)
        pose = pt.sp.camera_pose(w.joints(), st.links, st.hand, st.tcp)
        v, u = np.nonzero(d > 0)
        p = pt.sp._points(d, d > 0, st.k, pose)
        b = w.bodies[0]
        gone = (np.hypot(p[:, 0] - b.x, p[:, 1] - b.y) < 0.06) & (p[:, 2] > 0.01) & ((p[:, 2] < 0.12) | (p[:, 1] < b.y - 0.005))
        d = d.copy()
        d[v[gone], u[gone]] = 0
        return img, d, at
    look = st.again
    monkeypatch.setattr(st, "again", lambda q: (monkeypatch.setattr(st, "_new", half_blind), look(q), monkeypatch.setattr(st, "_new", new))[1])
    assert t.once()[0] == "poured"


def test_the_clear_bottle_is_measured_by_its_outline(tmp_path, monkeypatch):
    """깊이가 하나도 없어도 색 사진의 윤곽으로 다시 재고, 손 가운데인지도 본다."""
    t, st, w = make(tmp_path)
    monkeypatch.setattr(st, "mode", "fetch")
    new = st._new
    monkeypatch.setattr(st, "_new", lambda since: (lambda i, d, at: (i, d * 0, at))(*new(since)))
    look = st.again
    monkeypatch.setattr(st, "again", lambda q: (setattr(st, "spot", pt.sp.Spot(st.spot.x + 0.006, st.spot.y - 0.006, *(getattr(st.spot, n) for n in ("z", "yaw", "top", "table")))), look(q))[1])
    assert t.once()[0] == "poured" and st.shaped
    assert np.hypot(t.run.spot.x - 0.60, t.run.spot.y) < 0.008


def in_front(tmp_path, monkeypatch, shift, half_seen):
    """병 앞에 섰을 때 병이 손 가운데에서 shift만큼 벗어나 있다. half_seen: 깊이는 병의 한쪽만 보인다."""
    t, st, w = make(tmp_path)
    monkeypatch.setattr(st, "mode", "fetch")
    look, new = st.ahead, st._new

    def ahead(q):
        p, r = pt.joint_path.frame(q, st.links)
        b = w.bodies[0]
        b.x, b.y = b.x + shift * r[0, 0], b.y + shift * r[1, 0]

        def half(since):
            img, d, at = new(since)
            v, u = np.nonzero(d > 0)
            q3 = pt.sp._points(d, d > 0, st.k, pt.sp.camera_pose(q, st.links, st.hand, st.tcp))
            gone = (np.hypot(q3[:, 0] - b.x, q3[:, 1] - b.y) < 0.06) & (q3[:, 2] > 0.01) & ((q3 - [b.x, b.y, 0]) @ r[:, 0] < 0.012)
            d = d.copy()
            d[v[gone], u[gone]] = 0
            return img, d, at
        if half_seen:
            monkeypatch.setattr(st, "_new", half)
        why = look(q)
        monkeypatch.setattr(st, "_new", new)
        return why
    monkeypatch.setattr(st, "ahead", ahead)
    return t, st, w


@pytest.mark.parametrize("shift", [0.022, -0.022])
@pytest.mark.parametrize("half_seen", [False, True])
def test_a_bottle_off_the_middle_of_the_hand_is_refused(tmp_path, monkeypatch, shift, half_seen):
    t, st, w = in_front(tmp_path, monkeypatch, shift, half_seen)
    assert t.once()[0] == "missed" and w.grips == []


def test_a_half_seen_bottle_in_the_middle_of_the_hand_is_taken(tmp_path, monkeypatch):
    """실물 2026-12-27 17:48: 깊이가 한쪽만 보여 17mm 벗어났다고 했다."""
    t, st, w = in_front(tmp_path, monkeypatch, 0.0, True)
    monkeypatch.setitem(st.c, "between", [-0.045, 0.036])                                  # 색으로 잰 폭(71mm)으로 겨우 통과하는 한계. 깊이는 아래 ahead_points로 쓰지 못하게 한다
    monkeypatch.setitem(st.c, "ahead_points", 10**9)
    assert t.once()[0] == "poured"
    assert list(tmp_path.glob("*_front.jpg"))


@pytest.mark.parametrize("empty", [True, False])
def test_an_empty_table_is_not_a_bottle(tmp_path, empty):
    import shape
    t, st, w = make(tmp_path)
    s, plan = t.measure()
    w.q = np.array(plan.legs["far"][-1])
    if empty:
        w.bodies.pop(0)
    got = shape.find(st._new(0.0)[0], st.k, pt.sp.camera_pose(w.q, st.links, st.hand, st.tcp), s.x, s.y, s.yaw, s.table, s.top, st.thing["half"], st.thing["shape"])
    assert (got is None) == empty


@pytest.mark.parametrize("yaw", [10, 40, 75])
def test_a_wrong_direction_from_home_is_put_right_up_close(tmp_path, monkeypatch, yaw):
    """실물 2026-12-28 09:43: 투명한 병의 방향을 깊이로 35도 틀리게 재어 모서리로 잡았다 (폭 76mm)."""
    t, st, w = make(tmp_path, bottle=(0.60, 0.0, math.radians(yaw)))
    look = st.again
    monkeypatch.setattr(st, "again", lambda q: (setattr(st, "spot", replace(st.spot, yaw=st.spot.yaw + math.radians(35))), look(q))[1])
    assert t.once()[0] == "poured" and st.shaped
    assert abs(math.degrees(math.remainder(t.run.spot.yaw - math.radians(yaw), math.pi / 2))) < 8


def test_a_bottle_held_by_its_corners_is_not_poured(tmp_path, monkeypatch):
    t, st, w = make(tmp_path)
    monkeypatch.setattr(w, "width", lambda: 0.076 if w.w < 0.09 else w.w)
    result, why = t.once()
    assert result == "missed" and "비뚤게" in why and not any(e["event"] == "pour_tilt" for e in getattr(t, "events", []))


@pytest.mark.parametrize("shift,taken", [(-0.026, False), (-0.022, False), (0.0, True), (0.022, False)])
def test_a_hidden_corner_does_not_hide_a_bottle_that_is_off(tmp_path, monkeypatch, shift, taken):
    """비뚤게 다가가면 앞 모서리에 가려 병의 끝이 덜 보인다. 손 가운데에서 정확히 shift만큼 벗어나게 둔다."""
    t, st, w = make(tmp_path)
    look, said = st.ahead, []

    def ahead(q):
        p, r = pt.joint_path.frame(q, st.links)
        b = w.bodies[0]
        by = shift - float((np.array([b.x, b.y, p[2]]) - p) @ r[:, 0])
        b.x, b.y = b.x + by * r[0, 0], b.y + by * r[1, 0]
        said.append(look(q))
        return "여기까지만"
    monkeypatch.setattr(st, "ahead", ahead)
    t.once()
    assert (said[0] == "") == taken, said


def test_the_cup_is_pulled_in_by_the_measured_error(tmp_path):
    """홈에서 잰 컵은 늘 7~8mm 멀게 나왔다 (실물 3회, 2026-12-28)."""
    t, st, w = make(tmp_path)
    st.look()
    far = pt.cup_spot(st)
    st.c["pour"]["cup_off"] = 0.008
    near = pt.cup_spot(st)
    assert math.hypot(far.x, far.y) - math.hypot(near.x, near.y) == pytest.approx(0.008) and math.atan2(far.y, far.x) == pytest.approx(math.atan2(near.y, near.x))


def test_only_the_pouring_bottle_may_turn_the_wrist_further():
    """120도로 부으려고 6번 관절만 98 -> 120도 (2026-12-28 사용자 승인). 다른 물건과 다른 관절은 그대로."""
    a, b = (np.degrees(pt.config("mock", None, True, th)["limits"]["joint_max"]) for th in ("bottle_open", "bottle"))
    assert a[5] == pytest.approx(120, abs=0.1) and b[5] == pytest.approx(98, abs=0.1) and np.allclose(a[:5], b[:5])
    assert pt.config("mock", None, True)["side"]["space"] == pt.config("mock", None, True, "bottle")["side"]["space"]


def test_the_narrow_neck_is_part_of_the_held_shape(tmp_path):
    """목까지 굵은 상자로 보면 입구가 2cm쯤 더 높았다 (2026-12-28). 몸통은 그대로 굵어야 한다."""
    t, st, w = make(tmp_path)
    assert t.once()[0] == "poured"
    p, th = t.pouring.p, st.thing
    r = pt.joint_path.frame(t.run.p.legs["up"][0], st.links)
    at = pt.side_pick.held_by(t.run.p, t.run.spot, th, st.links) @ r[1].T + r[0] - [t.run.spot.x, t.run.spot.y, t.run.spot.table]
    wide = np.hypot(at[:, 0], at[:, 1])
    assert wide[at[:, 2] > th["neck"]["from"] + 0.001].max() < 0.039 < wide[at[:, 2] < th["neck"]["from"] - 0.001].max()
    assert p.low - t.cup.top == pytest.approx(st.cfg["side"]["pour"]["above"], abs=1e-3)
