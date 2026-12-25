"""처음 고른 관절 자세가 안 되면 다른 자세로 하는지. 로봇 없음."""
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/act"))
sys.path.insert(0, str(ROOT / "tools/tests"))
import fetch_server as srv  # noqa: E402
import fetch_thing as ft  # noqa: E402
from bedside_robot import side_pick, top_pick  # noqa: E402
from bedside_robot.act_run import Halt, Touch  # noqa: E402
from test_clutter import station  # noqa: E402

AT = {"bottle": (0.65, 0.05, 0.4), "cup": (0.65, 0.05, 0.0), "charger": (0.45, 0.05, 0.3), "airpods": (0.45, 0.05, 0.3)}


def grasp(p):
    return np.asarray(p.legs["near"][-1], float)


def test_airpods_are_only_grasped_squarely():
    """매끈해서 비스듬히 잡으면 손 안에서 미끄러진다 (시뮬). 다른 자세가 없으면 거부한다."""
    st, _, _ = station("airpods", {"airpods": AT["airpods"]})
    one = st.measure()[1]
    assert one.turn == 0.0
    st.avoid.add(grasp(one))
    assert st.measure()[1].turn == 0.0
    with pytest.raises(side_pick.NoUse, match="건네줄 수 없음"):
        st.measure(ok=lambda s, p: "건네줄 수 없음")


@pytest.mark.parametrize("label", ["bottle", "cup", "charger"])
def test_another_pose_is_used_when_the_first_is_no_good(label):
    st, _, cfg = station(label, {label: AT[label]})
    spot, one = st.measure()
    tried = []

    def ok(s, p):
        tried.append(grasp(p))
        return "" if len(tried) > 1 else "건네줄 수 없음"
    two = st.measure(ok=ok)[1]
    assert np.abs(grasp(one) - grasp(two)).max() >= cfg["side"]["other"] - 1e-6
    with pytest.raises(side_pick.NoUse, match="건네줄 수 없음"):
        st.measure(ok=lambda s, p: "건네줄 수 없음")


@pytest.mark.parametrize("label", ["bottle", "cup", "charger"])
def test_a_pose_that_failed_comes_last(label):
    st, _, cfg = station(label, {label: AT[label]})
    one = st.measure()[1]
    st.avoid.add(grasp(one))
    two = st.measure()[1]
    assert np.abs(grasp(one) - grasp(two)).max() >= cfg["side"]["other"] - 1e-6
    st.avoid.append(np.asarray(cfg["start_joints"], float))                    # 모두 피할 수는 없으면 처음 것이라도 쓴다
    assert np.abs(grasp(st.measure()[1]) - grasp(one)).max() < 0.02


def test_only_the_last_few_are_kept():
    a = side_pick.Avoid()
    for k in range(9):
        a.add([k] * 6)
    assert [q[0] for q in a] == [4, 5, 6, 7, 8]


def test_the_way_to_the_patient_counts_too():
    """건네러 가다가 부딪힌 자세를 지나는 집는 자세는 뒤로 미룬다."""
    st, _, cfg = station("cup", {"cup": AT["cup"]})
    hand = ft.Sideways()
    st.avoid.along = lambda p: hand.there(p.legs["up"][-1], ft.slow_cfg(cfg))
    one = st.measure()[1]
    st.avoid.add(st.avoid.along(one)[-1])
    two = st.measure()[1]
    assert np.abs(grasp(one) - grasp(two)).max() >= cfg["side"]["other"] - 1e-6


def fails_at(monkeypatch, kind, why, times: int):
    """times번째까지 곧게 들어가다가 실패한다."""
    left, old, seen = [times], kind._to, []

    def to(self, name, *a):
        if name == "near":
            seen.append(grasp(self.p))
            if left[0]:
                left[0] -= 1
                raise why
        return old(self, name, *a)
    monkeypatch.setattr(kind, "_to", to)
    return seen


def bring(st, watch=lambda: ""):
    return ft.fetch(st, watch, lambda s: None, lambda s: None, waiting=lambda: threading.Timer(0.3, lambda: setattr(st.arm, "push", np.array([0, 0, (st.cfg["give"]["lift_n"] + 1) * st.cfg["give"]["up_sign"]], float))).start())


@pytest.mark.parametrize("label", ["bottle", "charger"])
def test_the_second_try_uses_another_pose(label, monkeypatch):
    st, _, cfg = station(label, {label: AT[label]})
    seen = fails_at(monkeypatch, side_pick.SideRun, side_pick.Miss("빈손이에요"), 1)
    state, text = bring(st)
    assert state == "handed", text
    assert len(seen) == 2 and np.abs(seen[0] - seen[1]).max() >= cfg["side"]["other"] / 2


def test_after_a_bump_it_stays_and_never_goes_there_again(monkeypatch):
    """부딪히면 그 자리에 서서 사람을 기다린다. 온 길로 돌아오고, 부딪힌 자리를 피할 길이 없으면 다음에는 출발하지 않는다. 사람이 치웠다고 하면 다시 간다."""
    st, w, cfg = station("cup", {"cup": AT["cup"]})
    fails_at(monkeypatch, side_pick.SideRun, Touch("무언가에 닿은 것 같아요 (46.0N)"), 1)
    assert bring(st)[0] == "halted" and len(st.avoid.bumps) == 1 and st.came[2]
    assert np.abs(w.joints() - cfg["start_joints"]).max() > 0.3                # 그 자리에 있다
    assert side_pick.retrace(w, cfg, st.came, lambda: "") == ""
    assert np.abs(w.joints() - cfg["start_joints"]).max() <= cfg["loop"]["start_tol"]
    state, text = bring(st)
    assert state == "refused" and "부딪힌 자리" in text
    st.avoid.bumps.clear()
    assert bring(st)[0] == "handed"


def test_a_jolt_at_the_start_is_not_an_obstacle():
    st, _, cfg = station("cup", {"cup": AT["cup"]})
    far = st.measure()[1].legs["far"]
    st.avoid.bump(far, far[0], cfg)
    assert not st.avoid.bumps


def test_no_way_back_when_someone_moved_the_arm():
    st, w, cfg = station("cup", {"cup": AT["cup"]})
    far = st.measure()[1].legs["far"]
    w.q = np.asarray(far[-1], float) + [0.2, 0, 0, 0, 0, 0]
    assert side_pick.retrace(w, cfg, (far, np.zeros(3), True), lambda: "") is None


@pytest.mark.parametrize("then, stops", [([44.0, 30.0, 12.0, 0.0], False), ([44.0, 47.0, 52.0, 60.0], True), ([44.0, 20.0, 30.0, 45.0], True)])
def test_backing_off_watches_the_force_fall(then, stops, monkeypatch):
    """눌린 채로 떨어질 때: 힘이 줄면 계속 가고, 다시 커져 평소 한계를 넘으면 멈춘다."""
    st, w, cfg = station("cup", {"cup": AT["cup"]})
    far = st.measure()[1].legs["far"]
    w.q, n = np.asarray(far[-1], float), [0]

    def force():
        n[0] += 1
        return np.array([0.0, then[min(n[0] - 1, len(then) - 1)], 0.0])
    monkeypatch.setattr(w, "force", force)
    why = side_pick.retrace(w, cfg, (far, np.zeros(3), True), lambda: "")
    assert ("닿은 것" in why) if stops else why == ""


@pytest.mark.parametrize("label", ["cup", "charger"])
def test_it_goes_around_when_only_the_straight_way_is_blocked(label, monkeypatch):
    st, _, cfg = station(label, {label: AT[label]})
    old = side_pick._why_not
    first = []

    def why(p, post, c, legs=side_pick.LEGS):
        q = np.asarray(p.legs["far"], float)
        first.append(q) if not first else None
        straight = np.abs(np.diff(q, 2, axis=0)).max() < 1e-6                 # 곧장 가는 길만 막혔다고 친다
        return "막힘" if legs[0] == "far" and straight else old(p, post, c, legs)
    monkeypatch.setattr(side_pick, "_why_not", why)
    monkeypatch.setattr(top_pick, "_why_not", why)
    if label == "cup":                                                       # 옆 잡기의 far는 곧지 않다: 처음 길과 같으면 막힌 것으로 친다
        real = side_pick.detours
        made = []
        monkeypatch.setattr(side_pick, "detours", lambda p, c: (made.append(id(d)) or d for d in real(p, c)))
        monkeypatch.setattr(side_pick, "_why_not", lambda p, post, c, legs=side_pick.LEGS: "막힘" if legs[0] == "far" and id(p) not in made else old(p, post, c, legs))
    far = np.asarray(st.measure()[1].legs["far"], float)
    assert np.abs(far[0] - cfg["start_joints"]).max() < 1e-6


def test_stopping_on_purpose_is_not_remembered(monkeypatch):
    st, _, _ = station("cup", {"cup": AT["cup"]})
    said = []

    def to(self, name, *a):
        said.append(name)
        raise Halt("멈춤 명령")
    monkeypatch.setattr(side_pick.SideRun, "_to", to)
    assert bring(st, lambda: "멈춤 명령" if said else "")[0] == "halted" and not st.avoid.bumps and not st.avoid


def test_the_real_server_remembers_between_jobs():
    text = (ROOT / "tools/act/fetch_server.py").read_text(encoding="utf-8")
    assert "self.avoid.setdefault(label" in text and "st.avoid.bumps, self.st = self.bumps, st" in text and srv.RealBackend is not None


@pytest.mark.parametrize("label", ["cup", "bottle", "charger", "airpods"])
def test_after_stop_at_the_handover_it_backs_out_of_the_hand_first(label, monkeypatch):
    """건네주려고 기다리다 "멈춰"로 섰을 때: 손가락 사이에 물건과 받는 손이 있다. 온 길로 옆으로 가면 끌고 간다 (시뮬에서 에어팟을 18cm 끌고 가다 8N)."""
    import real_trial as rt
    st, w, cfg = station(label, {label: AT[label]})
    stop = []
    state, text = ft.fetch(st, lambda: stop[0] if stop else "", lambda s: None, lambda s: None, waiting=lambda: stop.append("멈춤 요청"))
    assert state == "halted" and "wait" in text and st.came is None and not st.avoid.bumps
    w.open_gripper()
    ways, old = [], w.start_path
    monkeypatch.setattr(w, "start_path", lambda pts, s: (ways.extend(pts), old(pts, s))[1])
    back = srv.RealBackend.__new__(srv.RealBackend)
    back.st, back.rt, back.arm, back.cfg, back.now = st, rt, w, srv.load_config(srv.config_path(ROOT, "act.yaml")), cfg
    tip, rot = side_pick.joint_path.frame(w.joints(), st.links)
    assert back._home(srv._Watch(lambda: "")) == "" and rt.at_home(w, cfg)
    out = np.array([side_pick.joint_path.frame(q, st.links)[0] for q in ways]) - tip
    away = np.array([0, 0, 1.0]) if st.kind is top_pick else -rot[:, 2]            # 손가락이 물건에서 빠지는 쪽
    far = out @ away
    first = int(np.argmax(far > 0.09))
    assert far[first] > 0.09
    assert np.linalg.norm(out[:first + 1] - np.outer(far[:first + 1], away), axis=1).max() < 0.01
