"""테이블에 물건 여럿을 함께 두고 하나를 가져다주기. 가짜 팔과 만들어 낸 그림만 쓴다. 장비를 안 움직인다."""
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import fake_episodes as fe  # noqa: E402
import fake_scene as sc  # noqa: E402
import fetch_server as fs  # noqa: E402
import fetch_thing as ft  # noqa: E402
import real_trial as rt  # noqa: E402

from bedside_core.safety import body  # noqa: E402

TABLE = {"bottle": (0.68, -0.10, 0.4), "cup": (0.60, 0.16), "tissue_box": (0.42, 0.15, 0.1), "charger": (0.44, -0.12, 0.4)}


def station(label, table, mode="fetch"):
    cfg = fs.thing_config(label, moves=False)
    for v in (cfg["speed"], cfg["speed"]["low"], cfg["give"]):
        v["tip_max"] = 1e9                                  # 가짜 팔이 실제보다 훨씬 빨리 움직인다
    cfg["loop"].update(settle_s=0.0, poll_s=0.002, start_wait_s=0.01)
    cfg["give"].update(after_open_s=0.01)
    links = cfg["limits"]["links"]
    w = sc.FakeWorld(cfg["start_joints"], links, [fe.MAKE[n](*x) for n, x in table.items()], fast=2000)
    pose = ft.rp.eye_of(links)
    return ft.rp.Station(w, sc.FakeCamera(w, pose, w.scene), sc.FakeEyes(w, pose, w.scene), cfg, label, None, fs.ROOT / "logs/mock", mode), w, cfg


def bring(label, table):
    st, w, cfg = station(label, table)
    up = np.array([0, 0, (cfg["give"]["lift_n"] + 1) * cfg["give"]["up_sign"]], float)
    return ft.fetch(st, lambda: "", lambda s: None, lambda s: None, waiting=lambda: threading.Timer(0.3, lambda: setattr(w, "push", up)).start()), w, cfg


def test_other_things_are_measured_where_they_stand():
    st, _, cfg = station("bottle", TABLE)
    st.measure()
    near = {o.name: o for o in cfg["others"]}
    assert set(near) == {"컵", "티슈 갑", "충전기"}
    for name, label in (("컵", "cup"), ("티슈 갑", "tissue_box"), ("충전기", "charger")):
        assert np.hypot(near[name].x - TABLE[label][0], near[name].y - TABLE[label][1]) < 0.008
    assert near["컵"].half >= cfg["things"]["cup"]["half"]         # 뚜껑보다 넓은 몸통까지


def test_the_first_way_is_chosen_with_room_to_spare(monkeypatch):
    """틈이 겨우 맞는 길로 떠나면, 가까이에서 다시 잰 1mm 차이로 막혀 되돌아왔다 (2026-12-25 시뮬). 다시 잴 때의 한계는 그대로다."""
    st, _, cfg = station("charger", TABLE)
    seen, plan, space = [], st.kind.plan, cfg["side"]["space"]
    monkeypatch.setattr(st.kind, "plan", lambda spot, thing, c, *a, **k: seen.append(c["side"]["space"]) or plan(spot, thing, c, *a, **k))
    st.measure()
    assert seen == [pytest.approx(space + cfg["side"]["spare"])] and cfg["side"]["spare"] > 0 and st.cfg["side"]["space"] == space


def test_recording_still_wants_one_thing_only():
    st, _, _ = station("bottle", TABLE, mode="mock")
    with pytest.raises(ft.rp.sp.NotYet, match="만 두세요"):
        st.measure()


@pytest.mark.parametrize("label", ["bottle", "cup", "charger"])
def test_one_thing_is_handed_over_and_the_rest_stay(label):
    table = {**TABLE, "cup": (0.55, 0.10), "tissue_box": (0.65, 0.26, 0.1)} if label == "cup" else TABLE      # 컵은 손이 낮게 누워 가서 앞(로봇 쪽)이 비어 있어야 한다
    (state, text), w, cfg = bring(label, table)
    assert state == "handed", text
    for b in w.scene():
        if b.label != label:
            assert (b.x, b.y) == pytest.approx(table[b.label][:2])


def test_a_box_between_the_robot_and_the_cup_is_named_and_nothing_moves():
    """실물 2026-12-26 17:09: 컵 앞 18cm에 티슈 갑이 있어 출발하지 않았다."""
    (state, text), w, _ = bring("cup", TABLE)
    assert state == "refused" and "티슈 갑이 있어요" in text and not w.log


def test_nothing_starts_when_the_way_is_blocked():
    """병 바로 앞에 컵이 있으면 손이 들어갈 틈이 없다. 무엇이 막는지 말하고 움직이지 않는다."""
    (state, text), w, _ = bring("bottle", {"bottle": (0.68, 0.0, 0.4), "cup": (0.55, 0.0)})
    assert state == "refused" and "컵이 있어요" in text and not w.log


def spot_of(table, label):
    """그 자리에 놓았을 때 잰 자리 (건네기 전에 저장되는 값)."""
    st, _, _ = station(label, table)
    return st.measure()[0]


def undo(label, was, now, others=None):
    """was에 있던 label을 지금 now에서 집어 돌려놓는다. (결과, 글), 세계, 처음 자리."""
    others = others or {}
    goal = spot_of({**others, label: was}, label)
    st, w, _ = station(label, {**others, label: now})
    notes = []
    out = ft.put_back(st, goal, lambda: "", lambda s: None, lambda s: None, note=lambda spot, scene: notes.append((spot, scene, len(w.log))))
    return out, w, goal, notes


@pytest.mark.parametrize("label,was,now", [("bottle", (0.68, -0.10, 0.4), (0.62, 0.12, 0.9)), ("cup", (0.60, 0.16), (0.66, -0.10)), ("charger", (0.44, -0.12, 0.4), (0.42, 0.10, 1.2))])
def test_undo_puts_it_back_with_the_same_turn(label, was, now):
    out, w, goal, notes = undo(label, was, now)
    assert out[0] == "returned", out
    b = w.scene()[0]
    assert np.hypot(b.x - goal.x, b.y - goal.y) < 0.006
    fold = {"bottle": np.pi / 2, "charger": np.pi}.get(label)
    if fold:                                                    # 병은 90도, 충전기는 180도마다 같은 모양. 비뚤게 들어갈 수 있는 만큼은 봐준다
        assert abs((b.yaw - was[2] + fold / 2) % fold - fold / 2) < 0.45
    assert np.abs(w.joints() - w.log[0][0]).max() < 1e-6 and w.grips == ["close", "open"]           # 홈에서 끝난다
    assert len(notes) == 1 and notes[0][2] == 0 and notes[0][1][0]["label"] == label                 # 기록은 움직이기 전에


def test_undo_grasps_with_a_tilt_that_also_fits_the_old_place():
    """옆에서 잡는 물건은 집은 기울기로만 내려놓는다. 전에는 20도로 집고 나서 원래 자리에는 15도만 된다고 거부했다."""
    from bedside_robot import put_back, side_pick
    cfg = fs.thing_config("bottle", moves=False)
    cfg["side"]["back"] = 0.0                   # 지금 값(1cm)에서는 두 기울기가 갈리는 자리를 150곳에서 찾지 못했다. 갈리던 값으로 고르는 방법을 본다
    cfg["side"]["past"] = cfg["side"]["spread"]                            # 들어가는 각도를 넓힌 뒤로는 이 자리도 두 기울기가 다 된다 (2026-12-25)
    th, now, was = cfg["things"]["bottle"], side_pick.Spot(0.56, -0.11, 0.0975, 2.52, 0.195), side_pick.Spot(0.68, -0.16, 0.0975, 1.36, 0.195)

    def undo(c):
        p = side_pick.plan(now, th, c)
        return put_back.plan(p.legs["up"][-1], p.tilt, was, th, c, side_pick.held_by(p, now, th, c["limits"]["links"]))
    with pytest.raises(side_pick.NoWay):
        undo(cfg)
    fit = put_back.leans(was, th, cfg)
    assert 0 < len(fit) < len(cfg["side"]["tilt"])
    cfg["side"]["tilt"] = fit
    assert undo(cfg)[0]


def test_undo_with_other_things_on_the_table():
    out, w, goal, _ = undo("bottle", TABLE["bottle"], (0.62, 0.02, 0.9), {"cup": (0.60, 0.17), "charger": (0.44, -0.12, 0.4)})
    assert out[0] in ("returned", "refused"), out
    cup = next(b for b in w.scene() if b.label == "cup")
    assert (cup.x, cup.y) == (0.60, 0.17)
    if out[0] == "refused":
        assert "가는 길에" in out[1] and not w.log


def test_undo_checks_the_table_before_moving():
    out, w, _, _ = undo("bottle", (0.68, -0.10, 0.4), (0.62, 0.14, 0.9))
    assert out[0] == "returned"
    goal = spot_of({"bottle": (0.68, -0.10, 0.4)}, "bottle")
    for table, word in (({"cup": (0.66, -0.08), "bottle": (0.62, 0.17, 0.9)}, "원래 자리에 컵이 있어요"), ({"bottle": (0.685, -0.10, 0.4)}, "이미 제자리"), ({"cup": (0.6, 0.1)}, "안 보여요")):
        st, w, cfg = station("bottle", table)
        got = ft.put_back(st, goal, lambda: "", lambda s: None, lambda s: None)
        assert word in got[1] and not w.grips, got
        assert rt.at_home(w, cfg) if "안 보여요" in word else not w.log               # 안 보이면 좌우를 돌아보고 홈으로 돌아온다
        assert got[0] == ("already" if "이미" in word else "refused")


def test_undo_stops_where_it_is():
    st, w, _ = station("bottle", {"bottle": (0.62, 0.12, 0.9)})
    goal, stop = spot_of({"bottle": (0.68, -0.10, 0.4)}, "bottle"), []
    say = lambda s: stop.append(1) if "원래 자리로 옮겨요" in s else None  # noqa: E731
    out = ft.put_back(st, goal, lambda: "중지" if stop else "", say, lambda s: None)
    assert out[0] == "halted" and "중지" in out[1] and w.grips == ["close"] and not w.moving()


@pytest.mark.parametrize("read", ["joints", "force"])
def test_undo_calls_the_nurse_when_the_robot_cannot_be_read_while_holding(monkeypatch, read):
    """든 채로 옮기기 직전에 값 읽기가 실패하면 예외가 밖으로 나갔다 (고장 넣기에서 찾음). 세우고 직원을 부른다."""
    st, w, _ = station("bottle", {"bottle": (0.62, 0.12, 0.9)})
    goal, grab, stop, stops = spot_of({"bottle": (0.68, -0.10, 0.4)}, "bottle"), ft._grab, w.stop, []

    def broken():
        raise RuntimeError("로봇 값을 읽지 못했어요")

    def then_broken(*a, **kw):
        out = grab(*a, **kw)
        setattr(w, read, broken)
        w.stop = lambda: (stops.append(1), stop())
        return out
    monkeypatch.setattr(ft, "_grab", then_broken)
    n = []
    out = ft.put_back(st, goal, lambda: "", lambda s: n.append(len(w.log)), lambda s: None)
    assert out[0] == "halted" and "읽지 못했어요" in out[1] and ft.CALL in out[1] and stops
    assert w.grips == ["close"] and len(w.log) == n[-1] and not w.moving()
