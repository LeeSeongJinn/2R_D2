"""충전기 어댑터를 멀티탭에 꽂기 (plug.py). 가짜 팔, 가짜 멀티탭, 만들어 낸 그림만 쓴다. 장비를 안 움직인다."""
import numpy as np
import pytest
from test_clutter import fs, ft, sc

from bedside_core.safety import joint_path
from bedside_robot import plug

HOLDER, SOCKET = [0.43, 0.17, 0.065, 1.57], [0.43, -0.10, 0.065, 1.57]


def rig(hole=(0.0, 0.0), rub=4.0, at="holder", slip="", **over):
    cfg = fs.thing_config("adapter", moves=False)
    for v in (cfg["speed"], cfg["speed"]["low"], cfg["give"]):
        v["tip_max"] = 1e9
    cfg["loop"].update(settle_s=0.0, poll_s=0.002, start_wait_s=0.01)
    thing = cfg["things"]["adapter"]
    thing["plug"].update(holder=HOLDER, socket=SOCKET, strip=[SOCKET[0], SOCKET[1], 0.10, 0.03, 0.0], **over)
    links, bodies = cfg["limits"]["links"], [sc.strip(SOCKET[0], SOCKET[1], 0.0, SOCKET[2] + thing["bite"] - thing["plug"]["proud"])]
    if at:
        s = plug.spot_of(thing, at)
        bodies.insert(0, sc.adapter(s.x, s.y, s.yaw, s.table))
    w = sc.PlugWorld(cfg["start_joints"], links, bodies, thing, hole, rub, fast=40, slip=slip)
    pose = ft.rp.eye_of(links)
    return ft.rp.Station(w, sc.FakeCamera(w, pose, w.scene), sc.FakeEyes(w, pose, w.scene), cfg, "adapter", None, fs.ROOT / "logs/mock", "fetch"), w, thing


def go(st, watch=lambda: ""):
    said = []
    return (*ft.plug_in(st, watch, said.append, lambda s: None), said)


def home(st, w):
    return np.abs(w.joints() - st.cfg["start_joints"]).max() < 0.01 and w.grips[-1] == "open"


@pytest.mark.parametrize("hole", ((0.0, 0.0), (0.0016, -0.0009), (-0.002, 0.002)))
def test_the_adapter_is_plugged_in_even_when_the_hole_is_a_little_off(hole):
    st, w, thing = rig(hole)
    result, text, said = go(st)
    assert result == "plugged" and home(st, w), (text, said[-5:])
    b = w.scene()[0]
    assert np.hypot(b.x - SOCKET[0] - hole[0], b.y - SOCKET[1] - hole[1]) < 0.001 and b.up == pytest.approx(SOCKET[2] - 0.070 + 0.005, abs=0.001)
    assert go(st)[0] == "already"


def test_when_the_hole_is_not_found_the_adapter_goes_back():
    st, w, thing = rig((0.006, 0.0), search=0.001)
    result, text, _ = go(st)
    b = w.scene()[0]
    assert result == "missed" and "구멍을 못 찾" in text and "직원" in text and home(st, w), text
    assert np.hypot(b.x - HOLDER[0], b.y - HOLDER[1]) < 0.003


def test_a_tight_socket_stops_the_arm_with_the_adapter_in_hand():
    st, w, _ = rig(rub=20.0)
    result, text, _ = go(st)
    assert result == "halted" and "덜 들어가고 막혔" in text and "open" not in w.grips and not w.moving()


def test_a_person_may_allow_more_force_for_a_tight_socket():
    st, w, _ = rig(rub=20.0, push_n=30.0)
    assert go(st)[0] == "plugged"


def test_the_measured_places_can_be_reached_and_closing_stays_above_the_blocks():
    """2026-12-29 손으로 잰 자리. RG2는 닫으면서 손끝이 20mm 넘게 더 내려간다 (닫고 잰 윗면 108mm, 벌린 손끝과 카메라로 잰 윗면 85mm). 고정대의 블록은 68mm까지다."""
    cfg = fs.thing_config("adapter", moves=False)
    thing = cfg["things"]["adapter"]
    plug.plan(thing, cfg)
    assert thing["plug"]["holder"][2] - 0.023 > 0.068 + 0.008


def test_shipped_values_keep_the_force_limit_for_people_and_stay_off():
    p = fs.thing_config("adapter", moves=False)["things"]["adapter"]["plug"]
    act = fs.load_config(fs.config_path(fs.ROOT, "act.yaml"))
    assert max(p["push_n"], p["touch_n"]) <= act["force"]["down"]
    assert p["use"] is False
    assert fs.thing_config("adapter", moves=True)["things"]["adapter"]["approved"] is True      # 2026-12-29 사용자 승인 (plug_trial.py 실물 시험용). "충전기 줘"에서 꽂는 것은 use가 따로 막는다


@pytest.mark.parametrize("what, at, result, word", (("nothing", "", "refused", "없어요"), ("in", "socket", "already", "이미")))
def test_it_looks_before_it_moves(what, at, result, word):
    st, w, _ = rig(at=at)
    got, text, _ = go(st)
    assert got == result and word in text and not w.log


def test_something_on_the_strip_stops_it_before_moving():
    st, w, _ = rig()
    w.bodies.append(sc.charger(SOCKET[0], SOCKET[1], 0.0))
    w.bodies[-1].up = 0.025
    got, text, _ = go(st)
    assert got == "refused" and "멀티탭 위" in text and not w.log


def test_unmeasured_places_are_refused():
    st, w, thing = rig()
    thing["plug"]["socket"] = None
    got, text, _ = go(st)
    assert got == "refused" and "재지 않았" in text and not w.log


def test_stop_while_searching():
    st, w, _ = rig((0.006, 0.0))
    got, text, said = go(st, watch=lambda: "멈춰 달라고 했어요" if w.hit > 5 else "")
    assert got == "halted" and "멈춰" in text and "open" not in w.grips


def test_empty_grasp_is_reported():
    st, w, _ = rig(slip="empty")
    got, text, _ = go(st)
    assert got == "missed" and "집지 못했" in text and home(st, w)


def test_search_goes_outward():
    g = plug.spiral(0.001, 0.003)
    r = [np.hypot(*p) for p in g]
    assert g[0] == (0.0, 0.0) and r == sorted(r) and max(r) <= 0.003 + 1e-9 and len(set(g)) == len(g) == 29


def test_it_presses_slowly():
    st, w, thing = rig()
    assert go(st)[0] == "plugged"
    links = st.links
    for q0, pts, sec in w.log:
        a, b = (joint_path.frame(q, links)[0] for q in (q0, pts[-1]))
        if min(a[2], b[2]) < SOCKET[2] + 0.02 and abs(a[1] - SOCKET[1]) < 0.02 and b[2] < a[2]:
            assert np.linalg.norm(b - a) / sec <= thing["plug"]["tip"] * 1.05


def test_the_cable_is_found_next_to_the_plugged_adapter():
    """꽂힌 어댑터도 검출기에는 충전기다. 자리를 아는 것은 빼고 선 끝만 잡는다."""
    st, w, thing = rig(at="socket")
    cfg = fs.thing_config("charger", moves=False)
    w.bodies.append(sc.charger(0.47, 0.03, 0.4))
    pose = ft.rp.eye_of(st.links)
    cable = ft.rp.Station(w, sc.FakeCamera(w, pose, w.scene), sc.FakeEyes(w, pose, w.scene), cfg, "charger", None, fs.ROOT / "logs/mock", "fetch")
    assert cable.fixed == []
    with pytest.raises(ft.rp.sp.NotYet, match="2개"):
        cable.look()
    thing["plug"]["use"] = True
    cable.fixed = plug.fixed(thing)
    s = cable.look()
    assert np.hypot(s.x - 0.47, s.y - 0.03) < 0.008 and [o.name for o in cfg["others"]] == ["멀티탭", "충전기 어댑터", "충전기 어댑터"]


def test_a_hand_near_the_strip_is_still_seen():
    st, w, thing = rig(at="socket")
    cfg = fs.thing_config("charger", moves=False)
    w.bodies += [sc.charger(0.47, 0.03, 0.4), sc.Body("", 0.36, -0.12, 0.0, [("box", 0.04, 0.04, 0.05, 0.12, (150, 170, 220))])]
    pose = ft.rp.eye_of(st.links)
    cable = ft.rp.Station(w, sc.FakeCamera(w, pose, w.scene), sc.FakeEyes(w, pose, w.scene), cfg, "charger", None, fs.ROOT / "logs/mock", "fetch")
    thing["plug"]["use"] = True
    cable.fixed = plug.fixed(thing)
    with pytest.raises(ft.rp.sp.NotYet, match="바로 옆에 손"):
        cable.look()


def test_asking_for_the_charger_plugs_it_in_first(monkeypatch):
    """서버까지: "충전기 줘" → 어댑터 꽂기 → 선 끝 건네기. 다시 달라고 하면 꽂지 않고 건넨다."""
    import copy
    import threading
    from test_fetch_server import keep_polling, service, wait_idle
    real = fs.load_config

    def load(*paths):
        c = copy.deepcopy(real(*paths))
        if "adapter" in c.get("things", {}):
            c["things"]["adapter"]["plug"].update(use=True, holder=[0.43, 0.17, 0.065, 1.57], socket=SOCKET, strip=[SOCKET[0], SOCKET[1], 0.08, 0.03, 0.0])
        return c
    monkeypatch.setattr(fs, "load_config", load)
    monkeypatch.setattr(ft.rp, "load_config", load)
    svc, b = service()
    b.cfg["fetch"]["mock"].update(fast=60.0, put={**b.cfg["fetch"]["mock"]["put"], "charger": b.cfg["fetch"]["mock"]["things"]["charger"]})
    b.cfg["fetch"]["mock"]["things"]["charger"] = [0.47, 0.03, 0.4]
    b.cfg["fetch"]["mock"]["put"]["charger"] = [0.47, 0.03, 0.4]
    said, say = [], svc._say
    monkeypatch.setattr(svc, "_say", lambda t: (said.append(t), say(t)))
    done = threading.Event()
    keep_polling(svc, done)
    for k in range(2):
        assert svc.fetch("충전기")[0] == 202
        st = wait_idle(svc, 90)
        assert st["result"] == "handed", (st, said[-6:])
        assert sum("먼저 꽂을게요" in t for t in said) == 1
    done.set()
    assert b.plugged and svc.status.get()["undo"]["name"] == "충전기"
