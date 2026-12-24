"""시선 웹 → 로봇: 집어서 손에 건네주기, 멈춤, HTTP (장비 없이, 모의 로봇)."""
import importlib.util
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import yaml

from leash_arm.config import ConfigError, load_config, validate_config
from leash_arm.gates import ActionGate
from leash_arm.hw.wrist import Cup, PickError, WristPicker
from leash_arm.patient import PatientGuard
from leash_arm.robot import make_robot
from leash_arm.world import MockWorld

ROOT = Path(__file__).resolve().parents[1]
CUP = [380, 0]


def _load(name, path):
    tools = str(ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SR = _load("serve_robot", ROOT / "tools" / "serve_robot.py")


def lift_after(robot, cfg, delay_s=1.0, n=5.0, last_s=None):
    """건네줄 곳에 멈춘 뒤 delay_s 지나면 사람이 위로 n 뉴턴을 준다 (last_s가 있으면 그 시간만)."""
    hx, t = np.asarray(cfg["wrist"]["handover_xyz"], float), {"arrive": None}
    sign = cfg["wrist"]["handover_up_sign"]

    def force():
        f = np.zeros(6)
        if np.linalg.norm(robot.xyz - hx) < 1 and robot.target is None:
            t["arrive"] = t["arrive"] if t["arrive"] is not None else robot.now()
            dt = robot.now() - t["arrive"]
            if dt > delay_s and (last_s is None or dt < delay_s + last_s):
                f[2] = sign * n
        return f
    robot.tool_force = force


@pytest.fixture
def rig():
    cfg = load_config()
    w = MockWorld(cfg, [{"label": "red_cup", "pos": [*CUP, 0]}])
    cfg["mock"]["held_width_mm"] = 76
    robot, grip = make_robot(cfg, w)
    p = WristPicker(cfg, robot, grip, ActionGate(cfg), lambda m: None)
    cup = Cup("red cup", *CUP, 90, 0, 76)
    return cfg, w, robot, grip, p, cup


def _pick(p, cup):
    assert p.pick(cup, p.plan(cup))
    return len(p.robot.trace)


# ───────── 건네주기 ─────────
def test_lift_up_3n_opens_at_handover_point_then_backs_off(rig):
    cfg, w, robot, grip, p, cup = rig
    n0 = _pick(p, cup)
    lift_after(robot, cfg)
    assert p.hand_over(p.handover_plan()) is True
    assert p.held is None and w.held is None and grip.width() == cfg["gripper"]["width_open_mm"]
    hx = np.asarray(cfg["wrist"]["handover_xyz"], float)
    tr = robot.trace[n0:]
    assert max(v for _, v, _ in tr) <= cfg["wrist"]["vel_handover"] <= cfg["robot"]["vel_handover"]   # 천천히
    assert robot.current_xyz() == pytest.approx(hx + [0, 0, cfg["wrist"]["handover_retreat_mm"]])     # 연 뒤 위로 물러남
    assert hx[0] > 0 and hx[1] > 0                                                                       # +x와 +y 사이


def test_nobody_takes_it_so_it_goes_back_where_it_was(rig):
    cfg, w, robot, grip, p, cup = rig
    _pick(p, cup)
    assert p.hand_over(p.handover_plan()) is False
    assert p.held is None and np.hypot(*(w.get("red_cup_0").p[:2] - CUP)) < 1 and w.get("red_cup_0").pos[2] == 0


@pytest.mark.parametrize("n,last", [(-5.0, None), (2.0, None), (5.0, 0.1)])
def test_push_down_weak_lift_or_short_bump_does_not_open(rig, n, last):
    cfg, w, robot, grip, p, cup = rig
    _pick(p, cup)
    lift_after(robot, cfg, n=n, last_s=last)
    assert p.hand_over(p.handover_plan()) is False and np.hypot(*(w.get("red_cup_0").p[:2] - CUP)) < 1


def test_handover_point_in_forbidden_zone_is_refused_before_moving(rig):
    cfg, w, robot, grip, p, cup = rig
    n0 = _pick(p, cup)
    cfg["wrist"]["handover_xyz"] = [950, 0, 250]
    with pytest.raises(PickError, match="건네주러 가지 않아요"):
        p.handover_plan()
    assert len(robot.trace) == n0 and p.held is not None


def test_bump_on_the_way_stops_and_keeps_holding(rig):
    cfg, w, robot, grip, p, cup = rig
    _pick(p, cup)
    robot.tool_force = lambda: np.array([0, 0, 20.0 if robot.target is not None and robot.xyz[1] > 100 else 0, 0, 0, 0])
    with pytest.raises(PickError, match="건네주러 가다가"):
        p.hand_over(p.handover_plan())
    assert not robot.is_moving() and p.held is not None


@pytest.mark.parametrize("key,val", [("handover_xyz", [950, 0, 250]), ("vel_handover", 200), ("handover_up_sign", 0),
                                     ("handover_lift_n", 0)])
def test_config_rejects_unsafe_handover_settings(key, val):
    cfg = load_config()
    validate_config(cfg)
    cfg["wrist"][key] = val
    with pytest.raises(ConfigError):
        validate_config(cfg)


# ───────── 웹 요청 → 작업 ─────────
def _guard(cfg, tmp_path, **card):
    """방금 입력한 환자 카드. card로 항목을 바꾼다. card=None인 항목은 뺀다."""
    base = {"patient": "마네킹-1", "updated_at": datetime.now().astimezone().isoformat(), "npo": False,
            "fluid_limit_ml": 500, "swallow": "normal", "head_up": True, "allergies": []}
    base.update(card)
    path = tmp_path / "card.yaml"
    path.write_text(yaml.safe_dump({k: v for k, v in base.items() if v is not None}, allow_unicode=True), encoding="utf-8")
    return PatientGuard(cfg, card_file=path, fluid_log=tmp_path / "fluid.jsonl", nurse_log=tmp_path / "nurse.jsonl")


@pytest.fixture
def svc(rig, tmp_path):
    cfg, w, robot, grip, p, cup = rig
    s = SR.RobotService(cfg, robot, p, lambda want=None: ([cup], [], 0.0), say=lambda m: None,
                        guard=_guard(cfg, tmp_path))
    return s, rig


def _fetch_cup(s):
    assert s.fetch("컵")[0] == 202
    return s.run_job(*s.jobs.get_nowait())


@pytest.mark.parametrize("card,why", [({"npo": True}, "금식"), ({"npo": None}, "금식 여부"),
                                      ({"swallow": "impaired"}, "삼키기"), ({"fluid_limit_ml": 50}, "한도"),
                                      ({"updated_at": "2020-01-01T00:00:00+09:00"}, "오래"),
                                      ({"patient": None}, "이름"), ({"allergies": None}, "알레르기")])
def test_cup_is_refused_by_patient_card_without_moving_and_calls_nurse(svc, tmp_path, card, why):
    s, (cfg, w, robot, grip, p, cup) = svc
    s.guard = _guard(cfg, tmp_path, **card)
    assert _fetch_cup(s) == "refused" and robot.trace == []
    assert why in s.status.get()["message"] and s.status.get()["state"] == "idle"
    assert len(s.guard.calls) == 1 and why in s.guard.calls[0]["reason"]


def test_cup_is_refused_when_there_is_no_card(svc, tmp_path):
    s, (cfg, w, robot, grip, p, cup) = svc
    s.guard.card_path = tmp_path / "none.yaml"
    assert _fetch_cup(s) == "refused" and robot.trace == [] and len(s.guard.calls) == 1


def test_handed_cup_counts_toward_fluid_limit(svc):
    s, (cfg, w, robot, grip, p, cup) = svc
    lift_after(robot, cfg)
    assert _fetch_cup(s) == "handed"
    assert s.guard.fluid.today("마네킹-1") == 100


def test_cup_counts_even_if_stopped_while_backing_off(svc):
    s, (cfg, w, robot, grip, p, cup) = svc
    lift_after(robot, cfg)
    let_go = p.let_go

    def open_then_stop(up):
        let_go(up)
        s.ev.set()                                        # 손을 연 직후의 멈춤
    p.let_go = open_then_stop
    assert _fetch_cup(s) != "handed" and p.held is None
    assert s.guard.fluid.today("마네킹-1") == 100


def test_tissue_needs_no_patient_card(svc, tmp_path):
    s, _ = svc
    s.guard.card_path = tmp_path / "none.yaml"
    s._check_patient("티슈", ["tissue"])
    assert s.guard.calls == []


def test_fetch_hands_over_and_goes_home(svc):
    s, (cfg, w, robot, grip, p, cup) = svc
    lift_after(robot, cfg)
    assert s.fetch("컵")[0] == 202 and s.status.get()["state"] == "working"
    assert s.fetch("컵")[0] == 409                                         # 하나씩만
    kind, arg = s.jobs.get_nowait()
    assert s.run_job(kind, arg) == "handed"
    st = s.status.get()
    assert st["state"] == "idle" and st["result"] == "handed" and p.held is None
    assert robot.current_xyz() == pytest.approx(cfg["mock"]["start_xyz"])  # 홈


@pytest.mark.parametrize("item", ["", "가위", "칼"])
def test_unregistered_item_never_moves(svc, item):
    s, rig = svc
    code, body = s.fetch(item)
    assert code == 400 and "컵" in body["items"] and rig[2].trace == [] and s.jobs.empty()


def test_stop_while_moving_halts_and_waits_for_staff(svc):
    s, (cfg, w, robot, grip, p, cup) = svc
    w.add_event(w.after_ticks(15), lambda _: s.stop(), "웹 멈춤")
    s.fetch("컵")
    assert s.run_job(*s.jobs.get_nowait()) == "stopped"
    n = len(robot.trace)
    assert not robot.is_moving() and s.status.get()["state"] == "stopped"
    assert s.fetch("컵")[0] == 409 and len(robot.trace) == n               # 사람이 확인할 때까지 안 받는다
    s.recover()
    assert s.run_job(*s.jobs.get_nowait()) == "recovered" and s.status.get()["state"] == "idle"
    assert p.held is None and robot.current_xyz() == pytest.approx(cfg["mock"]["start_xyz"])


def test_stop_while_waiting_for_hand_keeps_object_then_staff_puts_it_back(svc):
    s, (cfg, w, robot, grip, p, cup) = svc
    hx = cfg["wrist"]["handover_xyz"]
    w.add_event(w.near(hx, 1), lambda _: w.add_event(w.after_time(1.0), lambda _: s.stop(), "기다리는 중 멈춤"))
    s.fetch("컵")
    assert s.run_job(*s.jobs.get_nowait()) == "stopped" and p.held is not None
    assert "잡고 있어요" in s.status.get()["message"]
    s.recover()
    assert s.run_job(*s.jobs.get_nowait()) == "recovered"
    assert p.held is None and np.hypot(*(w.get("red_cup_0").p[:2] - CUP)) < 1


def test_stop_before_any_motion_just_cancels(svc):
    s, (cfg, w, robot, grip, p, cup) = svc
    s.fetch("컵")
    s.stop()
    assert s.run_job(*s.jobs.get_nowait()) == "cancelled"
    assert robot.trace == [] and s.status.get()["state"] == "idle"


def test_error_after_moving_waits_for_staff(svc):
    s, (cfg, w, robot, grip, p, cup) = svc
    cfg["wrist"]["handover_xyz"] = [950, 0, 250]                         # 잡은 뒤 게이트가 거부
    s.fetch("컵")
    assert s.run_job(*s.jobs.get_nowait()) == "error" and s.status.get()["state"] == "error"
    assert p.held is not None and s.fetch("컵")[0] == 409


def test_nothing_found_is_refused_without_motion(svc):
    s, (cfg, w, robot, grip, p, cup) = svc
    s.look = lambda want=None: ([], [], 0.0)
    s.fetch("컵")
    assert s.run_job(*s.jobs.get_nowait()) == "refused" and robot.trace == []
    assert s.status.get()["state"] == "idle" and "안 보여요" in s.status.get()["message"]


# ───────── HTTP ─────────
def _req(url, body=None, token=None):
    r = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                               headers={"Content-Type": "application/json", **({"X-Robot-Token": token} if token else {})})
    try:
        with urllib.request.urlopen(r, timeout=5) as f:
            return f.status, json.loads(f.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_needs_token_and_routes(svc):
    s, rig = svc
    srv = SR.start_http(s, "127.0.0.1", 0, "abc")
    u = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert _req(u + "/state")[0] == 401 and _req(u + "/fetch", {"item": "컵"})[0] == 401
        code, st = _req(u + "/state", token="abc")
        assert code == 200 and st["state"] == "idle"
        assert _req(u + "/fetch", {"item": "가위"}, "abc")[0] == 400
        assert _req(u + "/fetch", {"item": "컵"}, "abc")[0] == 202
        assert _req(u + "/stop", {}, "abc") == (200, {"ok": True, "state": "stopping"})
    finally:
        srv.shutdown()
    assert rig[2].trace == []


def test_remote_host_without_token_does_not_start(monkeypatch, capsys):
    monkeypatch.delenv("ROBOT_TOKEN", raising=False)
    assert SR.main(["--dry-run", "--host", "0.0.0.0"]) == 2


def test_lift_sign_probe_math():
    m = _load("lift_sign", ROOT / "tools" / "probe" / "lift_sign.py")
    base = np.full(100, 0.8)
    assert m.sign_of(base, base + 4, 3.0)[0] == 1 and m.sign_of(base, base - 4, 3.0)[0] == -1
    assert m.sign_of(base, base + 1, 3.0)[0] == 0


# ───────── 뽑기만 (--pick-only) ─────────
@pytest.fixture
def tissue(rig):
    cfg, w, robot, grip, p, cup = rig
    cfg["wrist"]["targets"] = {"티슈": ["tissue"]}
    p.via, up, home = list(cfg["wrist"]["look_j"]), [], robot.move_home
    robot.move_home = lambda vel=None, joints=None: (up.append(bool(joints)), home(vel))
    s = SR.RobotService(cfg, robot, p, SR.dry_tissue, say=lambda m: None, pick_only=True)
    return s, cfg, w, robot, p, up


def test_pick_only_lifts_tissue_and_waits_without_going_to_the_person(tissue):
    s, cfg, w, robot, p, up = tissue
    assert s.fetch("컵")[0] == 400 and s.fetch("티슈")[0] == 202
    assert s.run_job(*s.jobs.get_nowait()) == "picked" and p.held.name == "tissue" and True not in up      # 중간 자세를 거치지 않는다
    assert robot.current_xyz() == pytest.approx([380, 0, cfg["wrist"]["tissue"]["lift_z"]])
    assert all(abs(q[1]) < 1 for q, _, _ in robot.trace)                    # 건네줄 곳(y 300)으로 가지 않는다
    assert s.status.get()["state"] == "idle" and s.fetch("티슈")[0] == 409  # 직원이 받을 때까지 다음 요청 안 받음
    n = len(robot.trace)
    s.release()
    assert s.run_job(*s.jobs.get_nowait()) == "released" and p.held is None and len(robot.trace) == n
    assert s.status.get()["state"] == "stopped" and s.fetch("티슈")[0] == 409
    s.recover()
    assert s.run_job(*s.jobs.get_nowait()) == "recovered" and s.fetch("티슈")[0] == 202


def push_at_lift(robot, cfg, n, last_s=None, grip=None):
    """뽑아 올린 자리에 멈춘 뒤 1초 지나면 그리퍼를 위로 n 뉴턴 민다."""
    t = {}

    def force():
        f = np.zeros(6)
        if abs(robot.xyz[2] - cfg["wrist"]["tissue"]["lift_z"]) < 1 and robot.target is None and grip.width() < 99:
            dt = robot.now() - t.setdefault("at", robot.now())
            if dt > 1.0 and (last_s is None or dt < 1.0 + last_s):
                f[2] = cfg["wrist"]["handover_up_sign"] * n
        return f
    robot.tool_force = force


def test_pick_only_nudge_up_opens_without_moving_and_waits_for_staff(tissue):
    s, cfg, w, robot, p, up = tissue
    push_at_lift(robot, cfg, 3.5, grip=p.g)
    s.fetch("티슈")
    assert s.run_job(*s.jobs.get_nowait()) == "released" and p.held is None
    assert p.g.width() == cfg["gripper"]["width_open_mm"]
    assert robot.current_xyz() == pytest.approx([380, 0, cfg["wrist"]["tissue"]["lift_z"]])   # 손이 가까우니 움직이지 않는다
    assert s.status.get()["state"] == "stopped" and s.fetch("티슈")[0] == 409


@pytest.mark.parametrize("n,last", [(-5.0, None), (2.5, None), (5.0, 0.1)])
def test_pick_only_keeps_holding_when_pulled_down_weak_or_bumped(tissue, n, last):
    s, cfg, w, robot, p, up = tissue
    push_at_lift(robot, cfg, n, last, p.g)
    s.fetch("티슈")
    assert s.run_job(*s.jobs.get_nowait()) == "picked" and p.held.name == "tissue"


def test_pick_only_stop_and_enter_work_while_waiting_for_the_nudge(tissue):
    s, cfg, w, robot, p, up = tissue
    say, seen = p.say, []

    def at_wait(m, act):
        say(m)
        if "위로 밀면" in m and not seen:
            seen.append(s.status.get()["state"])
            act()
    p.say = lambda m: at_wait(m, s.stop)
    s.fetch("티슈")
    assert s.run_job(*s.jobs.get_nowait()) == "stopped" and p.held is not None and seen == ["handover"]
    s.release()
    assert s.run_job(*s.jobs.get_nowait()) == "released"
    s.recover()
    s.run_job(*s.jobs.get_nowait())
    seen.clear()
    p.say = lambda m: at_wait(m, s.release)                                 # Enter → y
    s.fetch("티슈")
    t0 = robot.now()
    assert s.run_job(*s.jobs.get_nowait()) == "picked" and robot.now() - t0 < cfg["wrist"]["nudge_wait_s"]
    assert s.run_job(*s.jobs.get_nowait()) == "released" and p.held is None
    s.release()                                                             # 이미 놓은 뒤에 y를 눌러도 오류가 아니다
    assert s.run_job(*s.jobs.get_nowait()) == "released" and s.status.get()["state"] == "stopped"


@pytest.mark.parametrize("ticks", [3, 40, 90])
def test_pick_only_web_stop_halts(tissue, ticks):
    s, cfg, w, robot, p, up = tissue
    robot.xyz = np.array([500.0, 100.0, 300.0])                             # 세우러 가는 길부터 멈춤이 먹히는지
    w.add_event(w.after_ticks(ticks), lambda _: s.stop(), "웹 멈춤")
    s.fetch("티슈")
    assert s.run_job(*s.jobs.get_nowait()) == "stopped" and not robot.is_moving()
    assert s.status.get()["state"] == "stopped" and s.fetch("티슈")[0] == 409


def test_camera_picture_needs_token_and_is_never_old(svc, monkeypatch, tmp_path):
    import os

    from leash_arm.hw import view
    s, rig = svc
    f = tmp_path / "v.jpg"
    monkeypatch.setattr(view, "VIEW", f)
    srv = SR.start_http(s, "127.0.0.1", 0, "abc")
    u = f"http://127.0.0.1:{srv.server_address[1]}/camera.jpg"
    try:
        assert _req(u)[0] == 401 and _req(u, token="abc")[0] == 503                        # 토큰 없음 / 영상 없음
        f.write_bytes(b"jpegdata")
        with urllib.request.urlopen(urllib.request.Request(u, headers={"X-Robot-Token": "abc"}), timeout=5) as r:
            assert r.read() == b"jpegdata" and r.headers["Content-Type"] == "image/jpeg"
        os.utime(f, (1, 1))
        assert _req(u, token="abc")[0] == 503                                              # 멈춘 옛 사진
    finally:
        srv.shutdown()
