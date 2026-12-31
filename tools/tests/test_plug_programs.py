"""꽂기 시험 프로그램들: plug_push.py(힘 재기), plug_trial.py(꽂기만), plug_learned.py(강화학습 모델), wrench_sign.py. 가짜 팔만 쓴다. 장비를 안 움직인다."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in ("tools/act", "tools/probe"):
    sys.path.insert(0, str(ROOT / _p))
import plug_push as pp  # noqa: E402
import plug_trial as pt  # noqa: E402
import wrench_sign as ws  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot.act_arm import ActArm  # noqa: E402

@pytest.fixture(autouse=True)
def no_real_files(monkeypatch, tmp_path):
    """시험이 실물 기록을 덮어쓰지 않게."""
    monkeypatch.setattr(pp, "PLACE", tmp_path / "place.json")
    monkeypatch.setattr(pp, "OUT", tmp_path / "plug_push")


YES, SIM = (lambda t: True), ROOT / "venvs/sim/bin/python"


def z(arm):
    return joint_path.pose(arm.joints(), arm.links)[0][2]


# 힘 재기 -------------------------------------------------------------------

def test_push_measures_the_force_and_only_goes_straight_down():
    run = pp.mock_run(rub=5.0)
    start = joint_path.pose(run.arm.joints(), run.arm.links)[0]
    assert run.grab() == "" and run.push(0.019, 8.0) == "" and run.touched
    got = pp.read(run.arm.rows)
    assert got["deep_mm"] == pytest.approx(10.0, abs=0.6) and got["slide_n"] == pytest.approx(5.0, abs=0.6)
    for _, pts, _ in run.arm.log:
        for q in pts:
            p, lean = joint_path.pose(q, run.arm.links)
            assert np.hypot(*(p - start)[:2]) < 2e-4 and p[2] <= start[2] + 1e-4 and lean < 0.01


def test_push_is_slow_and_never_opens_the_hand_by_itself():
    run = pp.mock_run(rub=5.0)
    run.grab()
    run.push(0.019, 8.0)
    q0, pts, sec = run.arm.log[-1]
    assert (joint_path.pose(q0, run.arm.links)[0][2] - joint_path.pose(pts[-1], run.arm.links)[0][2]) / sec <= pp.TIP * 1.05
    assert run.arm.grips == ["close"]


def test_a_stiff_socket_stops_at_the_limit_before_it_is_in():
    run = pp.mock_run(rub=12.0)
    run.grab()
    assert run.push(0.019, 8.0) == "" and run.touched and pp.read(run.arm.rows)["deep_mm"] < 9.0


def test_with_no_resistance_it_stops_at_the_distance():
    run = pp.mock_run(rub=0.0)
    run.grab()
    a = z(run.arm)
    assert run.push(0.004, 8.0) == "" and not run.touched and a - z(run.arm) == pytest.approx(0.004, abs=3e-4)


def test_the_force_limit_goes_back_after_the_push_and_the_arm_can_leave():
    run = pp.mock_run()
    old = dict(run.c["force"])
    run.grab()
    run.push(0.019, 15.0)
    a = z(run.arm)
    assert run.c["force"] == old and run.free() == "" and z(run.arm) - a == pytest.approx(pp.UP, abs=0.002) and run.arm.width() > 0.09


def test_more_than_the_agreed_force_cannot_be_asked_for():
    for bad in ("16", "40", "nan", "0"):
        with pytest.raises(pp.argparse.ArgumentTypeError):
            pp.number(bad)
    assert pp.number("15") == 15.0


@pytest.mark.parametrize("what", ("no", "lean", "empty"))
def test_it_does_not_push_when_something_is_off(what):
    run, ask = pp.mock_run(), YES
    if what == "no":
        ask = lambda t: False
    elif what == "lean":
        run.arm.arm.q = run.arm.joints() + [0, 0, 0, 0, 0.1, 0]
    else:
        run.arm.arm.slip = "empty"
    pp.trial(run, 0.019, 8.0, ask, lambda t: "", keep=False)
    assert run.arm.log == []


def test_measuring_again_goes_back_down_to_the_same_place():
    run = pp.mock_run()
    a = z(run.arm)
    run.grab()
    run.push(0.004, 8.0)
    b = z(run.arm)
    run.free()
    assert pp.again(run, lambda t: False) == 1 and z(run.arm) == pytest.approx(b + pp.UP, abs=1e-3)
    assert pp.again(run, YES) == 0 and z(run.arm) == pytest.approx(b, abs=1e-3) and abs(a - b) < 0.005
    run.arm.close_gripper()
    assert "열려 있지" in run.down()


def test_pressing_from_above_goes_up_step_by_step_and_leaves():
    run, asked = pp.mock_top(need=18.0), []
    x = joint_path.pose(run.arm.joints(), run.c["limits"]["links"])[0]
    assert pp.top(run, lambda t: asked.append(t) or ("덜 들어갔" not in t or run.arm.arm.top > run.arm.arm.full), lambda t: "", keep=False) == 0
    assert run.arm.arm.top == pytest.approx(run.arm.arm.full) and run.arm.grips == ["close"]
    assert [int(t.split("N까지 누")[0][-2:]) for t in asked if "N까지 누" in t] == [20, 25]
    assert z2(run) == pytest.approx(x[2], abs=1e-3)           # 10cm보다 가까이서 출발했으니 출발한 높이까지만
    for _, pts, _ in run.arm.log:
        assert max(np.hypot(*(joint_path.pose(q, run.c["limits"]["links"])[0] - x)[:2]) for q in pts) < 3e-4


def test_touching_tells_whether_the_last_press_went_all_the_way(monkeypatch, capsys):
    for need, word in ((18.0, "끝까지 들어갔던"), (90.0, "덜 들어갔던")):
        kept, run = [], pp.mock_top(need=need)
        monkeypatch.setattr(pp, "save", kept.append)
        assert pp.top(run, YES, lambda t: "") == 0
        run = pp.mock_top()
        run.arm.arm.top = run.arm.arm.full                    # 사람이 손으로 끝까지 꽂았다
        capsys.readouterr()
        assert pp.top(run, YES, lambda t: "", steps=(), before=kept[-1]) == 0
        assert word in capsys.readouterr().out and kept[-1]["way"] == "touch" and kept[-1]["legs"] == []


def test_an_arm_left_on_the_charger_can_be_lifted(monkeypatch):
    kept, run = [], pp.mock_top()
    monkeypatch.setattr(pp, "save", kept.append)
    assert pp.top(run, lambda t: "위로" not in t, lambda t: "", steps=()) == 0          # 올라가지 않고 끝남
    low, n = z2(run), len(run.arm.log)
    assert pp.up(run, None, YES) == 1 and pp.up(run, {**kept[-1], "touch_z": low + 0.01}, YES) == 1 and len(run.arm.log) == n
    assert pp.up(run, kept[-1], YES) == 0 and z2(run) - low == pytest.approx(pp.UP, abs=1e-3)


def test_going_back_to_the_starting_place(monkeypatch, tmp_path):
    monkeypatch.setattr(pp, "PLACE", tmp_path / "place.json")
    run = pp.mock_top()
    links, high = run.c["limits"]["links"], run.way(0.06)[-1]
    p, r = joint_path.frame(high, links)
    off = joint_path.reach(high, p + [-0.04, -0.05, 0.02], r @ joint_path._turn(np.array([0.09, 0, 0])), links)
    run.arm.arm.q = np.array(off)
    assert pp.place(run, high, lambda t: False) == 0 and run.arm.log == []
    assert pp.place(run, high, YES) == 0 and np.abs(run.arm.joints() - high).max() < 0.002
    assert min(joint_path.pose(q, links)[0][2] for _, pts, _ in run.arm.log for q in pts) > pp.HIGH
    n = len(run.arm.log)
    assert pp.place(run, run.way(-0.10)[-1], YES) == 1 and len(run.arm.log) == n          # 낮은 곳으로는 가지 않는다
    far = high + [0.7, 0, 0, 0, 0, 0]
    assert pp.place(run, far, YES) == 1 and len(run.arm.log) == n


def test_home_and_back_to_the_pressing_place():
    run = pp.mock_top()
    links, spot = run.c["limits"]["links"], run.way(0.06)[-1]
    run.arm.arm.q, run.arm.arm.w = np.array(spot), 0.0012
    assert pp.home(run, lambda t: False) == 0 and run.arm.log == [] and run.arm.grips == []
    assert pp.home(run, YES) == 0 and pp.at_home(run) and run.arm.grips == ["open"]
    assert pp.place(run, spot, lambda t: False) == 0 and pp.at_home(run)
    n = len(run.arm.log)
    assert pp.place(run, spot, YES) == 0 and np.abs(run.arm.joints() - spot).max() < 0.002
    p = joint_path.pose(spot, links)[0]
    for legs in (run.arm.log[:n], run.arm.log[n:]):
        for q0, pts, sec in legs:
            tips = [joint_path.pose(q, links)[0] for q in joint_path.split(q0, pts, 0.01)]
            assert min(t[2] for t in tips) > p[2] - 0.002                                    # 누를 자리보다 낮게는 지나지 않는다
            assert np.linalg.norm(tips[-1] - tips[0]) / sec <= pp.TRAVEL["tip"] * 1.05
    low = [joint_path.pose(q, links)[0] for q0, pts, _ in run.arm.log[n:] for q in pts]
    assert all(np.hypot(*(t - p)[:2]) < 0.002 for t in low if t[2] < p[2] + 0.02)            # 마지막은 곧게 내려온다


def test_home_does_not_start_from_the_charger_or_a_bad_place(capsys):
    run = pp.mock_top()
    run.arm.arm.q = np.array(run.way(-0.03)[-1])
    assert pp.home(run, YES) == 1 and run.arm.log == [] and "너무 낮아요" in capsys.readouterr().out
    assert pp.back(run, YES) == 0 and run.arm.log == []


def test_the_hand_does_not_keep_pressing_hard_while_it_asks():
    """32N으로 누른 채 질문을 기다리다 로봇이 충돌로 보고 안전 정지했다 (실물 2026-12-29)."""
    run, held = pp.mock_top(need=90.0), []
    assert pp.top(run, lambda t: held.append(float(run.arm.arm.force()[2])) or True, lambda t: held.append(float(run.arm.arm.force()[2])) or "", keep=False) == 0
    assert run.r.peak_n > pp.STEPS[-1] and max(held) < 10.0


def test_upright_keeps_the_fingertip_where_it_is():
    run = pp.mock_top()
    links, q = run.c["limits"]["links"], run.way(0.06)[-1]
    p, r = joint_path.frame(q, links)
    lean = joint_path.reach(q, p, r @ joint_path._turn(np.array([0.033, 0.01, 0])), links)
    assert joint_path.pose(lean, links)[1] > 0.03
    up = pp.upright(lean, links)
    at, tilt = joint_path.pose(up, links)
    assert np.linalg.norm(at - p) < 1e-4 and tilt < 1e-3 and np.abs(up - q).max() < 0.02


def test_keys_typed_while_moving_are_not_an_answer():
    """움직이는 동안 친 Enter가 다음 움직임의 '예'가 되면 안 된다."""
    import pty
    import time
    code = "import sys, time; sys.path.insert(0, 'tools/act'); import real_trial as rt; print('준비', flush=True); time.sleep(1.0); print('답', rt.ask('?'), flush=True)"
    me, term = pty.openpty()
    p = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, stdin=term, stdout=subprocess.PIPE, text=True)
    assert "준비" in p.stdout.readline()
    os.write(me, b"\n")
    time.sleep(2.0)
    os.write(me, b"q\n")
    assert "답 False" in p.communicate(timeout=20)[0]


def test_it_stops_pressing_when_it_is_all_the_way_in(capsys):
    run, asked = pp.mock_top(need=22.0), []
    assert pp.top(run, lambda t: asked.append(t) or True, lambda t: "", keep=False, full=run.arm.arm.full) == 0
    assert [int(t.split("N까지 누")[0][-2:]) for t in asked if "N까지 누" in t] == [20, 25] and "더 누르지 않" in capsys.readouterr().out


def z2(run):
    return joint_path.pose(run.arm.joints(), run.c["limits"]["links"])[0][2]


def test_pressing_from_above_never_passes_the_last_step():
    run = pp.mock_top(need=90.0)
    seen, real = [], run.arm.arm.force
    run.arm.arm.force = lambda: seen.append(real()) or seen[-1]

    def ask(text):
        run.arm.arm.fast = 2 if "N까지 누" in text else 10      # 누르는 동안은 진짜 팔에 가깝게. 빠르면 서는 동안 훨씬 더 눌린다
        return True
    assert pp.top(run, ask, lambda t: "", keep=False) == 0
    assert max(pp.STEPS) == 25.0 and 25.0 < max(f[2] for f in seen) < 29.0 and run.arm.arm.top > run.arm.arm.full      # 서는 동안 더 눌린 것까지


@pytest.mark.parametrize("extra, times, code", ((3.0, 999999, 0), (6.0, 2, 0), (6.0, 999999, 1)))
def test_force_from_moving_alone_is_not_a_touch(extra, times, code, capsys):
    """움직이기만 해도 힘이 읽힌다 (실물 2026-12-29: 허공에서 3.0N이라 충전기 30mm 위에서 닿았다고 했다)."""
    run, asked, left = pp.mock_top(), [], [times]
    real, high = run.arm.arm.force, run.arm.arm.top

    def force():
        f = real()
        if run.arm.arm.path is not None and left[0] > 0 and f[2] == 0:
            left[0] -= 1
            return f + [extra, 0, 0]
        return f
    run.arm.arm.force = force
    assert pp.top(run, lambda t: asked.append((t, z2(run))) or True, lambda t: "", keep=False) == code
    pressed = [h for t, h in asked if "N까지 누" in t]
    assert bool(pressed) == (code == 0) and all(h < high + 1e-4 for h in pressed)      # 충전기에 닿기 전에는 누르겠다고 묻지 않는다
    assert ("닿은 것이 아닙니다" in capsys.readouterr().out) == (extra > pp.TOUCH_N)


@pytest.mark.parametrize("need, last", ((33.0, 34.0), (99.0, 40.0)))
def test_finding_the_force_goes_up_one_newton_at_a_time(need, last):
    run, held, kept = pp.mock_top(need=need, left=0.002), [], []

    def ask(text):
        run.arm.arm.fast = 3 if "N까지 누" in text else 10
        held.append(float(run.arm.arm.force()[2]))
        return True
    old, pp.save = pp.save, kept.append
    try:
        assert pp.top(run, ask, lambda t: "", steps=pp.FIND, full=run.arm.arm.full) == 0
    finally:
        pp.save = old
    tried = [d["limit_n"] for d in kept[0]["legs"]]
    assert tried == list(pp.FIND)[:len(tried)] and tried[-1] <= last and max(pp.FIND) == 40.0 and max(np.diff(pp.FIND[1:])) == 1.0
    assert (run.arm.arm.top == pytest.approx(run.arm.arm.full)) == (need < 40) and (tried[-1] == 40.0) == (need > 40)
    assert max(held) < 10.0 and run.r.peak_n < tried[-1] + 2.0


def rocked(run, ask=YES, full=True):
    kept = []
    pp.save, old = kept.append, pp.save
    try:
        code = pp.top(run, ask, lambda t: "", full=run.arm.arm.full if full else None, rock=True)
    finally:
        pp.save = old
    return code, kept[0]["legs"] if kept else []


def test_pressing_both_sides_in_turn_frees_a_jammed_plug():
    run = pp.mock_top(jam=0.003)
    links, seen, real = run.c["limits"]["links"], [], run.arm.arm.force
    at, r = joint_path.frame(run.arm.joints(), links)
    run.arm.arm.force = lambda: seen.append((joint_path.pose(run.arm.arm.joints(), links)[0] - at, real()[2])) or np.array([0, 0, seen[-1][1]])
    code, legs = rocked(run)
    assert code == 0 and run.arm.arm.top == pytest.approx(run.arm.arm.full) and [d.get("side") for d in legs] == [None, None, 1, -1, 1, -1]
    along, across = np.array([d @ r[:, 1] for d, _ in seen]), np.array([d @ r[:, 0] for d, _ in seen])
    assert max(along) == pytest.approx(pp.ASIDE, abs=3e-4) and min(along) == pytest.approx(-pp.ASIDE, abs=3e-4) and np.abs(across).max() < 3e-4      # 핀이 늘어선 긴 쪽으로만
    assert max(f for _, f in seen) < 30.0
    moved = [(a[0], b[0], fa) for (a, fa), (b, fb) in zip(seen, seen[1:]) if np.abs((b - a)[:2]).max() > 1e-4]
    assert moved and all(f == 0.0 for _, _, f in moved)      # 누른 채로 옆으로 끌지 않는다


def test_pressing_both_sides_gives_up_when_nothing_moves(capsys):
    run, asked = pp.mock_top(jam=0.003, bite=0.0), []
    code, legs = rocked(run, lambda t: asked.append(t) or True)
    assert code == 0 and sum("번째 바퀴" in t for t in asked) == 2 and len(legs) == 6
    assert "더 들어가지 않아" in capsys.readouterr().out


def test_pressing_both_sides_asks_first_and_stops_when_the_plug_is_gone(capsys):
    run = pp.mock_top(jam=0.003)
    code, legs = rocked(run, lambda t: "번째 바퀴" not in t)
    assert code == 0 and len(legs) == 2
    run = pp.mock_top(jam=0.003)

    def ask(text):
        if "번째 바퀴" in text:
            run.arm.arm.top = run.arm.arm.full = -1.0        # 충전기가 넘어졌다
        return True
    full = run.arm.arm.full
    code = pp.top(run, ask, lambda t: "", keep=False, full=full, rock=True)
    assert code == 1 and "윗면에 닿지 않아요" in capsys.readouterr().out and z2(run) > full - 0.006


def test_the_optional_last_press_is_slower_and_lets_go_at_once():
    run, held = pp.mock_top(need=90.0), []

    def ask(text):
        run.arm.arm.fast = 2 if "N까지 누" in text else 10
        held.append(float(run.arm.arm.force()[2]))
        return True
    assert pp.top(run, ask, lambda t: "", steps=(*pp.STEPS, pp.HARD), keep=False) == 0
    assert 30.0 < run.r.peak_n < 32.0 and max(held) < 10.0
    down = [np.linalg.norm(joint_path.pose(pts[-1], run.c["limits"]["links"])[0] - joint_path.pose(q0, run.c["limits"]["links"])[0]) / sec for q0, pts, sec in run.arm.log]
    assert min(down) <= pp.GENTLE * 1.05


def test_pressing_from_above_is_slow_near_the_charger():
    run = pp.mock_top()
    pp.top(run, YES, lambda t: "", keep=False)
    down = [(joint_path.pose(q0, run.c["limits"]["links"])[0][2] - joint_path.pose(pts[-1], run.c["limits"]["links"])[0][2], sec) for q0, pts, sec in run.arm.log]
    down = [far / sec for far, sec in down if far > 0]        # 올라가는 것은 뺀다
    assert len(down) >= 4 and down[0] <= pp.DROP * 1.05 and max(down[1:]) <= pp.TIP * 1.05


@pytest.mark.parametrize("what", ("no", "full", "nothing"))
def test_pressing_from_above_stops_when_something_is_off(what):
    run = pp.mock_top()
    if what == "full":
        run.arm.arm.held = 0.026                              # 손가락 사이에 충전기가 있다
    if what == "nothing":
        run.arm.arm.top = run.arm.arm.full = -1.0
    code = pp.top(run, (lambda t: False) if what == "no" else YES, lambda t: "", keep=False)
    assert code == (0 if what == "no" else 1) and (run.arm.log == []) == (what != "nothing")


def test_ctrl_c_stops_the_push():
    run = pp.mock_run()
    run.grab()
    run.watch = lambda: "사람이 멈춤"
    assert run.push(0.019, 8.0) == "사람이 멈춤" and not run.arm.moving() and "open" not in run.arm.grips


# 꽂기만 --------------------------------------------------------------------

def go(way, ask=YES, **kw):
    cfg, arm, thing = pt.table(**kw)
    run = pt.make(cfg, arm, way)
    return (*pt.trial(run, way, ask), run, arm, thing)


def home(run, arm):
    return np.abs(arm.joints() - run.c["start_joints"]).max() < 0.01 and arm.grips[-1] == "open"


def test_hold_puts_it_back():
    res, _, run, arm, _ = go("hold")
    assert res == "ok" and home(run, arm) and arm.bodies[0].y == pytest.approx(0.17, abs=0.003) and run.tries == 0


def test_the_old_way_plugs_it_in():
    res, _, run, arm, _ = go("rule")
    assert res == "ok" and home(run, arm) and arm.bodies[0].y == pytest.approx(-0.10, abs=0.004) and run.tries > 1 and run.seek_s > 0


def test_the_carry_to_the_strip_is_slow_and_uses_the_travel_limit():
    """실물 2026-12-29: 닿은 것이 없는데 빨리 출발하느라 8.4N으로 읽혀 멈췄다."""
    _, _, run, _, thing = go("rule")
    far = [t for t in run.r.trace if t["to"][1] < 0 and t["to"][2] > 0.2]
    assert far and far[0]["limit"][:2] == [15.0, 15.0] and far[0]["s"] > 0.27 / thing["plug"]["carry"]
    g, at = thing["plug"], [t for t in run.r.trace if t["to"][1] < 0]
    z, quick, slow = g["socket"][2] + g["pin"] + g["clear"], at[1], at[2]      # 구멍 조금 위까지는 빨리, 거기서부터 천천히. 둘 다 8N
    assert quick["to"][2] == pytest.approx(z + g["near"], abs=0.002) and slow["to"][2] == pytest.approx(z, abs=0.002)
    assert quick["limit"][0] == slow["limit"][0] == 8.0 and slow["s"] > g["near"] / g["tip"] * 0.95
    down = [t for t in run.r.trace if t["to"][1] > 0 and t["to"][2] < 0.1]
    assert down[0]["limit"][0] == 8.0                           # 집으러 내려갈 때는 그대로


def test_saying_no_after_the_pick_puts_it_back():
    res, _, run, arm, _ = go("rule", ask=lambda t: False)
    assert res == "missed" and home(run, arm) and arm.bodies[0].y == pytest.approx(0.17, abs=0.003)


# 꽂고 놓은 뒤 위에서 누르기 (--press) -------------------------------------------

def covered(way="rule", jam=0.0056, ask=YES):
    cfg, arm, thing = pt.table(hole=(0.0, 0.0) if way == "rl" else (0.0016, -0.0009))
    arm.jam = jam
    run = pt.hover(pt.make(cfg, arm, way))
    return (*pt.trial(run, way, ask), run, arm)


@pytest.mark.parametrize("way", ["rule", "rl"])
def test_a_covered_socket_lets_go_and_waits_above_ready_to_press(way):
    res, msg, run, arm = covered(way)
    z = run._tip(arm.joints())[0][2]
    assert res == "ok" and "위에서 눌러야" in msg and arm.grips[-1] == "open" and arm.bodies[0].y == pytest.approx(-0.10, abs=0.004)
    assert run.left == pytest.approx(0.0056, abs=0.002) and z == pytest.approx(run.above, abs=0.002) and z >= pp.HIGH
    p = pp.Push(run.c, arm)
    assert pp.ready(p, pp.REACH, 0.0) == "" and not isinstance(pp.homeward(arm.joints(), run.c), str)


def test_going_home_leaves_the_force_over_time(monkeypatch):
    """헛멈춤인지 정말 닿은 것인지, 멈춘 뒤에 볼 수 있어야 한다 (실물 2026-12-29: 홈으로 가다 멈췄는데 기록이 없었다)."""
    run, saved = pp.mock_top(), []
    run.arm.arm.q = np.array(run.way(0.06)[-1])
    monkeypatch.setattr(pp, "save", saved.append)
    assert pp.home(run, YES, True) == 0
    legs = saved[0]["trace"]
    assert saved[0]["way"] == "home" and saved[0]["why"] == "" and len(legs) >= 2 and all(g["forces"] for g in legs)


def test_too_shallow_to_stand_is_not_let_go():
    res, msg, run, arm = covered(jam=0.013)
    assert res == "missed" and "막혔어요" in msg and home(run, arm) and arm.bodies[0].y == pytest.approx(0.17, abs=0.003)


def test_without_press_a_covered_socket_still_stops_there():
    cfg, arm, _ = pt.table()
    arm.jam = 0.0056
    res, msg = pt.trial(pt.make(cfg, arm, "rule"), "rule", YES)
    assert res == "halted" and "덜 들어가고" in msg and arm.grips[-1] != "open"


def test_the_last_press_goes_no_further_than_agreed():
    assert max(pt.PRESS) == 40.0 and list(pt.PRESS) == sorted(pt.PRESS)


def test_unmeasured_places_and_unapproved_things_do_not_move():
    cfg, arm, thing = pt.table()
    thing["plug"]["socket"] = None
    with pytest.raises(pt.side_pick.NoWay, match="재지 않았"):
        pt.make(cfg, arm, "rule")
    from bedside_core.config import config_path, load_config
    from bedside_robot.top_pick import NotApproved, setup
    act, side, top = (load_config(config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml"))
    top["things"]["adapter"]["approved"] = False                # 승인을 되돌리면 다시 거부한다
    with pytest.raises(NotApproved):
        setup(act, side, top, "adapter", moves=True)


def test_a_hard_press_can_still_be_lifted_off():
    """빗나간 자리에서 세게 눌린 채 서면 남은 힘이 이동 한계(15N)를 넘는다. 전에는 들지 못하고 그 자리에 섰다."""
    cfg, arm, _ = pt.table(rub=10.0, fast=400)                # 이 가짜 팔은 빗나가면 rub + 10N 넘게 눌린 채 막힌다
    cfg["things"]["adapter"]["plug"]["push_n"] = 12
    run = pt.make(cfg, arm, "rule")
    lift, left = run._lift, []

    def slowly(*a):                                           # 드는 동안은 진짜 팔처럼 천천히. 빠르면 힘을 보기 전에 다 떨어진다
        left.append(float(arm.force()[2]))
        arm.fast = 2
        lift(*a)
        arm.fast = 400
    run._lift = slowly
    res = pt.trial(run, "rule", YES)
    assert res[0] == "ok" and max(left) > cfg["give"]["force_n"], (res, left)


def test_the_lift_waits_for_the_late_force():
    """실물 2026-12-29: 7.9N에 섰는데 들자마자 20.9N이 읽혀 멈췄다. 힘이 다 읽힌 뒤에 들기 시작한다."""
    import time
    cfg, arm, thing = pt.table()
    from bedside_core.config import config_path, load_config
    assert load_config(config_path(ROOT, "top.yaml"))["things"]["adapter"]["plug"]["settle_s"] >= 0.3
    thing["plug"]["settle_s"] = 0.3
    run, seen, t0 = pt.make(cfg, arm, "rule"), [], time.monotonic()
    arm.force = lambda: np.array([0, 0, 7.9 if time.monotonic() - t0 < 0.2 else 20.9])
    run.end = t0 + 60
    run._slide = lambda *a: seen.append(float(arm.force()[2]))
    run._lift((0.0, 0.0), 0.1)
    assert seen == [20.9] and run.pressed


# 강화학습 모델 --------------------------------------------------------------

def test_the_model_file_is_the_registered_one():
    b = pt.Brain(pt.MODEL)
    assert b.name == "plug-ppo v1" and b.sha.startswith("7e4e187096af") and (b.keep, b.most, b.fixes, b.shift) == (6, 40, 5, 0.001)


def test_the_model_plugs_it_in_when_the_place_is_right():
    res, _, run, arm, _ = go("rl", hole=(0.0, 0.0))
    assert res == "ok" and home(run, arm) and len(run.log) == run.tries == 1


def test_the_model_never_leaves_the_search_circle_and_gives_up():
    res, msg, run, arm, thing = go("rl", hole=(0.02, 0.0), fast=200)
    assert res == "missed" and "못 찾" in msg and home(run, arm) and run.tries == 40
    assert max(np.hypot(*v[:2]) for v in run.log) <= 1.0 + 1e-6
    s = thing["plug"]["socket"]
    low = [p for _, pts, _ in arm.log for p in (joint_path.pose(q, arm.links)[0] for q in pts) if p[2] < s[2] + 0.021 and abs(p[1] - s[1]) < 0.05]
    assert max(np.hypot(p[0] - s[0], p[1] - s[1]) for p in low) < thing["plug"]["search"] + 3e-4


def test_a_broken_force_reading_or_answer_stops_the_arm():
    cfg, arm, _ = pt.table()
    run = pt.make(cfg, arm, "rl")
    arm.wrench = lambda: np.full(6, np.nan)
    assert pt.trial(run, "rl", YES)[0] == "halted" and "open" not in arm.grips
    run.brain.net[-1][1][:] = np.nan
    with pytest.raises(Exception, match="숫자"):
        run.brain([np.zeros(11)], False, 0)


@pytest.mark.skipif(not SIM.exists(), reason="venvs/sim이 없음")
def test_the_robot_code_does_what_was_learned_in_the_sim():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"OMP_NUM_THREADS": "1"}
    r = subprocess.run([SIM, ROOT / "tools/rl/plug/robot_check.py", "--n", "24", "--workers", "4"], check=False, env=env, capture_output=True, text=True, timeout=200)
    assert "둘이 똑같은 시도: 24 / 24" in r.stdout, r.stdout + r.stderr[-1500:]


def test_the_arm_gives_force_and_torque():
    class Dr:
        def get_tool_force(self):
            return [1.0, 2.0, 3.0, 0.1, 0.2, 0.3]
    arm = ActArm.__new__(ActArm)
    arm.dr = Dr()
    assert arm.wrench().tolist() == [1.0, 2.0, 3.0, 0.1, 0.2, 0.3] and arm.force().tolist() == [1.0, 2.0, 3.0]


# 토크 확인 -------------------------------------------------------------------

def pushed(height, sign=1.0, at=0.0, n=5.0):
    """기준점에서 at만큼 아래가 손끝일 때, 손끝에서 height 위를 앞으로 n만큼 민 것."""
    f = np.array([n, 0.0, 0.0])
    return np.r_[f, sign * np.cross([0, 0, height - at], f)]


def test_torque_sign_and_place():
    assert ws.judge(pushed(0.0), pushed(0.1))[0]
    ok, text = ws.judge(pushed(0.0, -1), pushed(0.1, -1))
    assert not ok and "반대" in text
    ok, text = ws.judge(pushed(0.0, at=0.213), pushed(0.1, at=0.213))
    assert not ok and "21cm 위" in text
    assert "약하게" in ws.judge(pushed(0.0, n=1.0), pushed(0.1))[1]
    assert "힘의 부호" in ws.judge(pushed(0.0, n=-5.0), pushed(0.1))[1]


def test_torque_we_cannot_trust_is_left_out():
    """실물 2026-12-29: 손끝과 10cm 위를 밀어도 토크가 같게 나왔다."""
    cfg, arm, thing = pt.table()
    arm.wrench = lambda: np.array([1.0, 2.0, 3.0, 0.4, 0.5, 0.6])
    run = pt.make(cfg, arm, "rl")
    run.end = float("inf")
    assert thing["plug"]["torque"] is False and run._wrench().tolist() == [1, 2, 3, 0, 0, 0]
    thing["plug"]["torque"] = True
    assert run._wrench()[3:] == pytest.approx([0.4, 0.5, 0.6])


def test_starting_off_the_hole_on_purpose_stays_inside_the_search():
    cfg, _, thing = pt.table()
    x, y = thing["plug"]["socket"][:2]
    pt.shift(cfg, (1.5, -1.0))
    assert thing["plug"]["socket"][:2] == pytest.approx([x + 0.0015, y - 0.001]) and pt.OFF < thing["plug"]["search"]
    with pytest.raises(ValueError):
        pt.shift(cfg, (2.0, 2.0))
    rows = [{"way": "rl", "result": "ok", "tries": 2, "seek_s": 9.0, "peak_n": 9.0, "off_mm": o} for o in (None, [1.5, 1.0])]
    assert len(pt.report(rows).splitlines()) == 2


def test_report_compares_the_two_ways():
    rows = [{"way": w, "result": r, "tries": n, "seek_s": 10.0 * n, "peak_n": 9.0} for w, r, n in (("rule", "ok", 3), ("rule", "missed", 29), ("rl", "ok", 2), ("rl", "missed", 0))]
    assert pt.report(rows).splitlines()[0].startswith("기존 방식: 성공 1 / 2") and "강화학습: 성공 1 / 1" in pt.report(rows)


def test_the_full_depth_comes_from_the_settings_not_from_local_logs():
    """2026-12-30: 잰 높이가 git에 없는 logs/에만 있어 다른 PC에서 출발하지 못했다."""
    from bedside_core.config import config_path, load_config
    plug = load_config(config_path(ROOT, "top.yaml"))["things"]["adapter"]["plug"]
    assert pp.notes() == []                                       # 기록이 하나도 없는 PC
    assert pt.last_full() == plug["full"] and 0.005 < plug["full"] - plug["socket"][2] < 0.05      # 꽂힌 것을 쥔 손끝보다 윗면이 조금 높다
