"""가짜 DSR·Modbus로만 시험한다. 드라이버와 장비를 쓰지 않는다."""
import math
import threading
import time
from pathlib import Path

import pytest
import yaml

from bedside_robot.real_arm import RealArm, RobotError, check_startup, tool_problems
from bedside_robot.rg2 import Rg2

ROOT = Path(__file__).resolve().parents[4]
CFG = yaml.safe_load((ROOT / "ros2_ws" / "src" / "bedside_robot" / "config" / "real.yaml").read_text(encoding="utf-8"))


class Done:
    def done(self):
        return True


class Client:
    def __init__(self, dr, ready=True, works=True):
        self.dr, self.ready, self.works, self.sent = dr, ready, works, []

    def service_is_ready(self):
        return self.ready

    def call_async(self, req):
        self.sent.append(req.stop_mode)
        if self.works:
            self.dr.ticks = 0
        return Done()


class Dr:
    def __init__(self, ticks=3, ret=0, halt=None, arrive=True):
        self.ticks, self.ret, self.halt, self.arrive = ticks, ret, halt, arrive
        self.moves = []

    def posj(self, *j):
        return list(j)

    def amovej(self, j, vel, acc):
        self.moves.append((j, vel, acc))
        return self.ret

    def check_motion(self):
        if self.halt:
            self.halt.set()
        if self.ticks > 0:
            self.ticks -= 1
            return 2
        return 0

    def get_current_posj(self):
        return self.moves[-1][0] if self.arrive else [0.0] * 6


class Req:
    stop_mode = None


def arm(dr, **kw):
    a = dict(CFG["arm"], look_joints={"table": [0, 0, math.pi / 2, 0, math.pi / 2, 0]},
             poll_s=0.001, stop_timeout_s=0.05, start_wait_s=0.03)
    return RealArm(a, dr, Client(dr, **kw), Req)


def test_unmeasured_pose_is_refused():
    real = RealArm(CFG["arm"], None, None, Req)
    assert not real.can_look("table") and not real.can_deliver


def test_move_converts_to_degrees():
    dr = Dr()
    assert arm(dr).look("table", threading.Event())
    j, vel, acc = dr.moves[0]
    assert j == pytest.approx([0, 0, 90, 0, 90, 0]) and vel == pytest.approx(10, abs=0.01)


def test_halt_while_moving_stops_and_confirms():
    halt = threading.Event()
    dr = Dr(ticks=1000, halt=halt)
    real = arm(dr)
    assert not real.look("table", halt)
    assert real.stop_client.sent and set(real.stop_client.sent) == {1} and not real.fault


def test_stop_not_confirmed_is_fault():
    halt = threading.Event()
    real = arm(Dr(ticks=10**6, halt=halt), works=False)
    with pytest.raises(RobotError):
        real.look("table", halt)
    assert real.fault


@pytest.mark.parametrize("dr", [Dr(ret=-1), Dr(arrive=False)])
def test_move_failure_raises(dr):
    with pytest.raises(RobotError):
        arm(dr).look("table", threading.Event())


def test_no_stop_service_no_move():
    dr = Dr()
    with pytest.raises(RobotError):
        arm(dr, ready=False).look("table", threading.Event())
    assert not dr.moves


def test_tool_problems():
    a = CFG["arm"]
    assert not tool_problems(a, a["tool_name"], a["tcp_name"], [0, 0, 213], [0, 0, 0])
    assert len(tool_problems(a, "", "", [0, 0, 0], [0, 0, 0])) == 3


class LateStart(Dr):
    """출발 명령 뒤 잠시 '정지'로 읽히다가 움직인다. 첫 정지는 거절된다."""

    def __init__(self, halt):
        super().__init__(ticks=10**6, halt=None)
        self.stop_at, self.reads = halt, 0

    def check_motion(self):
        self.reads += 1
        if self.reads <= 5:
            return 0
        return super().check_motion()

    def amovej(self, j, vel, acc):
        self.stop_at.set()
        return super().amovej(j, vel, acc)


class FirstStopFails(Client):
    def call_async(self, req):
        self.sent.append(req.stop_mode)
        if len(self.sent) > 1:
            self.dr.ticks = 0
        return Done()


def test_stop_before_motion_starts_is_resent():
    halt = threading.Event()
    dr = LateStart(halt)
    real = arm(dr)
    real.stop_client = FirstStopFails(dr)
    assert not real.look("table", halt)
    assert len(real.stop_client.sent) >= 2 and dr.ticks == 0 and not real.fault


class Startup:
    srv_name = "/dsr01/dsr_controller2/motion/move_stop"

    def __init__(self, ready):
        self.ready = ready

    def wait_for_service(self, timeout_sec):
        return self.ready


@pytest.mark.parametrize("ready,count", [(False, 1), (True, 2)])
def test_startup_refuses(ready, count):
    with pytest.raises(RobotError):
        check_startup(dict(CFG["arm"], discovery_settle_s=0), None, Startup(ready), lambda name: count)


class Reply:
    def __init__(self, error=False, value=0):
        self.error, self.registers = error, [value]

    def isError(self):
        return self.error


class Modbus:
    def __init__(self, width=500, error=False):
        self.width, self.error, self.writes = width, error, []

    def write_register(self, reg, val, slave=0):
        self.writes.append((reg, val, slave))
        return Reply(self.error)

    def read_holding_registers(self, reg, count=1, slave=0):
        assert slave == 65
        return Reply(value=self.width if reg == 275 else 0)


def test_rg2_units_and_width():
    g = dict(CFG["gripper"], settle_s=0)
    cli = Modbus()
    grip = Rg2(g, cli)
    assert grip.close() and grip.width() == pytest.approx(0.05)
    grip.open()
    assert (1, 1000, 65) in cli.writes and all(s == 65 for _, _, s in cli.writes)


def test_rg2_write_error():
    with pytest.raises(RobotError):
        Rg2(CFG["gripper"], Modbus(error=True)).open()


@pytest.mark.parametrize("status,bad", [(0, False), (2, False), (4, True), (8, True), (16, True), (32, True), (64, True)])
def test_rg2_safety_switch_is_an_error(status, bad):
    """상태 bit1은 '잡음'이라 괜찮고, bit2~6(안전 스위치)이 걸리면 명령이 먹지 않는다."""
    cli = Modbus()
    read = cli.read_holding_registers
    cli.read_holding_registers = lambda reg, count=1, slave=0: Reply(value=status) if reg == 268 else read(reg, count, slave)
    grip = Rg2(dict(CFG["gripper"], settle_s=0), cli)
    if bad:
        with pytest.raises(RobotError, match="안전 오류"):
            grip.close()
    else:
        assert grip.close()


def test_rg2_says_the_safety_switch_even_while_it_reports_busy():
    """실물 2026-12-27: 쥔 병을 힘으로 빼 S1이 걸렸는데 "시간 초과"라고만 했다."""
    cli = Modbus()
    read = cli.read_holding_registers
    cli.read_holding_registers = lambda reg, count=1, slave=0: Reply(value=73) if reg == 268 else read(reg, count, slave)
    with pytest.raises(RobotError, match="안전 오류"):
        Rg2(dict(CFG["gripper"], settle_s=0, cmd_timeout_s=0.02, poll_s=0.005), cli).open()


def test_rg2_that_stays_busy_or_cannot_be_read_is_an_error():
    cli, seen = Modbus(), []
    read = cli.read_holding_registers
    cli.read_holding_registers = lambda reg, count=1, slave=0: Reply(value=1) if reg == 268 else read(reg, count, slave)
    grip = Rg2(dict(CFG["gripper"], settle_s=0, close_timeout_s=0.05, poll_s=0.01), cli)
    grip.on_width = seen.append
    with pytest.raises(RobotError, match="시간 초과"):
        grip.close()
    assert seen and set(seen) == {0.05}
    cli.read_holding_registers = lambda reg, count=1, slave=0: Reply(error=True)
    with pytest.raises(RobotError, match="읽기 실패"):
        grip.width()


def test_rg2_width_below_zero_is_not_65_metres():
    assert Rg2(CFG["gripper"], Modbus(width=65530)).width() == pytest.approx(-0.0006)


@pytest.mark.parametrize("tool,ok", [("same", True), ("other", False)])
def test_startup_checks_the_tool_on_the_pendant(tool, ok):
    from types import SimpleNamespace as N
    a, asked = dict(CFG["arm"], discovery_settle_s=0), []
    dr = N(check_motion=lambda: asked.append(1) or 0, get_current_posx=lambda: ([0, 0, a["tcp_length"] * 1000], 0), get_tcp=lambda: a["tcp_name"],
           get_tool=lambda: a["tool_name"] if tool == "same" else "", get_current_tool_flange_posx=lambda: [0, 0, 0])
    if ok:
        check_startup(a, dr, Startup(True), lambda name: 1)
        assert asked                                       # 서비스가 보여도 답하는지 물어본다
    else:
        with pytest.raises(RobotError, match="툴"):
            check_startup(a, dr, Startup(True), lambda name: 1)


def test_a_driver_that_never_answers_is_given_up():
    from types import SimpleNamespace as N

    from bedside_robot.real_arm import TimedRclpy
    spins, r = [], None
    r = TimedRclpy(N(spin_until_future_complete=lambda n, f, timeout_sec: spins.append(timeout_sec) or time.sleep(timeout_sec), ok=lambda: "그대로"), 0.05, 0.01)
    never = N(done=lambda: False)
    with pytest.raises(RobotError, match="응답하지 않습니다"):
        r.spin_until_future_complete(None, never)
    r.spin_until_future_complete(None, never, timeout_sec=0.02)            # 부른 쪽이 시간을 정했으면 원래처럼 조용히 끝난다
    assert set(spins) == {0.01} and r.ok() == "그대로"


def test_looking_at_a_gazed_point_uses_the_aim_checks():
    from types import SimpleNamespace as N

    from bedside_robot.aim import CannotAim

    def none(p):
        raise CannotAim("닿지 않음")
    dr = Dr()
    dr.get_current_posj = lambda: dr.moves[-1][0] if dr.moves else [0.0] * 6
    real, goal = arm(dr), [0.1] * 6
    assert not real.can_look_at((0.5, 0, 0))                                # 시선으로 보기가 준비되지 않음
    real.aim = N(joints=none, refuse=lambda now, q: "")
    assert not real.can_look_at((0.5, 0, 0))
    real.aim = N(joints=lambda p: goal, refuse=lambda now, q: "배운 범위 밖")
    assert real.can_look_at((0.5, 0, 0))
    with pytest.raises(RobotError, match="배운 범위"):
        real.look_at((0.5, 0, 0), threading.Event())
    assert not dr.moves
    real.aim = N(joints=lambda p: goal, refuse=lambda now, q: "")
    assert real.look_at((0.5, 0, 0), threading.Event()) and dr.moves[0][0] == pytest.approx([math.degrees(0.1)] * 6)


def test_stop_without_the_service_is_a_fault_and_a_set_stop_never_starts():
    real = arm(Dr(), ready=False)
    real.stop()
    assert "정지 서비스" in real.fault
    dr, halt = Dr(), threading.Event()
    halt.set()
    assert not arm(dr).look("table", halt) and not dr.moves


class SlowReply(Client):
    """정지 명령의 답이 늦거나 오지 않는다."""

    def __init__(self, dr, after):
        super().__init__(dr)
        self.after = after

    def call_async(self, req):
        self.at = time.monotonic()
        super().call_async(req)
        return type("R", (), {"done": lambda s: self.after is not None and time.monotonic() - self.at > self.after})()


def test_a_stop_counts_only_after_the_driver_answered():
    """서 있는 것처럼 읽혀도, 드라이버가 정지를 받았다고 답하기 전에는 멈춘 것으로 치지 않는다."""
    dr = Dr(ticks=0)
    real = arm(dr)
    real.stop_client, t = SlowReply(dr, 0.03), time.monotonic()
    real._halt_and_confirm(t)
    assert time.monotonic() - t >= 0.03
    real.stop_client = SlowReply(dr, None)
    with pytest.raises(RobotError, match="비상정지"):
        real._halt_and_confirm(time.monotonic())
    real.stop_client = Client(dr, ready=False)                               # 답을 받을 길이 아예 없다
    real._stop_reply = None
    with pytest.raises(RobotError, match="비상정지"):
        real._halt_and_confirm(time.monotonic())


def test_places_need_six_measured_joints():
    real = arm(Dr())
    real.a["look_joints"] = {"table": [0.0] * 6, "half": [0.0] * 3, "none": None}
    assert [real.can_look(p) for p in ("table", "half", "none", "nowhere")] == [True, False, False, False]


class SlowGrip(Modbus):
    """busy_s 동안 닫히다가 '잡음'(상태 2)으로 끝나는 그리퍼."""
    def __init__(self, busy_s):
        super().__init__()
        self.end = time.monotonic() + busy_s

    def read_holding_registers(self, reg, count=1, slave=0):
        return Reply(value=1 if time.monotonic() < self.end else 2) if reg == 268 else Reply(value=588)


def test_closing_waits_longer_than_opening():
    """컵(10N)은 3초를 조금 넘겨 잡혔는데 3초에 포기해 세 번 모두 멈췄다 (실물 2026-12-26)."""
    assert CFG["gripper"]["close_timeout_s"] > CFG["gripper"]["cmd_timeout_s"]
    g = dict(CFG["gripper"], settle_s=0, poll_s=0.01, cmd_timeout_s=0.1, close_timeout_s=1.0)
    assert Rg2(g, SlowGrip(0.3)).close()
    with pytest.raises(RobotError, match="시간 초과"):
        Rg2(g, SlowGrip(0.3)).open()


def test_closing_does_not_wait_forever_and_says_the_width():
    g = dict(CFG["gripper"], settle_s=0, poll_s=0.01, close_timeout_s=0.1)
    with pytest.raises(RobotError, match="시간 초과.*58.8mm"):
        Rg2(g, SlowGrip(9)).close()
