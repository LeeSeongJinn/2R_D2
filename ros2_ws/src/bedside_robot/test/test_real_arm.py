"""가짜 DSR·Modbus로만 시험한다. 드라이버와 장비를 쓰지 않는다."""
import math
import threading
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
