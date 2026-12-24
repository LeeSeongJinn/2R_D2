"""로봇·그리퍼 인터페이스.

- DsrRobot: 두산 doosan-robot2 (ROS 2, 장비에서는 Jazzy로 확인) Python API(DSR_ROBOT2)
- MockRobot: 하드웨어 없이 동작 확인용. 이동을 step_mm 단위 틱으로 쪼개 MockWorld와 연동한다.

이동 방식
- movel(): 도착할 때까지 기다린다 (단순 이동용)
- movel_async() + is_moving() + spin_once(): 출발만 하고, 움직이는 동안 호출자가 감시한다.
  실행기(S4)는 이 방식으로 10Hz 감시를 하다가 위험하면 stop()을 부른다.

하드웨어 안전 바닥(충돌 감지 민감도, 협동 속도 제한, 안전 구역)은 티치펜던트에서 설정한다.
이 코드는 그것을 끄거나 완화하는 함수를 부르지 않는다.
※ '★확인' 표시는 실제 장비에서 처음 연결할 때 반드시 확인할 부분이다.
"""
from __future__ import annotations

import inspect
import time
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from .geom import abc_to_yaw
from .signals import hold_signals, install
from .world import MockWorld


class RobotError(RuntimeError):
    pass


class RobotIF(ABC):
    stop_timeout_s = 1.0                # 실제 값은 config robot.stop_timeout_s, robot.poll_s (각 로봇이 덮어쓴다)
    poll_s = 0.02

    @abstractmethod
    def move_home(self, vel: Optional[float] = None, joints=None) -> None:
        """홈 자세로. joints를 주면 그 관절 자세로 (vel: 관절 속도 deg/s, 없으면 robot.home_vel)."""

    @abstractmethod
    def movel(self, xyz, abc, vel: float, acc: float) -> None:
        """직선 이동, 도착까지 대기."""

    @abstractmethod
    def movel_async(self, xyz, abc, vel: float, acc: float) -> None:
        """직선 이동 시작만 하고 바로 반환."""

    @abstractmethod
    def is_moving(self) -> bool: ...

    @abstractmethod
    def spin_once(self, dt: float) -> None:
        """감시 루프 한 번. 실제: dt초 대기 / 모의: 1틱 이동."""

    @abstractmethod
    def stop(self) -> None:
        """즉시 감속 정지 (명령만). 멈춘 것까지 확인하려면 stop_and_wait()."""

    def wait_stopped(self, timeout: Optional[float] = None) -> None:
        """is_moving()이 거짓이 될 때까지 기다린다. 시간을 넘기면 예외 (멈췄다고 가정하지 않는다)."""
        limit = self.stop_timeout_s if timeout is None else timeout
        t0 = self.now()
        while self.is_moving():
            if self.now() - t0 > limit:
                raise RobotError(f"정지 명령 뒤 {limit}초가 지나도 멈춤이 확인되지 않습니다 — 비상정지 버튼을 누르세요")
            self.spin_once(self.poll_s)

    def stop_and_wait(self) -> None:
        """정지 명령 → 멈춤 확인. 이 동안 들어온 Ctrl+C는 끝난 뒤에 처리한다."""
        with hold_signals():
            try:
                self.stop()
                self.wait_stopped()
            except Exception as e:
                raise RobotError(f"정지를 확인하지 못했습니다. 비상정지 버튼을 누르세요! ({type(e).__name__}: {e})") from e

    @abstractmethod
    def current_xyz(self) -> np.ndarray: ...

    @abstractmethod
    def current_abc(self) -> list:
        """현재 TCP 자세 (두산 posx A, B, C)."""

    @abstractmethod
    def now(self) -> float:
        """현재 시각 (초). 실제: 단조 시계 / 모의: 모의 시간."""

    @abstractmethod
    def tool_force(self) -> np.ndarray:
        """[fx, fy, fz, mx, my, mz]"""

    def tool_force_z(self) -> float:
        """툴 z축 힘 (부호 그대로). 판단은 항상 '기준값 대비 변화량의 크기'로 한다 —
        절댓값을 쓰면 기준값이 음수일 때 접촉으로 0 쪽으로 가는 변화를 놓친다."""
        return float(self.tool_force()[2])

    def set_software_limits(self) -> None:  # noqa: B027 — 모의 로봇은 할 일 없음
        """소프트웨어 속도 상한 (하드웨어 안전 바닥과 별개, 추가로 거는 것)."""


class GripperIF(ABC):
    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> bool:
        """닫고 '물체를 잡았는지' 반환."""

    @abstractmethod
    def width(self) -> float:
        """현재 폭 (mm). 잴 수 없으면 -1."""


# ───────────────────────── 실제 두산 로봇 ─────────────────────────
def tool_problems(r: dict, tool, tcp, tcp_xyz, flange_xyz) -> list:
    """펜던트의 툴 무게·TCP가 설정(config robot)과 같은지. 문제 설명 목록 (없으면 빈 목록).
    드라이버를 다시 켜면 둘 다 풀릴 수 있다 (2026-12-15 실측: 이름이 빈칸, 홈 손끝 z가 214.7 → 423.0mm, fz -12N)."""
    out = []
    if tool != r["tool_name"]:
        out.append(f"툴 무게가 '{tool or '없음'}'입니다 ('{r['tool_name']}'이어야 함) — 힘 판정이 틀립니다")
    if tcp != r["tcp_name"]:
        out.append(f"TCP가 '{tcp or '없음'}'입니다 ('{r['tcp_name']}'이어야 함) — 손끝이 테이블에 부딪힐 수 있습니다")
    d = float(np.linalg.norm(np.asarray(tcp_xyz, float)[:3] - np.asarray(flange_xyz, float)[:3]))
    if abs(d - r["tcp_length_mm"]) > r["tcp_length_tol_mm"]:
        out.append(f"플랜지에서 손끝까지 {d:.1f}mm로 읽힙니다 ({r['tcp_length_mm']}mm여야 함)")
    return out


class _TimedRclpy:
    """DSR_ROBOT2가 쓰는 rclpy 대신 넣는다. DSR_ROBOT2는 서비스 응답을 제한 시간 없이 기다려서,
    그대로 두면 드라이버가 멎었을 때 Ctrl+C도 안 먹고 영원히 멈춘다. 짧게 나눠 기다리고 시간을 넘기면 예외."""

    def __init__(self, rclpy, timeout: float, poll: float):
        self._rclpy, self._timeout, self._poll = rclpy, timeout, poll

    def __getattr__(self, name):
        return getattr(self._rclpy, name)

    def spin_until_future_complete(self, node, future, timeout_sec=None):
        t_end = time.monotonic() + (self._timeout if timeout_sec is None else timeout_sec)
        while not future.done():
            if time.monotonic() > t_end:
                if timeout_sec is None:
                    raise RobotError(f"로봇 드라이버가 {self._timeout}초 동안 응답하지 않습니다 (드라이버 터미널 확인)")
                return
            self._rclpy.spin_until_future_complete(node, future, timeout_sec=self._poll)


def init_dsr(cfg: dict, node_name: str = "leash_arm"):
    """두산 API 연결 준비 → (rclpy, node, DSR_ROBOT2). 움직이지 않는다. (tools/probe/도 이 함수를 쓴다)

    클래스 안에 두지 말 것: 클래스 안에서 DR_init.__dsr__id라고 쓰면 파이썬이 이름을
    _클래스__dsr__id로 바꿔서 DSR_ROBOT2에 노드가 전달되지 않는다."""
    try:
        import rclpy
        import DR_init
    except ImportError as e:
        raise RobotError("ROS 2와 doosan-robot2가 필요합니다 (source install/setup.bash 확인)") from e
    r = cfg["robot"]
    if not rclpy.ok():
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)     # 이유: leash_arm/signals.py
    install()
    node = rclpy.create_node(node_name, namespace=r["id"])
    DR_init.__dsr__id = r["id"]
    DR_init.__dsr__model = r["model"]
    DR_init.__dsr__node = node
    try:
        import DSR_ROBOT2 as dr          # DR_init 설정 뒤에 import (doosan-robot2 규칙)
    except ImportError as e:
        raise RobotError(f"ROS 2 작업 공간이 source되지 않았습니다 (source install/setup.bash 확인): {e}") from e
    timed = _TimedRclpy(rclpy, r["service_timeout_s"], r["poll_s"])
    dr.rclpy = timed                     # DSR_ROBOT2 안의 모든 서비스 대기에 시간 제한
    return timed, node, dr


class DsrRobot(RobotIF):
    def __init__(self, cfg: dict):
        self.r = cfg["robot"]
        self.stop_timeout_s, self.poll_s = self.r["stop_timeout_s"], self.r["poll_s"]
        self.rclpy, self.node, self.dr = init_dsr(cfg)
        from dsr_msgs2.srv import MoveStop
        self._MoveStop = MoveStop
        name = self.dr._srv_name_prefix + "motion/move_stop"
        self._stop_cli = self.node.create_client(MoveStop, name)
        if not self._stop_cli.wait_for_service(timeout_sec=self.r["connect_timeout_s"]):
            raise RobotError("정지 서비스(motion/move_stop)가 없습니다. 멈출 수 없는 로봇은 움직이지 않습니다 (드라이버 확인)")
        time.sleep(self.r["discovery_settle_s"])           # 두 번째 드라이버가 늦게 보일 수 있어 조금 더 기다린다
        n = self.node.count_services(f"/{self.r['id']}/{name}")
        if n != 1:
            raise RobotError(f"같은 이름({self.r['id']})의 로봇 드라이버가 {n}개 켜져 있습니다. 이동·정지 명령이 엉뚱한 쪽으로 "
                             "갈 수 있어 시작하지 않습니다 (virtual 브링업을 끄세요)")
        self.is_moving()                                   # 서비스가 보여도 응답은 안 할 수 있다 (2026-12-15 실측) → 응답까지 확인
        bad = tool_problems(self.r, self.dr.get_tool(), self.dr.get_tcp(), self.current_xyz(),
                            self.dr.get_current_tool_flange_posx())
        if bad:
            raise RobotError("펜던트의 툴·TCP 설정이 달라서 시작하지 않습니다:\n  - " + "\n  - ".join(bad))

    def _posx(self, xyz, abc):
        return self.dr.posx(*[float(v) for v in xyz], *[float(v) for v in abc])

    def set_software_limits(self):
        self.dr.set_velx(self.r["vel_default"], self.r["rot_vel"])
        self.dr.set_accx(self.r["acc_default"], self.r["rot_acc"])

    def move_home(self, vel=None, joints=None):
        v = vel or self.r["home_vel"]
        self._blocking(lambda: self._send(self.dr.amovej, self.dr.posj(*(joints or self.r["home_j"])), v, min(v, self.r["home_acc"])))

    def movel(self, xyz, abc, vel, acc):
        self._blocking(lambda: self.movel_async(xyz, abc, vel, acc))

    def movel_async(self, xyz, abc, vel, acc):
        self._send(self.dr.amovel, self._posx(xyz, abc), [vel, self.r["rot_vel"]], [acc, self.r["rot_acc"]])

    def _send(self, fn, target, vel, acc):
        """이동 명령 전송. 보내는 도중에는 Ctrl+C를 미룬다 (정지가 출발보다 먼저 도착하면 안 멈춘다)."""
        if not self._stop_cli.service_is_ready():          # 드라이버가 꺼지면 두산 이동 함수는 끝없이 기다린다
            raise RobotError("로봇 드라이버가 꺼졌습니다 — 정지할 수 없어서 출발하지 않습니다 (드라이버 터미널 확인)")
        with hold_signals():
            if fn(target, vel=vel, acc=acc) != 0:          # 0 = 드라이버가 받음 (DSR_ROBOT2 소스). 무시하면 '도착'으로 착각한다
                raise RobotError("로봇이 이동 명령을 받지 않았습니다 (펜던트 오류, 자동 모드 확인)")

    def _blocking(self, start):
        """출발 → 도착까지 대기. 두산 movej/movel(동기)은 도착할 때까지 Ctrl+C가 안 먹혀서 쓰지 않는다."""
        try:
            start()
            t0 = self.now()
            while not self.is_moving() and self.now() - t0 < self.r["start_wait_s"]:
                self.spin_once(self.poll_s)                # 출발 전을 '도착'으로 읽지 않게. 이미 그 자리면 이 시간 뒤에 끝난다
            while self.is_moving():
                self.spin_once(self.poll_s)
        except BaseException:
            self.stop_and_wait()
            raise

    def is_moving(self):
        return self.dr.check_motion() != 0          # 0 = 정지(DR_STATE_IDLE). 확인함: 2026-12-15, 정지 중 10회 모두 0. 이동 중에는 0이 아님 (정지 시험 5회)

    def spin_once(self, dt):
        time.sleep(dt)

    def stop(self):
        """DSR_ROBOT2(ROS 2판)에는 stop()이 없어서 드라이버의 정지 서비스를 직접 부른다.
        확인함: 2026-12-15, DR_QSTOP = 1, 200mm/s에서 5회 모두 정지 (거리 최대 6.7mm)"""
        req = self._MoveStop.Request()
        req.stop_mode = int(self.dr.DR_QSTOP)
        fut = self._stop_cli.call_async(req)
        self.rclpy.spin_until_future_complete(self.node, fut, timeout_sec=self.r["stop_timeout_s"])
        res = fut.result() if fut.done() else None
        if (res is None or not res.success) and self.is_moving():     # 이미 서 있으면 실패 응답이어도 안전
            raise RobotError("정지 명령이 실패했습니다 — 비상정지 버튼을 누르세요")

    def current_xyz(self):
        pos, _ = self.dr.get_current_posx()
        return np.asarray(pos[:3], dtype=float)

    def current_abc(self):
        pos, _ = self.dr.get_current_posx()
        return [float(v) for v in pos[3:6]]

    def now(self):
        return time.monotonic()

    def tool_force(self):
        return np.asarray(self.dr.get_tool_force(), dtype=float)   # 베이스 좌표계(API 기본값), 확인함: 2026-12-15. ★확인: 눌렀을 때 부호는 H5


def _modbus_kw(unit: int, fn, *args, **kw):
    """pymodbus 버전마다 장치 번호 인자 이름이 다르다 (slave → device_id). 함수 정의를 보고 고른다.
    확인함: 2026-12-15, 3.6.9는 slave. 이 버전은 모르는 인자(device_id)를 오류 없이 버려서 '해 보고 안 되면' 방식은 못 쓴다."""
    names = inspect.signature(fn).parameters
    key = next((k for k in ("device_id", "slave") if k in names), None)
    if key is None:
        raise RobotError("이 pymodbus 버전의 장치 번호 인자를 모릅니다 (device_id, slave 둘 다 없음)")
    return fn(*args, **{key: unit}, **kw)


class OnRobotRG2(GripperIF):
    """OnRobot Compute Box Modbus TCP. 폭은 모두 '손끝 사이' 기준 (Compute Box의 손끝 오프셋을 뺀 값).
    확인함: 2026-12-15, 267 = 70.5 / 258 = 5.0 / 275 = 60.5mm (275 = 267 − 2 × 258), 기존 OnRobot 드라이버와 번호·단위 일치.
    쓰기(0~2)도 확인함: 2026-12-15, 빈손 5회 열림 100.1~100.2 / 닫힘 0.7~0.9mm. ★확인: 물체를 잡았을 때 폭은 place_test로"""
    REG_FORCE, REG_WIDTH, REG_CTRL = 0, 1, 2       # 목표 힘, 목표 폭, 제어
    CTRL_GRIP_W_OFFSET = 16                        # 손끝 기준 폭으로 움직이기 (1은 알루미늄 손가락 기준이라 쓰지 않는다)
    REG_STATUS, REG_ACTUAL_WIDTH = 268, 275        # 상태(bit0 = busy), 손끝 사이 실제 폭 (부호 있음)
    SCALE = 10                                     # 레지스터 값 = 실제값 × 10

    def __init__(self, cfg: dict):
        try:
            from pymodbus.client import ModbusTcpClient
        except ImportError as e:
            raise RobotError("pymodbus가 필요합니다: pip install pymodbus") from e
        self.on_width = None                              # 녹화할 때만: 여닫는 동안 잰 폭을 넘긴다
        self.g = cfg["gripper"]
        self.unit = self.g["onrobot_unit"]
        self.cli = ModbusTcpClient(self.g["onrobot_ip"], port=self.g["onrobot_port"])
        if not self.cli.connect():
            raise RobotError(f"그리퍼 연결 실패: {self.g['onrobot_ip']}:{self.g['onrobot_port']}")

    def _write(self, reg, val):
        r = _modbus_kw(self.unit, self.cli.write_register, reg, int(val))
        if r.isError():
            raise RobotError(f"그리퍼 레지스터 {reg} 쓰기 실패: {r}")

    def _read(self, reg) -> int:
        r = _modbus_kw(self.unit, self.cli.read_holding_registers, reg, count=1)
        if r.isError():
            raise RobotError(f"그리퍼 레지스터 {reg} 읽기 실패")
        return int(r.registers[0])

    def _cmd(self, width_mm: float):
        self._write(self.REG_FORCE, self.g["force_n"] * self.SCALE)
        self._write(self.REG_WIDTH, width_mm * self.SCALE)
        self._write(self.REG_CTRL, self.CTRL_GRIP_W_OFFSET)
        time.sleep(self.g["settle_s"])
        t0 = time.time()
        while self._read(self.REG_STATUS) & 0x1:
            if time.time() - t0 > self.g["cmd_timeout_s"]:
                raise RobotError("그리퍼 동작 시간 초과")
            if self.on_width:
                self.on_width(self.width())
            time.sleep(self.g["poll_s"])

    def open(self):
        self._cmd(self.g["width_open_mm"])

    def close(self):
        self._cmd(self.g["width_close_mm"])
        return self.width() > self.g["holding_min_mm"]

    def width(self):
        v = self._read(self.REG_ACTUAL_WIDTH)
        return (v - 65536 if v > 32767 else v) / self.SCALE


class DsrDoGripper(GripperIF):
    """툴 디지털 출력으로 여닫는 단순 그리퍼. 폭을 잴 수 없어서 close()는 항상 True.
    잡았는지는 실행기가 들어 올린 뒤 카메라로 확인해야 한다."""

    def __init__(self, robot: DsrRobot, cfg: dict):
        self.dr = robot.dr
        self.g = cfg["gripper"]

    def _set(self, a: int, b: int, wait: float):
        self.dr.set_tool_digital_output(self.g["do_pin_a"], a)    # ★확인: 배선
        self.dr.set_tool_digital_output(self.g["do_pin_b"], b)
        time.sleep(wait)

    def open(self):
        self._set(0, 1, self.g["do_open_wait_s"])

    def close(self):
        self._set(1, 0, self.g["do_close_wait_s"])
        return True

    def width(self):
        return -1.0


# ───────────────────────── 모의 로봇 ─────────────────────────
class MockRobot(RobotIF):
    def __init__(self, cfg: dict, world: MockWorld, verbose: bool = False):
        self.cfg = cfg
        self.world = world
        self.step = float(cfg["mock"]["step_mm"])
        self.xyz = np.asarray(cfg["mock"]["start_xyz"], dtype=float)
        self.abc = list(map(float, cfg["robot"]["tool_down_abc"]))
        self.target: Optional[np.ndarray] = None
        self.vel = 0.0
        self.trace: list[tuple] = []     # 틱마다 (xyz, vel, abc) — 테스트·로그용
        self.n_stops = 0
        self.stop_timeout_s, self.poll_s = cfg["robot"]["stop_timeout_s"], cfg["robot"]["poll_s"]
        self._report_until = -1.0        # 정지한 뒤 이 시각까지는 is_moving()이 참 (실제 로봇의 보고 지연 흉내)
        self.verbose = verbose
        self.world.tcp = self.xyz.copy()

    def yaw(self) -> float:
        """손목 방향. 먼 티슈를 잡을 때처럼 조금 기울어도(눕혀 잡을 때는 수평까지) 수직일 때의 방향으로 본다."""
        a, b, c = self.abc
        return abc_to_yaw([a, 180.0, c] if abs(b) >= 80.0 else self.abc)

    def move_home(self, vel=None, joints=None):
        self.movel(self.cfg["mock"]["start_xyz"], self.cfg["robot"]["tool_down_abc"],
                   self.cfg["robot"]["vel_default"], self.cfg["robot"]["acc_default"])

    def movel_async(self, xyz, abc, vel, acc):
        self.target = np.asarray(xyz, dtype=float)
        self._report_until = -1.0
        self.abc = list(map(float, abc))     # 모의: 손목 회전은 출발 시 즉시 반영
        self.vel = float(vel)
        if self.verbose:
            print(f"    [robot] → {np.round(self.target).tolist()} abc={self.abc} v={vel:.0f}")

    def is_moving(self):
        return self.target is not None or self.world.time < self._report_until - 1e-9

    def spin_once(self, dt=0.0):
        """dt > 0: 모의 시간이 dt 흐르고 속도×dt만큼 움직인다 (실행기 감시 루프).
        dt = 0: 시간 없이 step_mm만큼 움직인다 (단순 movel)."""
        if self.target is not None:
            step = self.vel * dt if dt > 0 else self.step
            d = self.target - self.xyz
            n = float(np.linalg.norm(d))
            if n <= step:
                self.xyz = self.target.copy()
                self.target = None
            else:
                self.xyz = self.xyz + d / n * step
            self.trace.append((self.xyz.copy(), self.vel, list(self.abc)))
            self.world.on_tick(self.xyz, self.yaw())
        if dt > 0:
            self.world.advance(dt)

    def movel(self, xyz, abc, vel, acc):
        self.movel_async(xyz, abc, vel, acc)
        limit = int(np.linalg.norm(self.target - self.xyz) / self.step) + 2
        for _ in range(limit):
            if not self.is_moving():
                break
            self.spin_once()
        if self.is_moving():
            raise RobotError("모의 이동이 끝나지 않음")

    def stop(self):
        if self.target is not None:
            self._report_until = self.world.time + self.cfg["mock"]["stop_report_delay_s"]
        self.target = None
        self.n_stops += 1

    def current_xyz(self):
        return self.xyz.copy()

    def current_abc(self):
        return list(self.abc)

    def now(self):
        return self.world.time

    def tool_force(self):
        return np.array([0.0, 0.0, self.world.tool_force_z(), 0.0, 0.0, 0.0])


class MockGripper(GripperIF):
    def __init__(self, cfg: dict, world: MockWorld, robot: MockRobot):
        self.g = cfg["gripper"]
        self.m = cfg["mock"]
        self.world = world
        self.robot = robot
        self._w = float(self.g["width_open_mm"])
        self.last_release: Optional[str] = None

    def open(self):
        self._w = float(self.g["width_open_mm"])
        self.last_release = self.world.release()

    def close(self):
        held = self.world.try_grasp(self.robot.xyz, self.robot.yaw())
        self._w = float(self.m["held_width_mm"]) if held else float(self.g["width_close_mm"])
        if self.m["gripper_blind"]:
            return True                              # 폭을 못 재는 그리퍼는 항상 '잡았다'고 한다
        return self._w > self.g["holding_min_mm"]

    def width(self):
        return -1.0 if self.m["gripper_blind"] else self._w


def make_robot(cfg: dict, world: Optional[MockWorld] = None) -> tuple[RobotIF, GripperIF]:
    """mode=mock이면 world가 필요하다. mode=real이면 실제 로봇과 설정된 그리퍼."""
    if cfg["mode"] == "mock":
        if world is None:
            raise RobotError("mock 모드에는 MockWorld가 필요합니다")
        r = MockRobot(cfg, world)
        return r, MockGripper(cfg, world, r)
    if world is not None:
        raise RobotError("real 모드에 MockWorld를 넘겼습니다 (설정 확인)")
    r = DsrRobot(cfg)
    gt = cfg["gripper"]["type"]
    if gt == "onrobot_rg2":
        return r, OnRobotRG2(cfg)
    if gt == "dsr_do":
        return r, DsrDoGripper(r, cfg)
    raise RobotError("real 모드에서는 gripper.type을 onrobot_rg2 또는 dsr_do로 설정하세요")
