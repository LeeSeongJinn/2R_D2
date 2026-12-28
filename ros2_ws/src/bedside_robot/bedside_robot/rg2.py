"""OnRobot RG2 (Compute Box Modbus TCP). legacy/leash_arm/robot.py의 OnRobotRG2에서 옮김. 폭은 m.

아직 robot 노드는 이 클래스를 쓰지 않는다. 연결(생성)만으로는 그리퍼가 움직이지 않는다.
"""
from __future__ import annotations

import inspect
import time

from .real_arm import RobotError

REG_FORCE, REG_WIDTH, REG_CTRL = 0, 1, 2
CTRL_GRIP_W_OFFSET = 16              # 손끝 기준 폭
REG_STATUS, REG_ACTUAL_WIDTH = 268, 275
STILL_M = 0.0005                      # 폭이 이 안이면 그대로인 것
SAFETY_BITS = 0x7C                   # 상태 bit2~6: 안전 스위치 S1·S2 눌림/작동, 안전 오류. 걸리면 명령이 먹지 않는다


def modbus_kw(unit: int, fn, *args, **kw):
    """pymodbus 버전마다 장치 번호 인자 이름이 다르다. 3.6.9는 모르는 인자를 오류 없이 버려 함수 정의를 보고 고른다."""
    names = inspect.signature(fn).parameters
    key = next((k for k in ("device_id", "slave") if k in names), None)
    if key is None:
        raise RobotError("이 pymodbus 버전의 장치 번호 인자를 모릅니다")
    return fn(*args, **{key: unit}, **kw)


class Rg2:
    def __init__(self, g: dict, client=None):
        self.g, self.on_width = g, None              # on_width(m): 여닫는 동안 잰 폭을 받을 함수 (녹화용)
        if client is None:
            from pymodbus.client import ModbusTcpClient
            client = ModbusTcpClient(g["ip"], port=g["port"])
            if not client.connect():
                raise RobotError(f"그리퍼 연결 실패: {g['ip']}:{g['port']}")
        self.cli = client

    def _write(self, reg: int, val: int) -> None:
        r = modbus_kw(self.g["unit"], self.cli.write_register, reg, val)
        if r.isError():
            raise RobotError(f"그리퍼 레지스터 {reg} 쓰기 실패: {r}")

    def _read(self, reg: int) -> int:
        r = modbus_kw(self.g["unit"], self.cli.read_holding_registers, reg, count=1)
        if r.isError():
            raise RobotError(f"그리퍼 레지스터 {reg} 읽기 실패")
        return int(r.registers[0])

    def _move(self, width_m: float, wait_s: float, still_s: float | None = None) -> None:
        """still_s를 주면 시간 제한 없이, 폭이 still_s 동안 그대로면 끝난 것으로 본다 (살살 쥐면 끝났다는 신호가 늦다)."""
        self._write(REG_FORCE, round(self.g["force_n"] * 10))        # 레지스터 = 0.1N, 0.1mm
        self._write(REG_WIDTH, round(width_m * 10000))
        self._write(REG_CTRL, CTRL_GRIP_W_OFFSET)
        time.sleep(self.g["settle_s"])
        end = time.monotonic() + wait_s
        last, since = None, time.monotonic()
        while self._read(REG_STATUS) & 0x1:
            w = self.width()
            if last is None or abs(w - last) > STILL_M:
                last, since = w, time.monotonic()
            if still_s is not None:
                if time.monotonic() - since >= still_s:
                    break
            elif time.monotonic() > end:
                self._safe()                             # 안전 스위치가 걸린 것이면 시간 초과가 아니라 그 이유를 말한다
                raise RobotError(f"그리퍼 동작 시간 초과 ({wait_s:g}초, 폭 {w * 1000:.1f}mm)")
            if self.on_width:
                self.on_width(w)
            time.sleep(self.g["poll_s"])
        self._safe()

    def _safe(self) -> None:
        status = self._read(REG_STATUS)
        if status & SAFETY_BITS:
            raise RobotError(f"그리퍼 안전 오류(상태 {status}): 눌린 것을 치우고 그리퍼 전원을 다시 넣으세요")

    def open(self) -> None:
        self._move(self.g["width_open"], self.g["cmd_timeout_s"], self.g.get("close_still_s"))      # 살살 쥐는 힘(5N)이면 여는 것도 느려 3초를 넘긴다 (실물 2026-12-28, 폭 67.6mm에서 시간 초과)

    def close(self) -> bool:
        """닫고 '물체를 잡았는지' 반환."""
        self._move(self.g["width_close"], self.g["close_timeout_s"], self.g.get("close_still_s"))
        return self.width() > self.g["holding_min"]

    def width(self) -> float:
        v = self._read(REG_ACTUAL_WIDTH)
        return (v - 65536 if v > 32767 else v) / 10000.0
