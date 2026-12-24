"""이 스크립트는 로봇을 움직이지 않는다. (H4: RG2 Modbus 레지스터 '읽기'만, 쓰기 함수는 부르지 않는다)
  python3 tools/probe/gripper_read.py              # 한 번 읽기
  python3 tools/probe/gripper_read.py --watch 20   # 20초 동안 폭이 바뀔 때마다 출력
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pymodbus  # noqa: E402
from pymodbus.client import ModbusTcpClient  # noqa: E402

from leash_arm.config import load_config  # noqa: E402
from leash_arm.robot import OnRobotRG2 as RG2, _modbus_kw  # noqa: E402

FIRST, COUNT = 258, 18                   # 기존 OnRobot 드라이버와 같은 범위: 258 손끝 오프셋, 267 폭, 268 상태, 275 오프셋 뺀 폭
BITS = ["동작 중", "물체 감지", "S1 눌림", "S1 작동", "S2 눌림", "S2 작동", "안전 오류"]
DT_S, STEP_MM = 0.1, 0.5


def read(cli, unit) -> dict:
    r = _modbus_kw(unit, cli.read_holding_registers, FIRST, count=COUNT)
    if r.isError():
        raise RuntimeError(f"읽기 실패 (장치 번호 {unit}): {r}")
    v = [x - 65536 if x > 32767 else x for x in r.registers]
    st = v[RG2.REG_STATUS - FIRST]
    return {"offset": v[0] / RG2.SCALE, "width": v[267 - FIRST] / RG2.SCALE, "status": st,
            "bits": [b for i, b in enumerate(BITS) if st >> i & 1], "width_tip": v[RG2.REG_ACTUAL_WIDTH - FIRST] / RG2.SCALE, "raw": v}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch", type=float, default=0.0)
    a = ap.parse_args()
    g = load_config()["gripper"]
    print(f"pymodbus {pymodbus.__version__}, {g['onrobot_ip']}:{g['onrobot_port']}, 장치 번호 {g['onrobot_unit']}")
    cli = ModbusTcpClient(g["onrobot_ip"], port=g["onrobot_port"], timeout=2)
    if not cli.connect():
        print("❌ 연결 실패")
        return 1
    try:
        s = read(cli, g["onrobot_unit"])
        print(f"폭(267) {s['width']}mm / 손끝 오프셋(258) {s['offset']}mm / 오프셋 뺀 폭(275) {s['width_tip']}mm")
        print(f"상태(268) {s['status']} {s['bits'] or '대기'}\n원본 {FIRST}~{FIRST + COUNT - 1}: {s['raw']}")
        last, t_end = s["width"], time.monotonic() + a.watch
        while time.monotonic() < t_end:
            s = read(cli, g["onrobot_unit"])
            if abs(s["width"] - last) >= STEP_MM:
                print(f"  폭 {last} → {s['width']}mm  상태 {s['status']} {s['bits']}", flush=True)
                last = s["width"]
            time.sleep(DT_S)
        return 0
    except RuntimeError as e:
        print(f"❌ {e}")
        return 1
    finally:
        cli.close()


if __name__ == "__main__":
    sys.exit(main())
