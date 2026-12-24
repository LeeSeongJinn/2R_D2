"""이 스크립트는 로봇을 움직이지 않는다. (건네주기 전에 한 번: 위로 들어 올릴 때 fz 부호 확인)
  source ~/ws_cobot_pjt/ws_dsr/install/setup.bash
  python3 tools/probe/lift_sign.py

힘 센서만 읽는다(get_tool_force). 로봇이 멈춘 채로 3초 기준값을 재고, 사람이 그리퍼(또는 잡은 물체)를
손으로 위로 살짝 3초 들어 올리면 fz가 커지는지 작아지는지 알려 준다 → config wrist.handover_up_sign.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from leash_arm.config import load_config  # noqa: E402
from leash_arm.robot import RobotError, init_dsr  # noqa: E402

SAMPLE_S, HZ = 3.0, 50


def read_fz(dr, seconds: float) -> np.ndarray:
    out = []
    for _ in range(int(seconds * HZ)):
        out.append(float(dr.get_tool_force()[2]))
        time.sleep(1.0 / HZ)
    return np.asarray(out)


def sign_of(base: np.ndarray, lifted: np.ndarray, lift_n: float) -> tuple:
    """(부호 1/-1/0, 변화량 중앙값). 변화가 lift_n의 절반보다 작으면 0 (판단 못 함)."""
    d = float(np.median(lifted) - np.median(base))
    return (0 if abs(d) < lift_n / 2 else int(np.sign(d))), d


def main() -> int:
    cfg = load_config()
    w = cfg["wrist"]
    try:
        _, _, dr = init_dsr(cfg, "leash_probe_lift")
    except RobotError as e:
        print(f"❌ {e}")
        return 1
    input(f"로봇이 멈춰 있고 아무것도 닿지 않았나요? Enter를 누르면 {SAMPLE_S:.0f}초 잽니다")
    base = read_fz(dr, SAMPLE_S)
    print(f"  기준 fz {np.median(base):.2f}N (표준편차 {base.std():.3f}N)")
    input(f"그리퍼(또는 잡은 물체)를 손으로 위로 살짝 들어 올린 채로 Enter → {SAMPLE_S:.0f}초 잽니다")
    lifted = read_fz(dr, SAMPLE_S)
    s, d = sign_of(base, lifted, w["handover_lift_n"])
    print(f"  들었을 때 fz {np.median(lifted):.2f}N → 변화 {d:+.2f}N")
    if s == 0:
        print(f"  ⚠ 변화가 작아요 ({w['handover_lift_n']}N의 절반 미만). 조금 더 세게 들어서 다시 해 보세요")
        return 1
    now = w["handover_up_sign"]
    print(f"  위로 들면 fz가 {'커져요' if s > 0 else '작아져요'} → wrist.handover_up_sign: {s}"
          + (" (지금 설정과 같음 ✅)" if s == now else f" (지금 설정 {now}과 달라요 ❌ config를 고치세요)"))
    print(f"  참고: 노이즈 표준편차 {base.std():.3f}N 대비 기준 {w['handover_lift_n']}N")
    return 0


if __name__ == "__main__":
    sys.exit(main())
