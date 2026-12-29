"""이 스크립트는 로봇을 움직이지 않는다. 두산이 주는 힘과 토크의 부호, 토크의 기준점이 손끝인지 본다 (강화학습 꽂기 모델에 넣기 전에).

팔은 그리퍼를 아래로 세우고 서 있다 (홈). 아무 프로그램도 팔을 움직이지 않을 때만 쓴다. 사람이 손가락으로 두 번 가볍게 민다 (약 5N, 로봇에서 멀어지는 앞쪽으로).
  tools/robot/arm_run.sh tools/probe/wrench_sign.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("tools/act", "ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot", "ros2_ws/src/bedside_perception", "ros2_ws/src/bedside_vla"):
    sys.path.insert(0, str(ROOT / p))
HIGH, LEAST = 0.10, 2.0                                        # 두 번째로 미는 높이 (손끝에서 위로 m), 이보다 약하면 다시


def judge(tip, high) -> tuple:
    """(모델에 그대로 넣어도 되는지, 글). tip, high: 손끝을 밀 때와 HIGH만큼 위를 밀 때 달라진 힘 3개와 토크 3개 (베이스 방향, 앞이 +x)."""
    tip, high = np.asarray(tip, float), np.asarray(high, float)
    if min(abs(tip[0]), abs(high[0])) < LEAST:
        return False, "너무 약하게 밀었어요. 앞쪽으로 조금 더 세게 밀어 주세요"
    if tip[0] < 0 or high[0] < 0:
        return False, "앞으로 밀었는데 힘이 뒤쪽으로 나와요: 힘의 부호가 반대거나 미는 방향이 달랐어요"
    a, b = tip[4] / tip[0], high[4] / high[0]                  # 기준점에서 민 곳까지의 높이. 부호가 맞으면 b가 a보다 HIGH만큼 크다
    if abs(abs(b - a) - HIGH) > HIGH / 2:
        return False, f"두 번의 차이가 {abs(b - a) * 100:.0f}cm로 나와요 ({HIGH * 100:.0f}cm여야 함). 다시 밀어 주세요"
    if b < a:
        return False, "토크의 부호가 반대예요. 이대로 --rl을 쓰면 안 됩니다"
    if abs(a) > 0.03:
        return False, f"토크의 기준점이 손끝에서 {abs(a) * 100:.0f}cm {'위' if a < 0 else '아래'}예요. 손끝 기준으로 옮기는 계산을 넣기 전에는 --rl을 쓰면 안 됩니다"
    return True, f"힘과 토크의 부호가 맞고 기준점이 손끝이에요 (차이 {a * 100:.1f}cm)"


def feel(arm, text: str, seconds: float = 4.0) -> np.ndarray:
    base = np.mean([arm.wrench() for _ in range(20) if not time.sleep(0.05)], 0)
    print(text + f" ({seconds:.0f}초)", flush=True)
    end, got = time.monotonic() + seconds, []
    while time.monotonic() < end:
        got.append(np.asarray(arm.wrench(), float) - base)
        time.sleep(0.05)
    got = np.array(got)
    return got[np.argsort(np.abs(got[:, 0]))[-20:]].mean(0)    # 가장 세게 민 1초


def main() -> int:
    import real_trial as rt
    from bedside_core.config import config_path, load_config
    arm = rt.connect(load_config(config_path(ROOT, "act.yaml")), load_config(config_path(ROOT, "real.yaml")))
    input("팔에서 손을 떼고 Enter")
    tip = feel(arm, "지금 손끝(손가락 맨 아래)을 앞쪽으로 미세요")
    input("손을 떼고 Enter")
    high = feel(arm, f"지금 손끝에서 {HIGH * 100:.0f}cm 위를 앞쪽으로 미세요")
    print("손끝", np.round(tip, 2).tolist(), "\n위", np.round(high, 2).tolist())
    ok, text = judge(tip, high)
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
