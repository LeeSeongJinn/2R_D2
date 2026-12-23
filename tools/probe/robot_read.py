"""이 스크립트는 로봇을 움직이지 않는다. (H2: 두산 API를 읽기로만 확인)
  source ~/ws_cobot_pjt/ws_dsr/install/setup.bash
  python3 tools/probe/robot_read.py

DSR_ROBOT2에서는 아래 READ_ONLY에 적은 읽기 함수만 꺼내 쓴다. 이동·정지·출력 함수는 부르지 않는다.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from leash_arm.config import load_config  # noqa: E402
from leash_arm.robot import RobotError, init_dsr  # noqa: E402

READ_ONLY = {"get_current_posx": "aux_control/get_current_posx", "get_current_posj": "aux_control/get_current_posj",
             "check_motion": "motion/check_motion", "get_tool_force": "aux_control/get_tool_force"}
N_FORCE, DT_S, WAIT_S = 10, 0.1, 5.0


def main() -> int:
    cfg = load_config()
    try:
        rclpy, node, dr = init_dsr(cfg, "leash_probe_read")
    except RobotError as e:
        print(f"❌ {e}")
        return 1
    try:
        have = {n for n, _ in node.get_service_names_and_types()}
        t_end = time.monotonic() + WAIT_S
        want = {f"/{cfg['robot']['id']}/{dr._srv_name_prefix}{s}" for s in [*READ_ONLY.values(), "motion/move_stop"]}
        while not want <= have and time.monotonic() < t_end:      # 두산 함수는 시간 제한이 없어 먼저 확인한다
            rclpy.spin_once(node, timeout_sec=DT_S)
            have = {n for n, _ in node.get_service_names_and_types()}
        if want - have:
            print("❌ 드라이버 서비스가 없습니다:", sorted(want - have))
            return 1
        print("✅ 읽기 서비스와 정지 서비스(motion/move_stop) 있음 — 정지는 부르지 않음")
        fn = {k: getattr(dr, k) for k in READ_ONLY}

        px = fn["get_current_posx"]()
        print(f"\n[posx] 형식 {type(px).__name__}, 길이 {len(px)}, 요소 {[type(v).__name__ for v in px]}\n  {px}")
        pj = fn["get_current_posj"]()
        print(f"[posj] 형식 {type(pj).__name__}\n  {pj}")

        m = [fn["check_motion"]() for _ in range(N_FORCE)]
        print(f"[check_motion] {m}  (DR_STATE_IDLE = {getattr(dr, 'DR_STATE_IDLE', '없음')})")
        names = [n for n in dir(dr) if n.startswith("DR_") and ("STOP" in n or n == "DR_HOLD")]
        print("[정지 상수]", {n: getattr(dr, n) for n in names}, "/ stop 함수:", hasattr(dr, "stop"))

        fs = []
        for _ in range(N_FORCE):
            fs.append(fn["get_tool_force"]())
            time.sleep(DT_S)
        print(f"[tool_force] 형식 {type(fs[0]).__name__} (좌표계 기본값: 베이스, 앞 3개 N / 뒤 3개 Nm)")
        for f in fs:
            print("  ", np.round(f, 3).tolist() if isinstance(f, list) else f"읽기 실패: {f}")
        if all(isinstance(f, list) for f in fs):
            a = np.asarray(fs, float)
            print("  평균", a.mean(0).round(3).tolist(), "\n  표준편차", a.std(0, ddof=1).round(3).tolist())

        if isinstance(pj, list):
            home = np.asarray(cfg["robot"]["home_j"], float)
            d = np.asarray(pj, float) - home
            print(f"[홈 비교] 홈 {home.tolist()}\n  차이 {d.round(2).tolist()}  최대 {np.abs(d).max():.2f}도")
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
