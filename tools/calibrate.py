"""카메라 → 로봇 좌표 캘리브레이션.
  python tools/calibrate.py               # 마커마다: 카메라로 재고 → 포인터를 마커에 대고 Enter
  python tools/calibrate.py --verify      # 저장된 결과로 마커 위 50mm에 가서 눈으로 확인
  python tools/calibrate.py --dry-run     # 장비 없이 (가짜 카메라 + 모의 로봇)
"""
import os
import sys

import numpy as np
from _common import guarded, load, parser, robot_and_gripper
from _common import out_path as save_path

from leash_arm.hw.calib import RealMarkerSource, default_synthetic, run_calibration, verify
from leash_arm.hw.checks import confirm_estop
from leash_arm.hw.io import ConsoleIO, ScriptIO


def main(argv=None, io=None, out_path=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", help="저장 경로 (기본: camera.extrinsics_file)")
    a = ap.parse_args(argv)
    cfg = load(a)
    out = out_path or save_path(a, cfg, cfg["camera"]["extrinsics_file"])
    if a.verify and not os.path.exists(out):
        print(f"보정 파일이 없습니다: {out} — 먼저 --verify 없이 보정하세요")
        return 1
    robot, _, _ = robot_and_gripper(cfg)
    teach = None
    if a.dry_run:
        src = default_synthetic(cfg)
        rng = np.random.default_rng(1)

        def teach(mid):                    # 사람이 직접교시로 마커에 포인터를 대는 것을 흉내 (±0.5mm)
            robot.movel(src.markers[mid] + rng.normal(0, 0.5, 3), cfg["robot"]["tool_down_abc"], 100, 200)
        io = io or ScriptIO(["y"] * 40)
    else:
        src = RealMarkerSource(cfg)
        io = io or ConsoleIO()
    if a.verify:
        if not confirm_estop(io):
            return 1
        rep = verify(cfg, robot, src, np.load(out), io)
    else:
        rep = run_calibration(cfg, robot, src, io, out, teach=teach)
    if isinstance(io, ScriptIO):
        print(io.text)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(guarded(main))
