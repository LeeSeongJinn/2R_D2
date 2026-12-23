"""로봇 점검: 연결 → 현재 위치 → 홈(느리게) → 축마다 ±30mm 조그 (매번 확인).
  python tools/check_robot.py            # 실제 로봇 (dsr_control2 실행 후)
  python tools/check_robot.py --dry-run  # 장비 없이 흐름만
"""
import sys

from _common import guarded, load, parser, robot_and_gripper

from leash_arm.hw.checks import check_robot
from leash_arm.hw.io import ConsoleIO, ScriptIO


def main(argv=None, io=None) -> int:
    a = parser(__doc__).parse_args(argv)
    cfg = load(a)
    io = io or (ScriptIO(["y"] * 20) if a.dry_run else ConsoleIO())
    robot, _, _ = robot_and_gripper(cfg)
    rep = check_robot(cfg, robot, io)
    if isinstance(io, ScriptIO):
        print(io.text)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(guarded(main))
