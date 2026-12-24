"""그리퍼 점검: 빈 상태 열기·닫기 5회 → 물체 잡기. '잡음' 판정이 맞는지 본다.
  python tools/check_gripper.py [--dry-run]
"""
import sys

from _common import guarded, load, parser, robot_and_gripper

from leash_arm.hw.checks import check_gripper
from leash_arm.hw.io import ConsoleIO, ScriptIO


def main(argv=None, io=None) -> int:
    a = parser(__doc__).parse_args(argv)
    cfg = load(a)
    robot, gripper, world = robot_and_gripper(cfg)
    if a.dry_run:                       # 모의: 두 번째 질문(물체 준비) 때 컵 위로 TCP를 옮겨 둔다
        cup = world.get("red_cup_0")
        gz = cup.pos[2] + cup.height - world.depth(cup)
        class DryIO(ScriptIO):
            n = 0

            def ask(self, prompt):
                DryIO.n += 1
                if DryIO.n == 2:
                    robot.movel([cup.pos[0], cup.pos[1], gz], cfg["robot"]["tool_down_abc"], 100, 200)
                return super().ask(prompt)
        io = io or DryIO()
    io = io or ConsoleIO()
    rep = check_gripper(cfg, gripper, io)
    if isinstance(io, ScriptIO):
        print(io.text)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(guarded(main))
