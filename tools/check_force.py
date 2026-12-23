"""힘 센서 점검: 10초 기준값·노이즈 → place_force_n, handover_pull_n 추천 → 손으로 눌러 반응 확인.
  python tools/check_force.py [--dry-run]
"""
import sys

from _common import guarded, load, parser, robot_and_gripper

from leash_arm.hw.checks import check_force
from leash_arm.hw.io import ConsoleIO, ScriptIO


def main(argv=None, io=None) -> int:
    a = parser(__doc__).parse_args(argv)
    cfg = load(a)
    robot, _, world = robot_and_gripper(cfg)
    if a.dry_run:                           # 모의 힘 센서에 노이즈를 넣고, '누르기' 때 접촉을 흉내 낸다
        import numpy as np
        rng = np.random.default_rng(0)
        base = robot.tool_force_z
        state = {"press": False}
        robot.tool_force_z = lambda: base() + rng.normal(0, 0.15) + (12.0 if state["press"] else 0.0)

        class DryIO(ScriptIO):
            def ask(self, prompt):
                if "눌러" in self.out[-1]:
                    state["press"] = True
                return super().ask(prompt)
        io = io or DryIO()
    io = io or ConsoleIO()
    rep = check_force(cfg, robot, io)
    if isinstance(io, ScriptIO):
        print(io.text)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(guarded(main))
