"""로봇 서버의 where()가 팔의 holding을 읽으므로, 서버에 넘기는 팔은 모두 이 속성이 있어야 한다. 시뮬(mujoco)이 없는 PC에서도 본다."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def test_every_arm_the_server_reads_has_holding():
    for file, name in (("ros2_ws/src/bedside_robot/bedside_robot/act_arm.py", "ActArm"),
                       ("ros2_ws/src/bedside_robot/bedside_robot/act_mock.py", "MockJointArm"),
                       ("tools/sim/world.py", "SimArm")):
        tree = ast.parse((ROOT / file).read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
        assert any(isinstance(n, ast.Assign) and n.targets[0].id == "holding" for n in cls.body), name
