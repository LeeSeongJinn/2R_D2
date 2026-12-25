"""robot, manager, fake_inputs를 따로 띄워 끝까지 확인한다. 로봇은 가짜다."""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")
from bedside_bringup.mock_setup import prepare_mock                      # noqa: E402
from bedside_core.config import config_path                            # noqa: E402
from bedside_interfaces.msg import NurseCall, PatientPrompt, RobotStatus  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]


class Stack:
    def __init__(self, root: Path):
        self.root = root
        self.procs = {}
        for name, module in (("robot", "bedside_robot.robot_node"), ("manager", "bedside_manager.manager_node"),
                             ("inputs", "bedside_bringup.fake_inputs")):
            self.procs[name] = subprocess.Popen(
                [sys.executable, "-m", module, "--ros-args", "-p", f"root:={root}"],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
        self.node = rclpy.create_node("probe")
        self.prompts, self.calls, self.states = [], [], []
        self.node.create_subscription(PatientPrompt, "patient_prompt", self.prompts.append, 50)
        self.node.create_subscription(NurseCall, "nurse_call", self.calls.append, 50)
        self.node.create_subscription(RobotStatus, "robot_status", self.states.append, 100)
        assert self.wait(lambda: self.states)
        self.spin(2.0)                      # 노드끼리 발견할 시간

    def spin(self, sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def wait(self, cond, sec=15.0):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if cond():
                return True
        return False

    def say(self, text):
        self.procs["inputs"].stdin.write(text + "\n")
        self.procs["inputs"].stdin.flush()

    def saw(self, state):
        return any(s.state == state for s in self.states)

    def request_water(self):
        self.say("물 줘")
        assert self.wait(lambda: any(p.object_id == "1" for p in self.prompts))
        self.say("응")

    def close(self):
        for p in self.procs.values():
            p.kill()
            p.wait()
        self.node.destroy_node()


@pytest.fixture
def stack(tmp_path):
    shutil.copytree(config_path(ROOT, "mock.yaml").parent, config_path(tmp_path, "mock.yaml").parent)
    prepare_mock(tmp_path)
    rclpy.init()
    s = Stack(tmp_path)
    yield s
    s.close()
    rclpy.shutdown()


def test_water_delivered(stack):
    stack.request_water()
    assert stack.wait(lambda: stack.saw(RobotStatus.MOVING))
    assert stack.wait(lambda: any(p.question == "가져다 드렸어요" for p in stack.prompts))
    assert stack.states[-1].state == RobotStatus.IDLE


def test_npo(stack):
    card = stack.root / "logs" / "mock" / "card.yaml"
    data = yaml.safe_load(card.read_text(encoding="utf-8"))
    card.write_text(yaml.safe_dump({**data, "npo": True}), encoding="utf-8")
    stack.request_water()
    assert stack.wait(lambda: any(p.question == "지금은 금식 중이에요" for p in stack.prompts))
    stack.spin(1.0)
    assert not stack.calls and not stack.saw(RobotStatus.MOVING)       # 거절은 알리기만 한다
    stack.say("간호사 불러")
    assert stack.wait(lambda: stack.calls)


def test_stop_without_manager(stack):
    stack.procs["manager"].kill()
    stack.procs["manager"].wait()
    stack.say("멈춰")
    assert stack.wait(lambda: stack.saw(RobotStatus.STOPPED), 5)


def test_emergency_while_moving(stack):
    stack.request_water()
    assert stack.wait(lambda: stack.saw(RobotStatus.MOVING))
    stack.say("아파")
    assert stack.wait(lambda: stack.states[-1].state == RobotStatus.STOPPED, 5)
    assert stack.wait(lambda: any(c.urgent for c in stack.calls), 5)


def test_cancel_puts_object_back(stack):
    stack.request_water()
    assert stack.wait(lambda: any(s.phase == "이동" for s in stack.states))
    stack.say("취소")
    assert stack.wait(lambda: any(p.question == "취소하고 제자리로 돌아왔어요" for p in stack.prompts))
    assert any(s.phase == "되돌리기" for s in stack.states)
    assert stack.states[-1].state == RobotStatus.IDLE and stack.states[-1].holding_object_id == ""


def test_stop_word_does_not_put_object_back(stack):
    stack.request_water()
    assert stack.wait(lambda: any(s.phase == "이동" for s in stack.states))
    stack.say("멈춰")
    assert stack.wait(lambda: stack.states[-1].state == RobotStatus.STOPPED, 5)
    stack.spin(2.0)
    assert not any(s.phase in ("되돌리기", "복귀") for s in stack.states)
    assert stack.states[-1].holding_object_id == "1"
