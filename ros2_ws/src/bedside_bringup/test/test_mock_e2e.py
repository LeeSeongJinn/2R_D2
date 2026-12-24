"""robot, manager, fake_inputs를 따로 띄워 끝까지 확인한다. 로봇은 가짜다."""
import json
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
    def __init__(self, root: Path, arm: str = "mock"):
        self.root = root
        self.procs = {}
        for name, module in (("robot", "bedside_robot.robot_node"), ("manager", "bedside_manager.manager_node"),
                             ("inputs", "bedside_bringup.fake_inputs")):
            self.procs[name] = subprocess.Popen(
                [sys.executable, "-m", module, "--ros-args", "-p", f"root:={root}", *(["-p", f"arm:={arm}"] if name == "robot" else [])],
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
    assert stack.wait(lambda: stack.calls)
    stack.spin(1.0)
    assert len(stack.calls) == 1 and not stack.saw(RobotStatus.MOVING)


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


def test_pointing_at_the_charger_delivers_it(stack):
    stack.say("보기 charger")
    stack.spin(2.0)
    stack.say("저거 줘")
    assert stack.wait(lambda: any(p.object_id == "3" for p in stack.prompts))
    stack.say("응")
    assert stack.wait(lambda: any(s.holding_object_id == "3" for s in stack.states))
    assert stack.wait(lambda: any("가져다 드렸어요" in p.question for p in stack.prompts))


def test_gaze_line_from_the_gaze_program_picks_the_object(stack):
    """시선 프로그램이 보낸 이름 없는 시선(책상 좌표) → 로봇 좌표의 물건 → 확인 → 전달. "아니"면 다음 물건."""
    import json
    import socket
    import urllib.request
    where = stack.root / "logs/gaze/desk_to_robot.json"
    where.parent.mkdir(parents=True)
    where.write_text(json.dumps({"desk_to_robot": [[0, -1, 0, 0.8], [1, 0, 0, -0.2], [0, 0, 1, 0], [0, 0, 0, 1]]}))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    stack.procs["gaze"] = subprocess.Popen(
        [sys.executable, "-m", "bedside_gaze.gaze_node", "--ros-args", "-p", f"root:={stack.root}", "-p", f"port:={port}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    eye, charger = (0.2, -0.3, 0.6), (0.2, 0.2, 0.1)              # 로봇 좌표로 (1.1, 0, 0.6), (0.6, 0, 0.1)
    body = json.dumps({"name": "", "eye": eye, "to": [b - a for a, b in zip(eye, charger)]}).encode()

    def look(sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            try:
                urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/gaze", body), timeout=1).close()
            except OSError:
                pass                                              # 아직 켜지는 중
            stack.spin(0.2)
    look(6.0)
    stack.say("저거 줘")
    assert stack.wait(lambda: any(p.question == "충전기 맞나요?" and p.object_id == "3" for p in stack.prompts))
    stack.say("응")
    assert stack.wait(lambda: any(s.holding_object_id == "3" for s in stack.states))
    assert stack.wait(lambda: any("가져다 드렸어요" in p.question for p in stack.prompts))


def test_voice_request_reaches_the_robot_server_and_the_bottle_is_handed_over(tmp_path):
    """음성 → 되묻기 → 환자 카드 → 로봇 서버(모의: 만들어 낸 카메라로 재고 옆에서 잡아 건넨다) → 전달 완료."""
    import socket
    shutil.copytree(config_path(ROOT, "mock.yaml").parent, config_path(tmp_path, "mock.yaml").parent)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    f = config_path(tmp_path, "common.yaml")
    f.write_text(f.read_text(encoding="utf-8").replace("http://127.0.0.1:8765", f"http://127.0.0.1:{port}"), encoding="utf-8")
    prepare_mock(tmp_path)
    server = subprocess.Popen([sys.executable, str(ROOT / "tools/act/fetch_server.py"), "--port", str(port), "--log-dir", str(tmp_path / "server")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rclpy.init()
    stack = Stack(tmp_path, "fetch")
    try:
        stack.spin(3.0)                                          # 서버가 켜질 시간
        stack.request_water()
        assert stack.wait(lambda: any(s.phase == "집기" for s in stack.states), 20), [p.question for p in stack.prompts]
        assert stack.wait(lambda: any(s.phase == "건네기" and s.holding_object_id == "1" for s in stack.states), 60)
        assert stack.wait(lambda: any(p.question == "가져다 드렸어요" for p in stack.prompts), 40), [s.reason for s in stack.states[-1:]]
        assert stack.wait(lambda: stack.states[-1].state == RobotStatus.IDLE) and not stack.calls
        assert (tmp_path / "logs/mock/intakes.jsonl").exists()   # 마신 양이 기록된다
        stack.say("되돌려줘")                                      # 받은 사람이 다른 자리에 내려놓은 병을 원래 자리로
        assert stack.wait(lambda: any(p.question == "병을 원래 자리에 돌려놓을까요?" for p in stack.prompts))
        stack.say("응")
        assert stack.wait(lambda: any(p.question == "제자리에 돌려놓았어요" for p in stack.prompts), 60), [p.question for p in stack.prompts]
        assert stack.wait(lambda: stack.states[-1].state == RobotStatus.IDLE and not stack.states[-1].undo_id) and not stack.calls
        lines = [json.loads(x) for x in (tmp_path / "server/mock/episodes.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [e["result"] for e in lines] == ["handed", "returned"] and lines[1]["undo_of"] == lines[0]["id"]
        assert (tmp_path / "server/mock" / lines[0]["scene"]).exists()
        stack.say("되돌려줘")
        assert stack.wait(lambda: any(p.question == "되돌릴 것이 없어요" for p in stack.prompts))
    finally:
        stack.close()
        server.kill()
        server.wait()
        rclpy.shutdown()
