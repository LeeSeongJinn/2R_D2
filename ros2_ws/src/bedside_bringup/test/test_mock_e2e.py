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
    def __init__(self, root: Path, arm: str = "mock", objects: bool = True):
        self.root = root
        self.procs = {}
        for name, module in (("robot", "bedside_robot.robot_node"), ("manager", "bedside_manager.manager_node"),
                             ("inputs", "bedside_bringup.fake_inputs")):
            self.procs[name] = subprocess.Popen(
                [sys.executable, "-m", module, "--ros-args", "-p", f"root:={root}", *(["-p", f"arm:={arm}"] if name == "robot" else []),
                 *(["-p", "objects:=false"] if name == "inputs" and not objects else [])],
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
    assert not (stack.root / "logs" / "mock" / "intakes.jsonl").exists()      # 돌려놓은 물은 마신 양이 아니다
    assert stack.states[-1].state == RobotStatus.IDLE and stack.states[-1].holding_object_id == ""


def test_stop_word_does_not_put_object_back(stack):
    stack.request_water()
    assert stack.wait(lambda: any(s.phase == "이동" for s in stack.states))
    stack.say("멈춰")
    assert stack.wait(lambda: stack.states[-1].state == RobotStatus.STOPPED, 5)
    stack.spin(2.0)
    assert not any(s.phase in ("되돌리기", "복귀") for s in stack.states)
    assert stack.states[-1].holding_object_id == "1"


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
    assert stack.wait(lambda: any(p.question == "충전기 드릴까요?" and p.object_id == "3" for p in stack.prompts))
    stack.say("응")
    assert stack.wait(lambda: any(s.holding_object_id == "3" for s in stack.states))
    assert stack.wait(lambda: any("가져다 드렸어요" in p.question for p in stack.prompts))


@pytest.fixture


def fetch(tmp_path, request):
    """로봇 서버(모의)를 따로 띄우고 arm:=fetch로 켠 것. param: 카메라 노드의 목록에서 뺄 물건."""
    import socket
    shutil.copytree(config_path(ROOT, "mock.yaml").parent, config_path(tmp_path, "mock.yaml").parent)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    f = config_path(tmp_path, "common.yaml")
    f.write_text(f.read_text(encoding="utf-8").replace("http://127.0.0.1:8765", f"http://127.0.0.1:{port}"), encoding="utf-8")
    mock = config_path(tmp_path, "mock.yaml")
    lines = mock.read_text(encoding="utf-8").splitlines(keepends=True)
    mock.write_text("".join(x for x in lines if f"label: {getattr(request, 'param', '-')}," not in x), encoding="utf-8")
    prepare_mock(tmp_path)
    server = subprocess.Popen([sys.executable, str(ROOT / "tools/act/fetch_server.py"), "--port", str(port), "--root", str(tmp_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rclpy.init()
    stack = Stack(tmp_path, "fetch", objects=getattr(request, "param", "-") != "by-test")   # by-test: 카메라 목록을 시험이 보낸다
    try:
        stack.spin(3.0)                                          # 서버가 켜질 시간
        yield stack
    finally:
        stack.close()
        server.kill()
        server.wait()
        rclpy.shutdown()


def test_voice_request_reaches_the_robot_server_and_the_bottle_is_handed_over(fetch, tmp_path):
    """음성 → 되묻기 → 환자 카드 → 로봇 서버(모의: 만들어 낸 카메라로 재고 옆에서 잡아 건넨다) → 전달 완료."""
    stack = fetch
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
    lines = [json.loads(x) for x in (tmp_path / "logs/mock/episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["result"] for e in lines] == ["handed", "returned"] and lines[1]["undo_of"] == lines[0]["id"]
    assert (tmp_path / "logs/mock" / lines[0]["scene"]).exists()
    stack.say("되돌려줘")
    assert stack.wait(lambda: any(p.question == "되돌릴 것이 없어요" for p in stack.prompts))


def test_voice_request_pushes_the_tissue_box_closer_and_back(fetch):
    stack = fetch
    stack.say("휴지 가까이 놔줘")
    assert stack.wait(lambda: any(p.question == "곽티슈를 가까이 옮겨 드릴까요?" for p in stack.prompts)), [p.question for p in stack.prompts]
    stack.say("응")
    assert stack.wait(lambda: any(p.question == "가까이 옮겨 두었어요" for p in stack.prompts), 90), ([p.question for p in stack.prompts], [s.reason for s in stack.states[-1:]])
    assert stack.wait(lambda: stack.states[-1].undo_name == "휴지 상자") and not stack.calls
    stack.say("되돌려줘")
    assert stack.wait(lambda: any(p.question == "휴지 상자를 원래 자리에 돌려놓을까요?" for p in stack.prompts))
    stack.say("응")
    assert stack.wait(lambda: any(p.question == "제자리에 돌려놓았어요" for p in stack.prompts), 90), [p.question for p in stack.prompts]


def test_nurse_screen_gets_the_call_changes_the_card_and_releases_the_stop(stack, monkeypatch):
    """간호사 화면 서버(backend)까지. 금식 → 거부와 호출 → 간호사가 카드를 고침 → 전달 → 긴급 → 해제."""
    pytest.importorskip("fastapi")
    import os
    import socket
    import urllib.request
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    def ask(method, path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", None if body is None else json.dumps(body).encode(), method=method,
                                     headers={"X-Nurse-Password": "pw", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.load(r)

    def state():
        try:
            return ask("GET", "/state")
        except OSError:
            return {"calls": [], "robot": None}

    def edit(**kw):
        c = state()["card"]
        seen = c.pop("updated_at")
        c.pop("updated_by")
        ask("PUT", "/card", {"form": {**c, **kw}, "by": "간호사A", "seen": seen})
    waiting = lambda: [c for c in state()["calls"] if not c["acked"]]      # noqa: E731
    start = lambda: stack.procs.__setitem__("backend", subprocess.Popen(   # noqa: E731
        [sys.executable, "-m", "backend.app.nurse_main", "--root", str(stack.root), "--port", str(port)], cwd=ROOT,
        env={**os.environ, "NURSE_PASSWORD": "pw"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    start()
    assert stack.wait(lambda: state()["robot"], 20)
    edit(npo=True)
    stack.request_water()
    assert stack.wait(lambda: any(p.question == "지금은 금식 중이에요" for p in stack.prompts)), stack.prompts
    stack.spin(1.0)
    assert not waiting()                                 # 거절은 알리기만 한다 (2026-12-25 사용자 결정)
    stack.say("간호사 불러")
    assert stack.wait(lambda: waiting()), stack.prompts
    call, = waiting()
    assert call["reason"] == "환자 요청" and call["said"] == "간호사 불러" and not stack.saw(RobotStatus.MOVING)
    ask("POST", f"/calls/{call['id']}/ack", {"by": "간호사A"})

    stack.procs["backend"].kill()                        # 껐다 켜도 확인한 호출이 다시 울리지 않는다
    stack.procs["backend"].wait()
    start()
    assert stack.wait(lambda: state()["robot"], 20)
    stack.spin(1.0)
    assert not waiting()
    time.sleep(1.0)
    edit(npo=False)
    stack.prompts.clear()
    stack.request_water()
    assert stack.wait(lambda: any("가져다 드렸어요" in p.question for p in stack.prompts), 20), ([p.question for p in stack.prompts], state()["robot"])

    stack.say("아파")
    assert stack.wait(lambda: any(c["urgent"] for c in waiting())) and stack.wait(lambda: state()["robot"]["needs_release"])
    assert len(waiting()) == 1                           # voice와 manager에서 온 같은 긴급은 하나
    assert ask("POST", "/release", {"by": "간호사A"})["ok"] and stack.wait(lambda: not state()["robot"]["needs_release"])


@pytest.mark.parametrize("fetch", ["water"], indirect=True)


def test_a_bottle_the_camera_node_does_not_list_is_searched_for_and_handed_over(fetch):
    """화면 끝에 걸린 물건은 카메라 노드가 목록에서 뺀다. 물어보고 승낙하면 서버가 찾아 건넨다."""
    fetch.say("물 줘")
    assert fetch.wait(lambda: any("옆을 둘러보고" in p.question for p in fetch.prompts), 20), [p.question for p in fetch.prompts]
    assert not fetch.saw(RobotStatus.MOVING)
    fetch.say("응")
    assert fetch.wait(lambda: any(s.phase == "건네기" and s.holding_object_id == "water" for s in fetch.states), 60), [p.question for p in fetch.prompts]
    assert fetch.wait(lambda: any(p.question == "가져다 드렸어요" for p in fetch.prompts), 40) and not fetch.calls


# ── 시선 쪽으로 돌려 보고 가져오기 ──
def camera(stack):
    """시험이 내는 카메라 목록. 돌려주는 집합에 label을 넣으면 보이고 빼면 안 보인다."""
    from bedside_interfaces.msg import DetectedObject, DetectedObjects
    where = {"water": ("1", (0.5, -0.2, 0.1)), "tissue": ("2", (0.5, 0.2, 0.1)), "charger": ("3", (0.6, 0.0, 0.1))}
    seen, pub = {"water", "tissue"}, stack.node.create_publisher(DetectedObjects, "detected_objects", 10)

    def send():
        m = DetectedObjects()
        m.header.stamp = stack.node.get_clock().now().to_msg()
        m.header.frame_id = "base_link"
        for label in sorted(seen):
            i, p = where[label]
            d = DetectedObject(id=i, label=label, confidence=0.9)
            d.position.x, d.position.y, d.position.z = p
            m.objects.append(d)
        pub.publish(m)
    stack.node.create_timer(0.3, send)
    stack.spin(1.5)
    return seen


def look_at_the_charger(stack, seen):
    """화면에 없는 충전기 쪽을 보고 "저거 가지고 와" → 팔이 그쪽으로 돈 뒤에야 충전기가 보인다."""
    stack.say("시선 0.6 0.0")
    stack.spin(2.0)
    stack.say("저거 가지고 와")
    assert stack.wait(lambda: any(s.phase == "바라보기" for s in stack.states), 10), ([p.question for p in stack.prompts], [s.refused for s in stack.states[-1:]])
    assert stack.wait(lambda: stack.states[-1].state == RobotStatus.IDLE, 20)
    seen.add("charger")
    assert stack.wait(lambda: any(p.question == "충전기 드릴까요?" for p in stack.prompts)), [p.question for p in stack.prompts]
    stack.say("시선")                                        # 시선 직선을 그만 보낸다


@pytest.mark.parametrize("fetch", ["by-test"], indirect=True)
def test_the_camera_turns_where_the_patient_looks_and_the_thing_is_brought(fetch):
    stack = fetch
    look_at_the_charger(stack, camera(stack))
    stack.say("응")
    assert stack.wait(lambda: any(p.question == "가져다 드렸어요" for p in stack.prompts), 90), ([p.question for p in stack.prompts], [s.reason for s in stack.states[-1:]])
    assert stack.wait(lambda: stack.states[-1].state == RobotStatus.IDLE) and not stack.calls


@pytest.mark.parametrize("fetch", ["by-test"], indirect=True)
def test_after_saying_no_the_camera_goes_back_for_the_next_request(fetch):
    stack = fetch
    seen = camera(stack)
    look_at_the_charger(stack, seen)
    stack.say("아니")
    seen.clear()                                             # 돌린 채로는 물이 안 보인다
    stack.spin(4.0)
    stack.states.clear()
    stack.say("물 줘")
    assert stack.wait(lambda: any(s.phase == "바라보기" for s in stack.states), 10), [p.question for p in stack.prompts]
    assert stack.wait(lambda: stack.states[-1].state == RobotStatus.IDLE, 20)
    seen.add("water")
    assert stack.wait(lambda: any(p.question == "물 드릴까요?" for p in stack.prompts)), [p.question for p in stack.prompts]
