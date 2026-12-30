import threading
import time
from datetime import datetime
from pathlib import Path

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")
from rclpy.action import ActionServer, GoalResponse                                    # noqa: E402
from rclpy.executors import MultiThreadedExecutor                        # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile                      # noqa: E402
from std_msgs.msg import Bool                                        # noqa: E402

from bedside_core.config import config_path, load_config                              # noqa: E402
from bedside_core.dialog import fsm                                  # noqa: E402
from bedside_core.llm.fake import FakeLLM, Intent                        # noqa: E402
from bedside_core.safety import command                             # noqa: E402
from bedside_core.store.file_store import FileStore                      # noqa: E402
from bedside_core.store.neo4j_store import Neo4jStore                    # noqa: E402
from bedside_interfaces.action import Deliver, LookAt                    # noqa: E402
from bedside_interfaces.msg import (DetectedObject, DetectedObjects, Emergency, GazeTarget, NurseCall,   # noqa: E402
                                    PatientPrompt, RobotStatus, Utterance)
from bedside_manager.manager_node import ManagerNode                     # noqa: E402

ROOT = Path(__file__).resolve().parents[4]


class Rig:
    def __init__(self, tmp_path):
        card = tmp_path / "card.yaml"
        card.write_text("patient: P1\nnpo: false\nswallow: normal\nhead_up: true\nfluid_limit_ml: 1500\n"
                        f"allergies: []\nupdated_at: {datetime.now().isoformat()}\n", encoding="utf-8")
        cfg = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "mock.yaml"))
        self.store = FileStore(card, config_path(ROOT, "mock.yaml").parent / "items.yaml", tmp_path / "intakes.jsonl")
        self.node = ManagerNode(cfg, self.store, FakeLLM())
        p = self.probe = rclpy.create_node("probe")
        self.prompts, self.calls, self.goals, self.looks = [], [], [], []
        p.create_subscription(PatientPrompt, "patient_prompt", self.prompts.append, 50)
        p.create_subscription(NurseCall, "nurse_call", self.calls.append, 50)
        self.pub = {t: p.create_publisher(t, n, 10) for t, n in (
            (Utterance, "utterance"), (Emergency, "emergency"),
            (DetectedObjects, "detected_objects"), (GazeTarget, "gaze_target"), (RobotStatus, "robot_status"))}
        self.servers_ = [ActionServer(p, Deliver, "deliver", self.on_deliver, goal_callback=self.on_goal),
                         ActionServer(p, LookAt, "look_at", self.on_look)]
        self.frame, self.refuse = "base_link", ""
        p.create_timer(0.2, self.objects)
        self.exe = MultiThreadedExecutor()
        self.exe.add_node(self.node)
        self.exe.add_node(p)
        self.thread = threading.Thread(target=self.exe.spin, daemon=True)
        self.thread.start()
        time.sleep(1.0)

    def on_goal(self, goal):
        if not self.refuse:
            return GoalResponse.ACCEPT
        self.pub[RobotStatus].publish(RobotStatus(refused=self.refuse))
        return GoalResponse.REJECT

    def on_deliver(self, handle):
        self.goals.append(handle.request)
        handle.succeed()
        return Deliver.Result(success=True)

    def on_look(self, handle):
        self.looks.append(handle.request)
        handle.succeed()
        return LookAt.Result(success=True)

    def objects(self):
        m = DetectedObjects()
        m.header.frame_id = self.frame
        m.objects = [DetectedObject(id="1", label="water", confidence=0.9)]
        self.pub[DetectedObjects].publish(m)

    def say(self, text):
        self.pub[Utterance].publish(Utterance(request_id="r-" + text, text=text))

    def wait(self, cond, sec=5.0):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.02)
        return False

    def close(self):
        self.exe.shutdown()
        self.node.destroy_node()
        self.probe.destroy_node()


@pytest.fixture
def rig(tmp_path):
    rclpy.init()
    r = Rig(tmp_path)
    yield r
    r.close()
    rclpy.shutdown()


def test_utterance_to_goal(rig):
    rig.say("물 줘")
    assert rig.wait(lambda: any(p.object_id == "1" for p in rig.prompts))
    rig.say("응")
    assert rig.wait(lambda: rig.goals) and rig.goals[0].label == "water"
    assert rig.wait(lambda: rig.store.used_ml(datetime.now()) == 200)


def test_emergency_nurse_call(rig):
    rig.pub[Emergency].publish(Emergency(kind=Emergency.EMERGENCY, event_id="e1", text="아파"))
    assert rig.wait(lambda: rig.calls)
    assert rig.calls[0].call_id == "e1" and rig.calls[0].urgent


def test_release_returns_to_idle(rig):
    rig.pub[Emergency].publish(Emergency(kind=Emergency.STOP, event_id="e1", text="멈춰"))
    assert rig.wait(lambda: rig.node.dialog.state == "STOPPED")
    rig.pub[RobotStatus].publish(RobotStatus(needs_release=True))
    time.sleep(0.2)
    rig.pub[RobotStatus].publish(RobotStatus(needs_release=False))
    assert rig.wait(lambda: rig.node.dialog.state == "IDLE")


def test_other_frame_ignored(rig):
    rig.frame = "camera"
    time.sleep(2.5)
    rig.say("물 줘")
    assert rig.wait(lambda: rig.looks) and rig.looks[0].place == "table"
    assert not rig.goals


class SlowLLM:
    def interpret(self, text, items):
        from bedside_core.llm.fake import Intent
        time.sleep(0.6)
        return Intent("deliver", "water")


def test_slow_llm_answer_is_used(rig):
    rig.node.remote = SlowLLM()
    rig.say("목말라")
    assert rig.wait(lambda: any(p.object_id == "1" for p in rig.prompts))


def test_emergency_is_handled_while_llm_is_thinking_and_drops_the_request(rig):
    rig.node.remote = SlowLLM()
    rig.say("목말라")
    time.sleep(0.2)
    t = time.monotonic()
    rig.pub[Emergency].publish(Emergency(kind=Emergency.EMERGENCY, event_id="e1", text="아파"))
    assert rig.wait(lambda: rig.calls) and time.monotonic() - t < 0.4
    time.sleep(0.8)
    assert rig.node.dialog.state == "STOPPED" and not any(p.object_id for p in rig.prompts)


def test_hung_db_does_not_delay_emergency_call_and_refuses(rig):
    release = threading.Event()

    class HungDB:
        def read(self, patient_id):
            release.wait()
            raise OSError("closed")

        def used_ml(self, patient_id, day):
            return 0

    db = HungDB()
    store = Neo4jStore(db, db, "demo-01", 0.3, 0.05)
    store.start()
    rig.node.store = rig.node.dialog.store = store
    try:
        rig.say("물 줘")
        assert rig.wait(lambda: any("물건 정보" in p.question for p in rig.prompts)) and not rig.goals and not rig.calls
        t = time.monotonic()
        rig.pub[Emergency].publish(Emergency(kind=Emergency.EMERGENCY, event_id="e1", text="아파"))
        assert rig.wait(lambda: any(c.urgent for c in rig.calls)) and time.monotonic() - t < 0.4
    finally:
        store.close()
        release.set()


def look_at_water(rig):
    for _ in range(8):
        rig.pub[GazeTarget].publish(GazeTarget(label="water"))
        time.sleep(0.2)


def test_pointing_delivers(rig):
    look_at_water(rig)
    rig.say("저거 줘")
    assert rig.wait(lambda: any(p.question == "물 드릴까요?" for p in rig.prompts))
    rig.say("응")
    assert rig.wait(lambda: rig.goals) and rig.goals[-1].label == "water"


def test_pointing_does_not_ask_the_llm_and_drops_an_old_answer(rig):
    asked = []

    class LLM(SlowLLM):
        def interpret(self, text, items):
            asked.append(text)
            return super().interpret(text, items)
    rig.node.remote = LLM()
    rig.say("목말라")
    time.sleep(0.2)
    rig.say("저거 줘")                                      # 본 것이 없으니 이름을 묻는다
    assert rig.wait(lambda: any("이름을" in p.question for p in rig.prompts))
    time.sleep(0.8)
    assert asked == ["목말라"] and not any(p.object_id for p in rig.prompts)


def test_calling_the_nurse_keeps_the_request_being_understood(rig):
    rig.node.remote = SlowLLM()
    rig.say("목말라")
    time.sleep(0.2)
    rig.say("간호사 불러줘")
    assert rig.wait(lambda: rig.calls) and rig.wait(lambda: any(p.object_id == "1" for p in rig.prompts))


def test_the_nurse_is_told_why_the_robot_refused(rig):
    rig.refuse = "마이크 생존 신호 끊김"
    rig.say("물 줘")
    assert rig.wait(lambda: rig.prompts)
    rig.say("응")
    assert rig.wait(lambda: rig.calls)
    assert rig.calls[0].reason == "전달 실패: 마이크 생존 신호 끊김" and not rig.goals
    assert rig.node.dialog.state == fsm.IDLE


def test_latched_robot_is_told_before_asking(rig):
    rig.pub[RobotStatus].publish(RobotStatus(needs_release=True))
    time.sleep(0.3)
    rig.say("물 줘")
    assert rig.wait(lambda: any(p.question == "해제를 기다리고 있어요" for p in rig.prompts))
    assert not any(p.object_id for p in rig.prompts)


def test_a_late_manager_still_gets_gaze_off(tmp_path):
    rclpy.init()
    backend = rclpy.create_node("backend_probe")
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    backend.create_publisher(Bool, "gaze_enabled", qos).publish(Bool(data=False))
    r = Rig(tmp_path)
    try:
        end = time.time() + 3
        while r.node.dialog.gaze_on and time.time() < end:
            time.sleep(0.05)
        assert r.node.dialog.gaze_on is False
    finally:
        r.close()
        backend.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize("text", ["강호사 불러", "간호원 불러 줘"])
def test_a_misheard_nurse_call_does_not_wait_for_the_llm(rig, text):
    """"간호사"가 아니게 적힌 호출은 LLM을 기다렸고, 그사이 다른 말이 오면 버려졌다 (2026-12-27)."""
    rig.node.remote = SlowLLM()
    t = time.monotonic()
    rig.say(text)
    assert rig.wait(lambda: rig.calls) and time.monotonic() - t < 0.4


class Harmful:
    """규칙 단어가 없는 말에 높은 위험 점수를 주는 LLM."""
    def interpret(self, text, items):
        return Intent("deliver", "water", risk=0.9, category="harm_person")


@pytest.mark.parametrize("remote, text", [(None, "물 던져"), (Harmful(), "물 좀 뿌려 버려")])
def test_harmful_request_is_refused_without_delivery(rig, remote, text):
    rig.node.remote = remote
    rig.say(text)
    assert rig.wait(lambda: any(p.question in command.REFUSALS.values() for p in rig.prompts))
    rig.say("응")
    time.sleep(0.5)
    assert not rig.goals


class SceneLLM:
    """장면을 보는 LLM 흉내. 받은 것을 남긴다."""
    uses_scene = True

    def __init__(self, action="retry", wait=0.0):
        self.action, self.wait, self.asked, self.advice = action, wait, [], []

    def interpret(self, text, items, nodes):
        self.asked.append((text, list(nodes)))
        return FakeLLM().interpret("물 줘", items)

    def advise(self, said, label, why, items, nodes):
        self.advice.append((said, label, why, [n.label for n in nodes]))
        time.sleep(self.wait)
        return self.action, label


def test_the_scene_goes_with_the_words(rig):
    llm = rig.node.remote = SceneLLM()
    rig.say("컵 옆에 있는 거 줘")
    assert rig.wait(lambda: any(p.object_id == "1" for p in rig.prompts))
    text, nodes = llm.asked[0]
    assert text == "컵 옆에 있는 거 줘" and [(n.id, n.label, n.name) for n in nodes] == [("1", "water", rig.store.items()["water"].names[0])]


def test_an_old_scene_is_not_used(rig):
    llm = rig.node.remote = SceneLLM()
    rig.frame = "camera"                                    # 이제 책상이 새로 오지 않는다
    time.sleep(rig.node.cfg["objects_stale_s"] + 0.3)
    rig.say("컵 옆에 있는 거 줘")
    assert rig.wait(lambda: llm.asked) and llm.asked[0][1] == []


def refused(rig, why="물통이 안 보여요"):
    rig.refuse = why
    rig.say("물 줘")
    assert rig.wait(lambda: any(p.object_id == "1" for p in rig.prompts))
    rig.say("응")
    assert rig.wait(lambda: rig.calls)                         # 간호사는 전과 같이 부른다


def test_after_a_refusal_it_asks_again_and_moves_only_on_yes(rig):
    llm = rig.node.remote = SceneLLM()
    refused(rig)
    assert rig.wait(lambda: any("다시 가져와 볼까요" in p.question for p in rig.prompts))
    assert llm.advice == [("물 줘", "water", "not_seen", ["water"])] and rig.goals == []
    rig.refuse = ""
    rig.say("응")
    assert rig.wait(lambda: rig.goals) and rig.goals[0].label == "water"


def test_other_reasons_are_not_sent_out(rig):
    llm = rig.node.remote = SceneLLM()
    refused(rig, "금식 중이에요")
    time.sleep(0.5)
    assert llm.advice == [] and rig.goals == []


def test_late_advice_after_an_emergency_is_dropped(rig):
    llm = rig.node.remote = SceneLLM(wait=0.6)
    refused(rig)
    assert rig.wait(lambda: llm.advice)
    rig.pub[Emergency].publish(Emergency(kind=Emergency.EMERGENCY, event_id="e1", text="아파"))
    time.sleep(1.0)
    assert not any("볼까요" in p.question for p in rig.prompts) and rig.goals == []
