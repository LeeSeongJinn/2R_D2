import time

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")
import yaml                                                     # noqa: E402
from pathlib import Path                                        # noqa: E402

from bedside_interfaces.msg import Emergency, Heartbeat, RobotStatus, Utterance   # noqa: E402
from bedside_voice.vad import CHUNK                             # noqa: E402
from bedside_voice.voice_node import VoiceNode                  # noqa: E402

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "voice.yaml").read_text(encoding="utf-8"))
AUDIO = np.tile(np.float32([0.1, -0.1]), 8000)


@pytest.fixture
def node():
    rclpy.init()
    said = {"text": ""}
    n = VoiceNode(CFG, prob=lambda c: 0.0, transcribe=lambda a: (said["text"], 0.9), speak=lambda t: None)
    n.said, n.got = said, []
    n.gate.until = float("inf")                         # 호출어는 아래에서 따로 시험한다
    probe = rclpy.create_node("probe")
    for typ, topic in ((Emergency, "emergency"), (Utterance, "utterance"), (Heartbeat, "heartbeat")):
        probe.create_subscription(typ, topic, n.got.append, 50)

    def spin(sec=0.4):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=0.02)
            rclpy.spin_once(probe, timeout_sec=0.02)
    n.spin = spin
    spin()
    n.got.clear()
    yield n
    n.close()
    probe.destroy_node()
    n.destroy_node()
    rclpy.shutdown()


def of(node, typ):
    return [m for m in node.got if isinstance(m, typ)]


def test_emergency_goes_out_as_emergency_only(node):
    node.said["text"] = "아파"
    node.process(AUDIO, speaking=False)
    node.spin()
    assert [m.kind for m in of(node, Emergency)] == [Emergency.EMERGENCY]
    assert of(node, Emergency)[0].event_id and not of(node, Utterance)


def test_stop_is_heard_even_while_robot_speaks(node):
    node.said["text"] = "멈춰"
    node.process(AUDIO, speaking=True)
    node.spin()
    assert [m.kind for m in of(node, Emergency)] == [Emergency.STOP]


def test_wait_is_a_stop_only_while_the_arm_moves(node):
    """"잠깐만"은 부르지 않아도, 움직이는 중에만 정지. 들고 서서 기다릴 때나 안내 음성과 겹칠 때는 아니다."""
    node.said["text"] = "잠깐만"
    for state, phase, speaking, stops in ((RobotStatus.IDLE, "", False, 0), (RobotStatus.MOVING, "집기", False, 1), (RobotStatus.MOVING, "집기", True, 0),
                                          (RobotStatus.MOVING, CFG["stop"]["still"][0], False, 0)):
        node.got.clear()
        node._on_status(RobotStatus(state=state, phase=phase))
        node.process(AUDIO, speaking=speaking)
        node.spin()
        assert [m.kind for m in of(node, Emergency)] == [Emergency.STOP] * stops, (state, phase, speaking)


def test_still_phase_is_the_one_the_robot_sends():
    common = yaml.safe_load((Path(__file__).resolve().parents[2] / "bedside_bringup/config/common.yaml").read_text(encoding="utf-8"))
    assert common["fetch_link"]["phases"]["waiting"] in CFG["stop"]["still"]


def test_utterance(node):
    node.said["text"] = "물 갖다줘"
    node.process(AUDIO, speaking=False)
    node.spin()
    assert [m.text for m in of(node, Utterance)] == ["물 갖다줘"]


def test_robot_voice_and_long_talk_are_dropped(node):
    node.said["text"] = "물 갖다줘"
    node.process(AUDIO, speaking=True)
    node.said["text"] = "어제 병원 앞에서 만난 사람이 물을 갖다 달라고 했어"
    node.process(AUDIO, speaking=False)
    node.spin()
    assert not of(node, Utterance)


def test_heartbeat_only_with_live_mic(node):
    node.spin(0.6)
    assert not of(node, Heartbeat)
    node.on_chunk(AUDIO[:CHUNK])
    node.spin(0.3)
    assert of(node, Heartbeat)


def test_no_heartbeat_after_stt_failure(node):
    def boom(a):
        raise RuntimeError("stt")
    node.transcribe = boom
    node.process(AUDIO, speaking=False)
    node.on_chunk(AUDIO[:CHUNK])
    node.got.clear()
    node.spin(0.6)
    assert not of(node, Heartbeat)


def test_speech_overlapping_tts_is_dropped_even_if_tts_ends_first(node):
    """말 구간은 침묵 0.7초 뒤에 끝난다. 그때 안내가 이미 끝났어도 로봇 목소리는 버려야 한다."""
    probs = iter([0.9] * 20 + [0.0] * 30)
    node.endpointer.prob = lambda c: next(probs)
    node.said["text"] = "물 갖다줘"
    node.speaking = True
    for i in range(50):
        if i == 20:
            node.speaking = False
        node.on_chunk(AUDIO[:CHUNK])
    node.spin()
    assert not of(node, Utterance)


@pytest.mark.parametrize("word", ["응", "네", "예", "어"])
def test_one_syllable_answers_get_through(node, word):
    node.said["text"] = word
    node.process(AUDIO, speaking=False)
    node.spin()
    assert [m.text for m in of(node, Utterance)] == [word]


def hear(node, text, **kw):
    node.said["text"] = text
    node.process(AUDIO, speaking=False, **kw)
    node.spin()
    return [m.text for m in of(node, Utterance)]


def test_talk_without_the_name_is_dropped(node):
    node.gate.until = float("-inf")
    assert hear(node, "물 갖다줘") == []
    assert hear(node, "로봇아, 물 갖다줘") == ["물 갖다줘"]             # 이름과 함께
    assert hear(node, "휴지도 줘") == ["물 갖다줘", "휴지도 줘"]          # 부른 뒤 잠깐은 이름 없이


@pytest.mark.parametrize("text", ["멈춰", "아파"])
def test_stop_and_emergency_need_no_name(node, text):
    node.gate.until = float("-inf")
    hear(node, text)
    assert len(of(node, Emergency)) == 1


@pytest.mark.parametrize("text", ["도와줘", "간호사 불러줘", "어지러워"])
def test_help_needs_no_name(node, text):
    node.gate.until = float("-inf")
    assert hear(node, text) == [text]


def test_only_the_name_is_answered_and_the_answer_window_opens(node):
    node.gate.until = float("-inf")
    said = []
    node.speak = said.append
    assert hear(node, "로봇아!") == [] and said == [CFG["wake"]["reply"]]
    node.gate.until = float("-inf")
    node.says.put("물 맞나요?")
    node.spin()
    assert hear(node, "응") == ["응"]                                  # 로봇이 물은 뒤에는 이름 없이 대답


def test_sound_detector_opens_the_gate_and_its_death_does_not_stop_listening(node):
    node.gate.until = float("-inf")
    node.detect = lambda c: True
    node.on_chunk(np.zeros(CHUNK, np.float32))
    assert hear(node, "물 줘") == ["물 줘"]

    def boom(c):
        raise RuntimeError("limit")
    node.detect = boom
    node.on_chunk(AUDIO[:CHUNK])
    assert node.detect is None and node.health.last_sound is not None


def test_long_sentence_is_measured_after_the_name(node):
    node.gate.until = float("-inf")
    assert hear(node, "로봇아 저기 있는 충전기 좀 갖다줘") == ["저기 있는 충전기 좀 갖다줘"]
