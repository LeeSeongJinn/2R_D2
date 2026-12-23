import time

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")
import yaml                                                     # noqa: E402
from pathlib import Path                                        # noqa: E402

from bedside_interfaces.msg import Emergency, Heartbeat, Utterance   # noqa: E402
from bedside_voice.vad import CHUNK                             # noqa: E402
from bedside_voice.voice_node import VoiceNode                  # noqa: E402

CFG = yaml.safe_load((Path(__file__).resolve().parents[4] / "config" / "voice.yaml").read_text(encoding="utf-8"))
AUDIO = np.full(16000, 0.1, np.float32)


@pytest.fixture
def node():
    rclpy.init()
    said = {"text": ""}
    n = VoiceNode(CFG, prob=lambda c: 0.0, transcribe=lambda a: (said["text"], 0.9), speak=lambda t: None)
    n.said, n.got = said, []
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
    node.on_chunk(np.full(CHUNK, 0.1, np.float32))
    node.spin(0.3)
    assert of(node, Heartbeat)


def test_no_heartbeat_after_stt_failure(node):
    def boom(a):
        raise RuntimeError("stt")
    node.transcribe = boom
    node.process(AUDIO, speaking=False)
    node.on_chunk(np.full(CHUNK, 0.1, np.float32))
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
        node.on_chunk(np.full(CHUNK, 0.1, np.float32))
    node.spin()
    assert not of(node, Utterance)


@pytest.mark.parametrize("word", ["응", "네", "예", "어"])
def test_one_syllable_answers_get_through(node, word):
    node.said["text"] = word
    node.process(AUDIO, speaking=False)
    node.spin()
    assert [m.text for m in of(node, Utterance)] == [word]
