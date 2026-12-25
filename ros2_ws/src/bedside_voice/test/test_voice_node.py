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

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "voice.yaml").read_text(encoding="utf-8"))
AUDIO = np.full(16000, 0.1, np.float32)
WAKE = CFG["wake"]["words"][0]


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
    node.said["text"] = WAKE + ", 물 갖다줘"
    node.process(AUDIO, speaking=False)
    node.spin()
    assert [m.text for m in of(node, Utterance)] == ["물 갖다줘"]


def hear(node, *texts):
    for text in texts:
        node.said["text"] = text
        node.process(AUDIO, speaking=False)
    node.spin()
    return [m.text for m in of(node, Utterance)]


def test_talk_without_wake_word_is_dropped(node):
    assert hear(node, "오늘 날씨 좋다", "응", "귀여운 강아지", "과자 맛있더라", "이리 줘") == []


def test_wake_word_alone_opens_the_next_utterance_once(node):
    assert hear(node, WAKE, "지금 몇 시야", "그건 뭐야") == ["지금 몇 시야"]


def test_answer_without_wake_word_only_after_a_question(node):
    node.said_by_robot("가져다 드렸어요")
    assert hear(node, "응") == []
    node.said_by_robot("물 맞나요?")
    assert hear(node, "응") == ["응"]


def test_answer_window_closes(node):
    node.said_by_robot("다시 말씀해 주세요")
    node.open_until -= CFG["wake"]["answer_s"] + 1
    assert hear(node, "응") == []


@pytest.mark.parametrize("text", ["과자 달라고", "물 줘", "휴지 좀 주세요", "충전기 갖다줘", "물 마시고 싶어"])
def test_clear_request_for_an_item_needs_no_wake_word(node, text):
    assert hear(node, text) == [text]


def test_no_wake_words_means_everything_is_a_command(node):
    node.cfg = {**CFG, "wake": {"words": [], "answer_s": 8}}
    assert hear(node, "물 줘") == ["물 줘"]


@pytest.mark.parametrize("text", ["멈춰", "아파"])
def test_emergency_needs_no_wake_word(node, text):
    node.said["text"] = text
    node.process(AUDIO, speaking=False)
    node.spin()
    assert of(node, Emergency)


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
    node.said_by_robot("물 맞나요?")
    node.said["text"] = word
    node.process(AUDIO, speaking=False)
    node.spin()
    assert [m.text for m in of(node, Utterance)] == [word]


# ── 로봇이 묻는 중에 한 긍정 대답 (2026-12-25, 사용자 요청) ──
def _say_over_robot(node, text, asking=True):
    node.asking = asking
    node.transcribe = lambda a: (text, 0.6)
    node.process(AUDIO, speaking=True)
    node.spin()


@pytest.mark.parametrize("word", ["응", "네", "맞아", "그래 줘"])
def test_yes_while_robot_asks_gets_through_without_wake_word(node, word):
    _say_over_robot(node, word)
    assert [m.text for m in of(node, Utterance)] == [word]


@pytest.mark.parametrize("text", ["아니", "응 아니로 대답해 주세요", "물 드릴까요", "맞나 봐"])
def test_other_speech_while_robot_asks_is_still_dropped(node, text):
    _say_over_robot(node, text)
    assert of(node, Utterance) == []


def test_yes_while_robot_is_not_asking_is_dropped(node):
    _say_over_robot(node, "응", asking=False)
    assert of(node, Utterance) == []


def test_window_does_not_reopen_after_answer_during_question(node):
    node.speak = lambda text: _say_over_robot(node, "응")
    node.says.put("물 드릴까요?")
    node.says.put(None)
    node.threads[1].join(timeout=2)
    node.spin()
    assert [m.text for m in of(node, Utterance)] == ["응"] and node.open_until == 0.0


@pytest.mark.parametrize("heard,sent", [("물 드릴까요?  어", ["어"]), ("물 드릴까요 네 줘", ["네줘"]),
                                        ("물 드릴까요?", []), ("물 드릴까요 아니", [])])
def test_answer_recorded_together_with_the_question(node, heard, sent):
    # 마이크가 로봇의 질문과 대답을 한 덩어리로 녹음한다 (2026-12-25 시뮬에서 확인)
    node.asked = "물 드릴까요?"
    _say_over_robot(node, heard)
    assert [m.text for m in of(node, Utterance)] == sent
