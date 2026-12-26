"""이 노트북 스피커로 나간 소리(영상, 다른 프로그램의 말)를 사람 말로 듣지 않는지 (2026-12-26, 사용자 요청)."""
import sys
import threading
import time

import numpy as np
import pytest

pytest.importorskip("rclpy")
from bedside_interfaces.msg import Emergency, Utterance         # noqa: E402
from bedside_voice.vad import CHUNK                             # noqa: E402
from test_voice_node import AUDIO, CFG, WAKE, node, of          # noqa: E402,F401

LOUD, HUSH = np.full(CHUNK, 0.1, np.float32), np.zeros(CHUNK, np.float32)
MIC = np.linspace(-0.1, 0.1, CHUNK, dtype=np.float32)


def talk(node, text, before=lambda i: None):
    """말 20조각과 침묵 30조각이 마이크로 들어온다. before(i): i번째 조각 직전에 할 일."""
    probs = iter([0.9] * 20 + [0.0] * 30)
    node.endpointer.prob = lambda c: next(probs)
    node.said["text"] = text
    for i in range(50):
        before(i)
        node.on_chunk(MIC)
    node.spin()
    return [m.text for m in of(node, Utterance)]


@pytest.mark.parametrize("text", ["네", "휴지 줘", "지금 몇 시야"])
def test_laptop_sound_is_not_a_command_even_when_an_answer_is_expected(node, text):
    node.said_by_robot("휴지 드릴까요?")                         # 30초 동안 호출어 없이 받는 때
    assert talk(node, text, lambda i: i == 5 and node.on_speaker(LOUD)) == []


def test_person_is_heard_when_the_laptop_is_quiet(node):
    node.said_by_robot("휴지 드릴까요?")
    assert talk(node, "네", lambda i: node.on_speaker(HUSH)) == ["네"]


def test_person_is_heard_after_the_laptop_sound_ends(node):
    node.said_by_robot("휴지 드릴까요?")
    node.on_speaker(LOUD)
    time.sleep(CFG["laptop"]["hold_s"] + 0.1)
    assert talk(node, "네") == ["네"]


@pytest.mark.parametrize("text", ["멈춰", "아파"])
def test_stop_words_are_never_dropped_because_of_laptop_sound(node, text):
    talk(node, text, lambda i: node.on_speaker(LOUD))
    assert len(of(node, Emergency)) == 1


@pytest.mark.parametrize("text,sent", [(WAKE + " 물 줘", "물 줘"), ("간호사 불러", "간호사 불러"), ("어지러워", "어지러워"), ("도와줘", "도와줘")])
def test_wake_word_and_calls_for_help_get_through_laptop_sound(node, text, sent):
    assert talk(node, text, lambda i: node.on_speaker(LOUD)) == [sent]


def test_answer_right_after_the_robots_own_question_is_kept(node):
    """로봇의 안내도 스피커로 나간다. 그것을 다른 소리로 보면 바로 이어진 "응"을 버리게 된다."""
    node.speak = lambda text: node.on_speaker(LOUD)
    node.says.put("휴지 드릴까요?")
    node.says.put(None)
    node.threads[1].join(timeout=2)
    node.on_speaker(LOUD)                                       # 스피커 쪽 소리는 조금 늦게 온다
    assert talk(node, "응") == ["응"]


def test_robots_own_sentence_is_not_a_command_nor_shown(node):
    shown = []
    node.show = shown.append
    node.asked = "휴지 드릴까요?"
    node.said_by_robot(node.asked)
    for speaking in (True, False):
        node.said["text"] = "휴지 드릴까요"
        node.process(AUDIO, speaking=speaking)
    node.spin()
    assert of(node, Utterance) == [] and shown == []


def test_listen_passes_chunks_and_warns_once():
    from bedside_voice.speaker import listen
    code = f"import sys; sys.stdout.buffer.write(b'\\0' * {CHUNK * 4 * 2})"
    got, warned = [], []
    threading.Thread(target=listen, args=(got.append, warned.append, [sys.executable, "-c", code], 0.01), daemon=True).start()
    end = time.monotonic() + 5
    while len(got) < 4 and time.monotonic() < end:              # 끊기면 다시 이어진다
        time.sleep(0.01)
    assert len(got) >= 4 and all(c.shape == (CHUNK,) for c in got) and len(warned) == 1


def test_listen_without_the_program_only_warns():
    from bedside_voice.speaker import listen
    warned = []
    threading.Thread(target=listen, args=(None, warned.append, ["no-such-program"], 0.01), daemon=True).start()
    time.sleep(0.2)
    assert len(warned) == 1
