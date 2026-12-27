"""들었으면 "띵", 부른 말을 못 받으면 알려 주기, 안내 음성 저장, 호출어를 붙인 긴 말 (2026-12-27)."""
import time

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")

from bedside_interfaces.msg import Utterance                    # noqa: E402
from bedside_voice import tts                                   # noqa: E402
from test_voice_node import AUDIO, CFG, WAKE, hear, node, of    # noqa: E402,F401

LONG = "오늘 점심에 먹은 약 이름이 뭔지 알려 줘"      # 16자 이상 40자 이하
TOO_LONG = "어제 병원 앞에서 만난 사람이 나한테 물을 갖다 달라고 하면서 오래 이야기했어 그래서 말인데 그 사람이 누구였는지 아직도 기억이 안 나"
RETRY = CFG["wake"].get("retry", "잘 못 들었어요")


@pytest.fixture
def ears(node):
    node.chimes, node.spoken = [], []
    node.chime = lambda: node.chimes.append(1)
    node.speak = node.spoken.append
    return node


def wait_spoken(n, count=1):
    end = time.monotonic() + (2 if count else 0.3)
    while time.monotonic() < end and (not count or len(n.spoken) < count):
        time.sleep(0.01)
    return n.spoken


def test_wake_word_alone_chimes_instead_of_talking(ears):
    assert hear(ears, WAKE) == []
    assert ears.chimes == [1] and wait_spoken(ears, 0) == []


def test_accepted_command_chimes(ears):
    assert hear(ears, WAKE + " 물 갖다줘") == ["물 갖다줘"]
    assert ears.chimes == [1]


def test_side_talk_gets_no_sound(ears):
    assert hear(ears, "오늘 날씨 좋다", TOO_LONG) == []
    assert ears.chimes == [] and wait_spoken(ears, 0) == []


def test_long_command_is_accepted_with_the_wake_word(ears):
    assert hear(ears, WAKE + " " + LONG) == [LONG]


def test_long_command_is_accepted_right_after_calling(ears):
    assert hear(ears, WAKE, LONG) == [LONG]


def test_long_talk_in_the_answer_window_is_still_dropped(ears):
    ears.said_by_robot("물 드릴까요?")
    assert hear(ears, LONG) == []
    assert wait_spoken(ears, 0) == []


@pytest.mark.parametrize("texts", [(WAKE + " " + TOO_LONG,), (WAKE, TOO_LONG)])
def test_called_but_too_long_is_told(ears, texts):
    assert hear(ears, *texts) == []
    assert wait_spoken(ears) == [RETRY]


def test_called_but_too_quiet_is_told(ears):
    ears.said["text"] = WAKE + " 물 줘"
    ears.process(AUDIO * 0.01, speaking=False)
    ears.spin()
    assert of(ears, Utterance) == [] and wait_spoken(ears) == [RETRY]


def test_only_told_once_per_call_and_no_new_window(ears):
    assert hear(ears, WAKE, TOO_LONG, TOO_LONG, "그건 뭐야") == []
    assert wait_spoken(ears) == [RETRY]
    time.sleep(0.1)
    assert hear(ears, "그건 뭐야") == []


def test_chime_is_not_mistaken_for_laptop_sound(ears):
    hear(ears, WAKE)
    ears.on_speaker(AUDIO)
    assert ears.played == float("-inf")


def test_same_prompt_is_made_only_once(monkeypatch):
    made, played = [], []
    monkeypatch.setattr(tts, "_synth", lambda text, cfg: made.append(text) or text.encode())
    monkeypatch.setattr(tts, "_play", lambda data, timeout: played.append(data))
    tts._cache.clear()
    tts.warm(["물 드릴까요?"], CFG["tts"])
    tts.speak("물 드릴까요?", CFG["tts"])
    tts.speak("컵 드릴까요?", CFG["tts"])
    tts.speak("컵 드릴까요?", CFG["tts"])
    assert made == ["물 드릴까요?", "컵 드릴까요?"] and len(played) == 3


def test_chime_is_a_short_wav():
    import io
    import wave
    with wave.open(io.BytesIO(tts.chime_wav(CFG["tts"]))) as w:
        assert 0.05 <= w.getnframes() / w.getframerate() <= 0.3
