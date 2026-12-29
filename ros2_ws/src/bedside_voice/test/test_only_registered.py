"""등록한 사람의 말만 받는 모드 (all_vla.py --voice): 확인이 고장 나도 명령은 버리고, "멈춰"는 누구 말이든 받는다."""
import numpy as np
import pytest
import rclpy
import yaml
from pathlib import Path

from bedside_interfaces.msg import Emergency, Utterance
from bedside_voice.voice_node import VoiceNode, without_wake

CFG = yaml.safe_load((Path(__file__).parents[1] / "config/voice.yaml").read_text(encoding="utf-8"))
LOUD = np.full(16000, 0.1, np.float32)


class Print:
    def __init__(self, answer):
        self.answer = answer

    def check(self, audio, short):
        if self.answer is None:
            raise RuntimeError("고장")
        return self.answer, 0.1


@pytest.mark.parametrize("answer, only, taken", [(False, True, False), (None, True, False), (True, True, True), (None, False, True)])
def test_only_registered_voices_give_commands_but_anyone_can_stop(answer, only, taken):
    rclpy.init()
    said, sent = {"text": "귀요미 컵 갖다줘"}, []
    n = VoiceNode(CFG, prob=lambda c: 0.0, transcribe=lambda a: (said["text"], 0.9), speak=lambda t: None, voice_id=Print(answer))
    try:
        n.only_registered = only
        n.pub_utterance.publish = n.pub_emergency.publish = sent.append
        n.process(LOUD, False)
        assert any(isinstance(m, Utterance) for m in sent) == taken
        said["text"] = "멈춰"
        n.process(LOUD, False)
        assert isinstance(sent[-1], Emergency)
    finally:
        n.close()
        n.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize("mine, taken", [(True, True), (False, False)])
def test_without_the_wake_word_only_registered_voices_are_taken(mine, taken):
    rclpy.init()
    said, sent = {}, []
    n = VoiceNode(without_wake(CFG), prob=lambda c: 0.0, transcribe=lambda a: (said["text"], 0.9), speak=lambda t: None, voice_id=Print(mine))
    try:
        n.only_registered = True
        n.pub_utterance.publish = sent.append
        for text in ("저장해", "아까처럼 해 줘", "오늘 11시 50분에 저장한 대로 해 줘"):
            said["text"] = text
            n.process(LOUD, False)
        assert len(sent) == (3 if taken else 0)
    finally:
        n.close()
        n.destroy_node()
        rclpy.shutdown()


@pytest.fixture
def ear():
    rclpy.init()
    said, sent, lines = {}, [], []
    n = VoiceNode(without_wake(CFG), prob=lambda c: 0.0, transcribe=lambda a: (said["text"], 0.9), speak=lambda t: None, voice_id=Print(False))
    n.only_registered, n.show = True, lines.append
    n.pub_utterance.publish = n.pub_emergency.publish = sent.append

    def hear(text, mine, audio=LOUD, **kw):
        said["text"], n.voice_id = text, Print(mine)
        sent.clear(), lines.clear(), n.peeked.clear()          # 앞의 것과 같은 말로 보지 않게
        n.process(audio, kw.pop("speaking", False), **kw)
        return list(sent), " ".join(lines)
    yield hear
    n.close()
    n.destroy_node()
    rclpy.shutdown()


SECRET = "어제 병원비가 얼마"


@pytest.mark.parametrize("text", [SECRET, SECRET * 5, "휴지 갖다줘", "그 사람이 '" + SECRET + "' 했대 (진짜)"])
@pytest.mark.parametrize("mine", [False, None])
@pytest.mark.parametrize("size", [0.1, 0.001])
def test_what_others_say_is_neither_sent_nor_shown(ear, text, mine, size):
    sent, lines = ear(text, mine, np.full(16000, size, np.float32))
    assert sent == [] and "버림" in lines and "내용 숨김" in lines
    assert "병원비" not in lines and "휴지" not in lines and "진짜" not in lines


def test_words_over_the_laptop_sound_are_not_shown(ear):
    sent, lines = ear(SECRET, False, laptop=True)
    assert sent == [] and "버림" in lines and "병원비" not in lines


def test_my_own_words_are_still_shown_with_the_reason(ear):
    sent, lines = ear("휴지 갖다줘", True)
    assert [m.text for m in sent] == ["휴지 갖다줘"] and "휴지 갖다줘" in lines
    sent, lines = ear("오늘 " * 40, True)
    assert sent == [] and "오늘" in lines and "너무 긴 말" in lines


@pytest.mark.parametrize("mine", [True, False, None])
@pytest.mark.parametrize("text", ["멈춰", "아파", "살려 줘", "손이 꼈어"])
def test_anyone_stops_the_robot_whatever_the_voice_check_says(ear, text, mine):
    for kw in ({}, {"laptop": True}, {"speaking": True}):
        sent, _ = ear(text, mine, **kw)
        assert len(sent) == 1 and isinstance(sent[0], Emergency), kw


@pytest.fixture
def mine_only(ear, monkeypatch):
    monkeypatch.setitem(CFG["stop"], "emergency_anyone", False)
    return ear


@pytest.mark.parametrize("text", ["아파", "살려 줘", "비상"])
def test_emergency_words_only_from_the_chosen_person_when_set(mine_only, text):
    for peek in (False, True):
        assert mine_only(text, False, peek=peek)[0] == []
        for sure in (True, None):                                       # 본인이거나, 확인이 고장 나 알 수 없으면 선다
            sent, _ = mine_only(text, sure, peek=peek)
            assert len(sent) == 1 and sent[0].kind == Emergency.EMERGENCY


def test_others_can_still_stop_with_stop_words_when_set(mine_only):
    for text in ("멈춰", "그만", "정지", "아파 멈춰", "비상정지"):
        sent, _ = mine_only(text, False)
        assert len(sent) == 1 and sent[0].kind == Emergency.STOP, text


def test_a_voice_too_short_to_tell_stops_when_set(mine_only, monkeypatch):
    monkeypatch.setattr(Print, "check", lambda self, audio, short: (False, None))
    assert len(mine_only("악", False)[0]) == 1
