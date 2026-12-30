"""화면에서 고른 환자의 목소리만 명령으로 받는다. "멈춰"와 도와달라는 말은 누구든."""
from pathlib import Path

import numpy as np
import pytest
import rclpy
import yaml

from bedside_interfaces.msg import Emergency, Utterance
from bedside_voice.voice_id import VoiceID
from bedside_voice.voice_node import VoiceNode

CFG = yaml.safe_load((Path(__file__).parents[1] / "config/voice.yaml").read_text(encoding="utf-8"))
LOUD = np.full(16000, 0.1, np.float32)
A, B = np.array([1.0, 0.0]), np.array([0.0, 1.0])


def voices(heard):
    return VoiceID(lambda a: heard, lambda: (lambda c: 1.0), [A, A, B], 0.38, 0.25, ["가", "가", "나"])


def test_only_the_chosen_person_passes():
    assert voices(A).check(LOUD, False, only="가") == (True, 1.0)
    assert voices(B).check(LOUD, False, only="가")[0] is False
    assert voices(A).check(LOUD, False, only="없음") == (False, None)
    assert voices(B).check(LOUD, False)[0] is True                  # 아무도 안 고르면 등록한 누구든


def test_closer_to_someone_else_is_not_the_chosen_person():
    assert voices(np.array([0.6, 0.8])).check(LOUD, False, only="가")[0] is False       # 0.6은 기준을 넘지만 "나"에 더 가깝다


@pytest.mark.parametrize("chosen, heard, taken", [("", B, True), ("가", A, True), ("가", B, False), ("없음", A, False), (None, A, False), ("가", None, False)])
def test_node_follows_the_choice_and_anyone_can_stop(chosen, heard, taken):
    rclpy.init()
    said, sent = {}, []
    n = VoiceNode(CFG, prob=lambda c: 0.0, transcribe=lambda a: (said["text"], 0.9), speak=lambda t: None, voice_id=None if heard is None else voices(heard))
    try:
        n.patient = lambda: chosen
        n.pub_utterance.publish = n.pub_emergency.publish = sent.append
        for text, kind, got in (("귀요미 휴지 갖다줘", Utterance, taken), ("멈춰", Emergency, True), ("간호사 불러", Utterance, True)):
            said["text"] = text
            sent.clear()
            n.process(LOUD, False)
            assert any(isinstance(m, kind) for m in sent) == got, text
    finally:
        n.close()
        n.destroy_node()
        rclpy.shutdown()
