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
