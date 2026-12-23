"""S7 음성 — 마이크·스피커 없이 로직을 검증한다."""
import json
import os
import threading

import cv2
import numpy as np
import pytest

from leash_arm.config import load_config
from leash_arm.logger import EpisodeLogger
from leash_arm.pipeline import Pipeline
from leash_arm.types import Decision
from leash_arm.voice import Speaker, clean_transcript, is_silent, load_voice_config
from leash_arm.world import MockWorld

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def vcfg():
    return load_voice_config()


# ═════════ 음성: 말 듣기 ═════════
@pytest.mark.parametrize("raw", ["감사합니다.", " 시청해 주셔서 감사합니다! ", "Thank you.", "구독과 좋아요", "아", "", "  .  ",
                                 "MBC 뉴스 ", "감사합니다~"])
def test_stt_hallucinations_become_empty(vcfg, raw):
    assert clean_transcript(raw, vcfg) == ""


@pytest.mark.parametrize("raw, want", [(" 빨간 컵 A에 놔. ", "빨간 컵 A에 놔"), ("가위 줘!", "가위 줘"),
                                       ("감사합니다 빨간 컵 치워 주세요", "감사합니다 빨간 컵 치워 주세요")])
def test_stt_real_commands_kept(vcfg, raw, want):
    assert clean_transcript(raw, vcfg) == want


def test_silence_detection(vcfg):
    rng = np.random.default_rng(0)
    th = vcfg["stt"]["silence_rms"]
    assert is_silent(rng.normal(0, th / 5, 16000), th)
    assert not is_silent(0.2 * np.sin(np.linspace(0, 2000, 16000)), th)
    assert is_silent(np.zeros(0), th)


def test_hallucination_does_not_start_dialogue(cfg, vcfg):
    """환청이 걸러져 빈 문자열이 되면 파이프라인은 아무 상태도 바꾸지 않는다 (S5에서 만든 동작과 연결)."""
    p = Pipeline.mock(cfg)
    ep = p.handle(clean_transcript("시청해 주셔서 감사합니다.", vcfg))
    assert ep.decision == Decision.CLARIFY and p.pending is None and not p.robot.trace


# ═════════ 음성: 말하기 ═════════
class _Eng:
    def __init__(self, name, fail=False):
        self.name, self.fail, self.said = name, fail, []

    def say(self, text):
        if self.fail:
            raise ConnectionError("인터넷 끊김")
        self.said.append(text)


def test_tts_falls_back_and_remembers(vcfg):
    a, b = _Eng("edge", fail=True), _Eng("pyttsx3")
    sp = Speaker(vcfg, engines=[a, b])
    sp("네, 할게요.")
    sp("다 했어요.")
    assert b.said == ["네, 할게요.", "다 했어요."] and len(sp.failures) == 1     # 실패한 엔진은 다시 안 씀


def test_tts_all_fail_still_prints(vcfg, capsys):
    sp = Speaker(vcfg, engines=[_Eng("edge", True), _Eng("pyttsx3", True)])
    sp("거부합니다")
    assert "거부합니다" in capsys.readouterr().out and not sp.speaking


def test_tts_speaking_flag_blocks_listening(vcfg):
    seen = []
    gate = threading.Event()

    class Slow:
        name = "slow"

        def say(self, text):
            seen.append(sp.speaking)
            gate.wait(1)
    sp = Speaker(vcfg, engines=[Slow()])
    t = threading.Thread(target=sp.say, args=("말하는 중",))
    t.start()
    t.join(0.05)
    assert sp.speaking                                   # 말하는 동안 True → 녹음하지 않음
    gate.set()
    t.join()
    assert seen == [True] and not sp.speaking


def test_tts_unavailable_engines_skipped(vcfg):
    sp = Speaker(vcfg)                                   # 이 환경엔 edge_tts·pyttsx3가 없음 → print만 남음
    assert [e.name for e in sp.engines][-1] == "print"


# ═════════ 실행 스크립트 ═════════
