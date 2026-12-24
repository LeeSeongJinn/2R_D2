from pathlib import Path

import numpy as np
import pytest
import yaml

from bedside_voice.mic import MicHealth
from bedside_voice.stt import clean_transcript, is_silent
from bedside_voice.vad import CHUNK, Endpointer

SOUND, ZERO = np.tile(np.float32([0.1, -0.1]), CHUNK // 2), np.zeros(CHUNK, np.float32)
VAD = {"threshold": 0.5, "pad_s": 0.3, "end_silence_s": 0.7, "min_speech_s": 0.25, "max_s": 8}


def test_mic_not_ok_before_first_sound():
    m = MicHealth(stale_s=0.5, zero_s=2.0)
    assert not m.ok(0.0)
    m.feed(ZERO, 0.0)
    assert not m.ok(0.0)


def test_mic_ok_with_quiet_sound_then_stale():
    m = MicHealth(stale_s=0.5, zero_s=2.0)
    m.feed(SOUND * 0.001, 0.0)
    assert m.ok(0.4) and not m.ok(0.6)


def test_mic_muted_stream_of_zeros_is_not_ok():
    m = MicHealth(stale_s=0.5, zero_s=2.0)
    m.feed(SOUND, 0.0)
    for i in range(1, 30):
        m.feed(ZERO, i * 0.1)
    assert m.ok(1.9) is True and not m.ok(2.9)


@pytest.mark.parametrize("muted", [np.full(CHUNK, 0.004, np.float32), np.tile(np.float32([0, 1, 0, -1]) / 32768, CHUNK // 4), np.full(CHUNK, np.nan, np.float32)])
def test_mic_muted_but_not_zero(muted):
    """음소거한 마이크가 치우친 값이나 끝 자리 잡음만 보내도 살아 있다고 하지 않는다."""
    m = MicHealth(stale_s=0.5, zero_s=2.0, floor=0.00007)
    m.feed(SOUND * 0.002, 0.0)
    for i in range(1, 30):
        m.feed(muted, i * 0.1)
    assert m.ok(1.9) and not m.ok(2.9)


def run(probs):
    it = iter(probs)
    ep = Endpointer(lambda c: next(it), VAD)
    return [a for a in (ep.feed(SOUND) for _ in probs) if a is not None]


def test_endpointer_returns_one_utterance_after_silence():
    assert len(run([0.9] * 20 + [0.0] * 30)) == 1


def test_endpointer_drops_short_noise():
    assert run([0.9] * 3 + [0.0] * 30) == []


def test_endpointer_cuts_long_talk_at_max():
    assert len(run([0.9] * 260)) == 1


def test_clean_transcript():
    assert clean_transcript(" 물 줘. ", 2, ["감사합니다"]) == "물 줘"
    assert clean_transcript("감사합니다", 2, ["감사합니다"]) == ""
    assert clean_transcript("아", 2, []) == ""


def test_a_weak_voice_is_not_thrown_away():
    """최대 음량 0.02의 작은 말. 말소리 감지기는 말로 듣는데 뒤에서 버리면 "멈춰"가 사라진다."""
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "voice.yaml").read_text(encoding="utf-8"))
    assert not is_silent(SOUND / np.abs(SOUND).max() * 0.002, cfg["stt"]["silence_rms"])


def test_is_silent():
    assert is_silent(ZERO, 0.01) and not is_silent(SOUND, 0.01)
