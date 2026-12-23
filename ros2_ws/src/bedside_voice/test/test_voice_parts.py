import numpy as np

from bedside_voice.mic import MicHealth
from bedside_voice.stt import clean_transcript, is_silent
from bedside_voice.vad import CHUNK, Endpointer

SOUND, ZERO = np.full(CHUNK, 0.1, np.float32), np.zeros(CHUNK, np.float32)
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


def test_is_silent():
    assert is_silent(ZERO, 0.01) and not is_silent(SOUND, 0.01)
