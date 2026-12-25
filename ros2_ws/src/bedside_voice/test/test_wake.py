import numpy as np
import pytest

from bedside_voice.wake import Gate, make_detector

CFG = {"engine": "text", "names": ["로봇", "로봇아"], "open_s": 8, "answer_s": 10}


@pytest.mark.parametrize("text,rest", [("로봇아 물 줘", "물 줘"), ("로봇아, 물 줘.", "물 줘"), ("로 봇 아 물 줘", "물 줘"), ("로봇 물 줘", "물 줘"), ("로봇아", ""), ("로봇아!", "")])
def test_name_is_cut_off(text, rest):
    assert Gate(CFG).take(text, 0, 0) == rest


def test_name_in_the_middle_does_not_wake():
    assert Gate(CFG).take("저 로봇아 뭐야", 0, 0) is None


def test_window_counts_from_when_the_speech_began():
    g = Gate(CFG)
    g.wake(0)
    assert g.take("물 줘", 7.9, 11) == "물 줘" and g.take("물 줘", 8.1, 8.2) is None      # 글자로 바꾸는 데 3초 걸려도 받는다


def test_answer_window_is_not_shortened_by_a_name():
    g = Gate(CFG)
    g.asked(0)
    g.wake(0)
    assert g.take("응", 9.9, 10) == "응"


def test_off_takes_everything():
    assert Gate({**CFG, "engine": "off"}).take("물 줘", 0, 0) == "물 줘"


def test_porcupine_without_a_key_falls_back_to_text(monkeypatch):
    monkeypatch.delenv("PICOVOICE_ACCESS_KEY", raising=False)
    told = []
    cfg = {**CFG, "engine": "porcupine", "keyword_file": "", "model_file": "", "sensitivity": 0.5}
    assert make_detector(cfg, told.append) is None and "PICOVOICE_ACCESS_KEY" in told[0]
    assert make_detector(CFG) is None


def test_porcupine_gets_16bit_sound(monkeypatch):
    pytest.importorskip("pvporcupine")
    from bedside_voice.wake import Porcupine
    from bedside_voice.vad import CHUNK, SR
    import pvporcupine
    got = {}

    class Fake:
        def process(self, pcm):
            got["pcm"] = pcm
            return 0
    monkeypatch.setenv("PICOVOICE_ACCESS_KEY", "x")
    monkeypatch.setattr(pvporcupine, "create", lambda **kw: got.update(kw) or Fake())
    p = Porcupine({"keyword_file": "a.ppn", "model_file": "ko.pv", "sensitivity": 0.5})
    assert p(np.full(CHUNK, 2.0, np.float32)) and got["pcm"].dtype == np.int16 and got["pcm"].max() == 32767 and got["keyword_paths"] == ["a.ppn"]
    assert (CHUNK, SR) == (512, 16000)                       # Porcupine이 받는 조각 크기와 소리 빠르기
