from pathlib import Path

import numpy as np
import yaml

from bedside_voice.voice_id import VoiceID, load_voice_id, save

AUDIO = np.ones(16000, np.float32)


def speaker(vector, voiced=1.0):
    return VoiceID(embed=lambda a: vector, prob_factory=lambda: (lambda c: voiced),
                   prints=[np.array([1.0, 0.0])], min_score=0.4, short_min_score=0.25)


def test_own_voice_passes_and_other_fails():
    assert speaker([1.0, 0.0]).check(AUDIO, short=False) == (True, 1.0)
    assert speaker([0.0, 1.0]).check(AUDIO, short=False)[0] is False


def test_short_answer_uses_lower_bar():
    s = speaker([0.3, 0.954])
    assert s.check(AUDIO, short=True)[0] and not s.check(AUDIO, short=False)[0]


def test_no_speech_or_too_short_is_rejected():
    assert speaker([1.0, 0.0], voiced=0.0).check(AUDIO, short=True) == (False, None)
    assert speaker(None).check(AUDIO, short=True) == (False, None)


def test_load_without_voiceprint_or_with_other_model_is_off(tmp_path):
    said = []
    cfg = {"enabled": True, "model": str(tmp_path / "a.onnx"), "voiceprint": str(tmp_path / "v.npz"),
           "min_score": 0.4, "short_min_score": 0.25}
    assert load_voice_id(cfg, said.append) is None and said
    save(tmp_path / "v.npz", [np.array([1.0, 0.0])], "other.onnx")
    said.clear()
    assert load_voice_id(cfg, said.append) is None and "모델" in said[0]
    assert load_voice_id({**cfg, "enabled": False}, said.append) is None and len(said) == 1


def test_best_of_long_and_command_prints_counts():     # 긴 말 견본과 짧은 명령 견본 중 가까운 쪽 (2026-12-27 측정)
    two = VoiceID(embed=lambda a: [0.0, 1.0], prob_factory=lambda: (lambda c: 1.0),
                  prints=[np.array([1.0, 0.0]), np.array([0.0, 1.0])], min_score=0.38, short_min_score=0.25)
    assert two.check(AUDIO, short=False) == (True, 1.0)


def test_config_bar_is_the_measured_one():
    n = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "voice.yaml").read_text(encoding="utf-8"))["voice_id"]
    assert n["min_score"] == 0.38 and n["short_min_score"] == 0.25
