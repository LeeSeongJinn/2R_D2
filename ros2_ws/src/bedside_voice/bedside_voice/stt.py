"""글자 변환. 무음에서 Whisper가 문장을 지어내는 문제를 거른다. legacy/leash_arm/voice.py에서 옮김."""
from __future__ import annotations

import math

import numpy as np

from bedside_core.dialog.emergency_words import compact


def is_silent(audio: np.ndarray, rms_threshold: float) -> bool:
    a = np.asarray(audio, dtype=np.float32).ravel()
    return a.size == 0 or float(np.sqrt(np.mean(a * a))) < rms_threshold


def clean_transcript(text: str, min_chars: int, hallucinations: list, short_answers: list = ()) -> str:
    t = (text or "").strip().strip(".,!?… ")
    n = compact(t)
    if len(n) < min_chars and n not in short_answers:
        return ""
    for h in hallucinations:
        hn = compact(h)
        if n == hn or (n.startswith(hn) and len(n) <= len(hn) + 2):
            return ""
    return t


class WhisperSTT:
    """audio → (글자, 확신도 0~1). faster-whisper는 여기서만 import한다."""

    def __init__(self, cfg: dict):
        from faster_whisper import WhisperModel
        self.cfg = cfg
        self.model = WhisperModel(cfg["model"], device=cfg["device"], compute_type=cfg["compute_type"])

    def __call__(self, audio: np.ndarray):
        if audio.size < self.cfg["min_record_s"] * 16000 or is_silent(audio, self.cfg["silence_rms"]):
            return "", 0.0
        segs, _ = self.model.transcribe(audio, language=self.cfg["language"], vad_filter=True, beam_size=1)
        segs = list(segs)
        if not segs:
            return "", 0.0
        conf = math.exp(sum(s.avg_logprob for s in segs) / len(segs))
        return " ".join(s.text for s in segs).strip(), min(1.0, conf)
