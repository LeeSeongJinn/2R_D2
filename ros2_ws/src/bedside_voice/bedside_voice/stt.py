"""글자 변환. 무음에서 Whisper가 문장을 지어내는 문제를 거른다. legacy/leash_arm/voice.py에서 옮김."""
from __future__ import annotations

import ctypes
import importlib.util
import math
from pathlib import Path

import numpy as np

from bedside_core.dialog.emergency_words import compact


def is_silent(audio: np.ndarray, rms_threshold: float) -> bool:
    a = np.asarray(audio, dtype=np.float32).ravel()
    return a.size == 0 or float(np.sqrt(np.mean(a * a))) < rms_threshold


def is_hotword_list(text: str, hotwords: str) -> bool:
    """글 전체가 hotwords의 낱말 3개 이상을 목록 순서대로 늘어놓은 것인지. 글자 변환이 소리 대신 목록을 적은 것으로 본다."""
    left, count = compact(text), 0
    for word in map(compact, (hotwords or "").split()):
        if word and left.startswith(word):
            left, count = left[len(word):], count + 1
    return not left and count >= 3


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


def _load_cuda_libs() -> None:
    """pip로 받은 CUDA 라이브러리는 검색 경로에 없어서 먼저 올려 둔다. 없으면 그냥 넘어간다."""
    spec = importlib.util.find_spec("nvidia")
    for base in (spec.submodule_search_locations if spec else []):
        for name in ("cublas/lib/libcublas.so.12", "cudnn/lib/libcudnn.so.9"):
            if (Path(base) / name).exists():
                ctypes.CDLL(str(Path(base) / name), mode=ctypes.RTLD_GLOBAL)


class WhisperSTT:
    """audio → (글자, 확신도 0~1). faster-whisper는 여기서만 import한다."""

    def __init__(self, cfg: dict):
        from faster_whisper import WhisperModel
        self.cfg = cfg
        self.device = cfg["device"]
        try:
            if self.device == "cuda":
                _load_cuda_libs()
            self.model = WhisperModel(cfg["model"], device=self.device, compute_type=cfg["compute_type"])
            self._warmup()                      # GPU 문제는 첫 변환에서야 드러난다
        except Exception as e:
            if self.device == "cpu":
                raise
            print(f"[voice] GPU를 못 써서 CPU로 바꿉니다: {e}", flush=True)     # 느려도 "멈춰"는 들어야 한다
            self.device = "cpu"
            self.model = WhisperModel(cfg["model"], device="cpu", compute_type="int8")

    def _warmup(self) -> None:
        segs, _ = self.model.transcribe(np.zeros(16000, np.float32), language=self.cfg["language"], beam_size=1)
        list(segs)

    def moving(self, audio: np.ndarray):
        """로봇이 움직이는 동안의 변환. 설정에 moving_hotwords가 있으면 hotwords 대신 쓴다: 물건 예문을 주면 "그만"·"정지"를 놓치기 쉽다."""
        return self(audio, self.cfg.get("moving_hotwords", self.cfg.get("hotwords")))

    def __call__(self, audio: np.ndarray, hotwords: str | None = None):
        hotwords = self.cfg.get("hotwords") if hotwords is None else hotwords
        if audio.size < self.cfg["min_record_s"] * 16000 or is_silent(audio, self.cfg["silence_rms"]):
            return "", 0.0
        segs, _ = self.model.transcribe(audio, language=self.cfg["language"], vad_filter=True,
                                        beam_size=self.cfg.get("beam_size", 1), hotwords=hotwords or None)
        segs = list(segs)
        if not segs:
            return "", 0.0
        conf = math.exp(sum(s.avg_logprob for s in segs) / len(segs))
        return " ".join(s.text for s in segs).strip(), min(1.0, conf)
