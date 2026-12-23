"""음성 — 말 듣기(STT)와 말하기(TTS). 설정은 config/voice.yaml.

STT: faster-whisper. 무음·잡음에서 Whisper가 '감사합니다' 같은 문장을 지어내는 문제가 있어
     (1) 녹음 RMS가 작으면 아예 인식하지 않고 (2) 알려진 환청 문장만 나오면 '못 들음'(빈 문자열)으로 돌려준다.
     빈 문자열은 파이프라인이 "다시 말씀해 주세요"로 처리하고 아무 상태도 바꾸지 않는다.
TTS: order 순서대로 시도하고 실패하면 다음 엔진 (인터넷 끊기면 edge → pyttsx3 → print).
     말하는 동안 speaking=True — 그동안 녹음하지 않아 로봇 목소리를 명령으로 듣지 않는다.
"""
from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_voice_config(path: Optional[str] = None) -> dict:
    with open(path or ROOT / "config" / "voice.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ───────── 말 듣기 ─────────
def is_silent(audio: np.ndarray, rms_threshold: float) -> bool:
    a = np.asarray(audio, dtype=np.float32).ravel()
    return a.size == 0 or float(np.sqrt(np.mean(a * a))) < rms_threshold


def _norm(t: str) -> str:
    return re.sub(r"[\s\.\,\!\?…~\-·'\"]+", "", t).lower()


def clean_transcript(text: str, vcfg: dict) -> str:
    """인식 결과 정리: 앞뒤 공백·끝 문장부호 제거, 환청 문장·너무 짧은 결과는 빈 문자열."""
    t = (text or "").strip().strip(".,!?… ")
    if len(_norm(t)) < vcfg["stt"]["min_chars"]:
        return ""
    n = _norm(t)
    for h in vcfg["stt"]["hallucinations"]:
        hn = _norm(h)
        if n == hn or (n.startswith(hn) and len(n) <= len(hn) + 2):
            return ""
    return t


class WhisperSTT:
    """푸시투토크: Enter로 녹음 시작 → Enter로 끝 (또는 max_record_s). 실제 장비 PC에서만 동작."""

    def __init__(self, vcfg: dict):
        from faster_whisper import WhisperModel
        import sounddevice as sd
        s = vcfg["stt"]
        self.v, self.sd = vcfg, sd
        self.model = WhisperModel(s["model"], device=s["device"], compute_type=s["compute_type"])

    def record(self, wait_enter: Callable[[], None] = input) -> np.ndarray:
        s = self.v["stt"]
        sr = s["sample_rate"]
        chunks: list = []
        stop = threading.Event()

        def cb(indata, frames, t, status):
            chunks.append(indata.copy())
            if sum(len(c) for c in chunks) >= s["max_record_s"] * sr:
                stop.set()
        with self.sd.InputStream(samplerate=sr, channels=1, dtype="float32", callback=cb):
            th = threading.Thread(target=lambda: (wait_enter(), stop.set()), daemon=True)
            th.start()
            stop.wait(s["max_record_s"] + 0.5)
        return np.concatenate(chunks).ravel() if chunks else np.zeros(0, np.float32)

    def transcribe(self, audio: np.ndarray) -> str:
        s = self.v["stt"]
        if audio.size < s["min_record_s"] * s["sample_rate"] or is_silent(audio, s["silence_rms"]):
            return ""
        segs, _ = self.model.transcribe(audio, language=s["language"], vad_filter=True, beam_size=1)
        return clean_transcript(" ".join(seg.text for seg in segs), self.v)


# ───────── 말하기 ─────────
class EdgeTTS:
    name = "edge"

    def __init__(self, vcfg: dict):
        import edge_tts  # noqa: F401  (없으면 여기서 실패 → 다음 엔진)
        self.v = vcfg

    def say(self, text: str) -> None:
        import asyncio
        import os
        import subprocess
        import tempfile
        import edge_tts
        t = self.v["tts"]
        fd, path = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
        try:
            asyncio.run(asyncio.wait_for(edge_tts.Communicate(text, t["edge_voice"], rate=t["edge_rate"]).save(path),
                                         t["timeout_s"]))
            subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path], check=True,
                           timeout=t["timeout_s"] + 10)
        finally:
            os.remove(path)


class Pyttsx3TTS:
    name = "pyttsx3"

    def __init__(self, vcfg: dict):
        import pyttsx3
        self.eng = pyttsx3.init()

    def say(self, text: str) -> None:
        self.eng.say(text)
        self.eng.runAndWait()


class PrintTTS:
    name = "print"

    def __init__(self, vcfg: Optional[dict] = None, out: Callable[[str], None] = print):
        self.out = out

    def say(self, text: str) -> None:
        self.out(f"🔊 {text}")


ENGINES = {"edge": EdgeTTS, "pyttsx3": Pyttsx3TTS, "print": PrintTTS}


class Speaker:
    """order 순서로 엔진을 준비하고, 말하다 실패한 엔진은 빼고 다음 엔진으로 다시 말한다."""

    def __init__(self, vcfg: dict, engines: Optional[list] = None, log: Callable[[str], None] = lambda m: None):
        self.log = log
        self.speaking = False
        self._lock = threading.Lock()
        if engines is not None:
            self.engines = list(engines)
        else:
            self.engines = []
            for name in vcfg["tts"]["order"]:
                try:
                    self.engines.append(ENGINES[name](vcfg))
                except Exception as e:
                    log(f"TTS '{name}' 사용 불가: {type(e).__name__}")
        if not self.engines:
            self.engines = [PrintTTS()]
        self.failures: list[str] = []

    def __call__(self, text: str) -> None:
        self.say(text)

    def say(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            self.speaking = True
            try:
                while self.engines:
                    eng = self.engines[0]
                    try:
                        eng.say(text)
                        return
                    except Exception as e:
                        self.failures.append(f"{eng.name}: {type(e).__name__}: {e}")
                        self.log(f"TTS '{eng.name}' 실패 → 다음 엔진")
                        self.engines.pop(0)
                PrintTTS().say(text)                 # 모든 엔진이 죽어도 화면에는 남긴다
                self.engines = [PrintTTS()]
            finally:
                self.speaking = False
