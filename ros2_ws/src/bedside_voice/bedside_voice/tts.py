"""안내 음성. edge-tts(인터넷) → pyttsx3 → 글자 출력 순서로 시도한다."""
from __future__ import annotations

import asyncio
import io
import subprocess
import tempfile
import threading
import wave

import numpy as np

_cache: dict = {}       # (목소리, 빠르기, 글) → mp3. 메모리에만 두고 끄면 없어진다
CACHE_MAX = 64


def _synth(text: str, cfg: dict) -> bytes:
    import edge_tts
    with tempfile.NamedTemporaryFile(suffix=".mp3") as f:
        com = edge_tts.Communicate(text, cfg["edge_voice"], rate=cfg["edge_rate"])
        asyncio.run(asyncio.wait_for(com.save(f.name), cfg["timeout_s"]))
        return f.read()


def _mp3(text: str, cfg: dict) -> bytes:
    key = (cfg["edge_voice"], cfg["edge_rate"], text)
    data = _cache.get(key)
    if data is None:
        data = _synth(text, cfg)
        if len(_cache) >= CACHE_MAX:
            _cache.pop(next(iter(_cache)), None)
        _cache[key] = data
    return data


def _play(data: bytes, timeout: float, volume: int = 100) -> None:
    subprocess.run(["ffplay", "-nodisp", "-volume", str(volume), "-autoexit", "-loglevel", "quiet", "-i", "-"],
                   input=data, check=True, timeout=timeout)


def warm(texts: list, cfg: dict) -> None:
    """자주 하는 안내를 미리 만들어 둔다. 인터넷이 없으면 그만둔다 (말할 때 다시 시도)."""
    for text in texts:
        try:
            _mp3(text, cfg)
        except Exception:
            return


def chime_wav(cfg: dict) -> bytes:
    sr = 16000
    t = np.arange(int(sr * cfg["chime_s"])) / sr
    tone = 0.3 * np.sin(2 * np.pi * cfg["chime_hz"] * t) * np.minimum(1.0, (t[-1] - t) / 0.05) * np.minimum(1.0, t / 0.01)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((tone * 32767).astype(np.int16).tobytes())
    return out.getvalue()


def chime(cfg: dict) -> None:
    """"띵". 기다리지 않고 돌아온다. 소리를 못 내도 듣기는 계속한다."""
    def run() -> None:
        try:
            _play(chime_wav(cfg), 3)
        except Exception as e:
            print(f"[voice] 알림음을 내지 못했습니다: {e}", flush=True)
    threading.Thread(target=run, daemon=True).start()


def _edge(text: str, cfg: dict) -> None:
    _play(_mp3(text, cfg), cfg["timeout_s"] + 10, cfg.get("volume", 100))


def _pyttsx3(text: str, cfg: dict) -> None:
    import pyttsx3
    engine = pyttsx3.init()
    engine.setProperty("volume", cfg.get("volume", 100) / 100)
    engine.say(text)
    engine.runAndWait()


def speak(text: str, cfg: dict) -> None:
    for engine in (_edge, _pyttsx3):
        try:
            engine(text, cfg)
            return
        except Exception:                       # 다음 엔진으로
            continue
    print(f"[안내] {text}")
