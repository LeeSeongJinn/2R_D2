"""안내 음성. edge-tts(인터넷) → pyttsx3 → 글자 출력 순서로 시도한다."""
from __future__ import annotations

import asyncio
import subprocess
import tempfile


def _edge(text: str, cfg: dict) -> None:
    import edge_tts
    with tempfile.NamedTemporaryFile(suffix=".mp3") as f:
        com = edge_tts.Communicate(text, cfg["edge_voice"], rate=cfg["edge_rate"])
        asyncio.run(asyncio.wait_for(com.save(f.name), cfg["timeout_s"]))
        subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", f.name],
                       check=True, timeout=cfg["timeout_s"] + 10)


def _pyttsx3(text: str, cfg: dict) -> None:
    import pyttsx3
    engine = pyttsx3.init()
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
