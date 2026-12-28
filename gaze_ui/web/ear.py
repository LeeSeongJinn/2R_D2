"""마이크로 짧은 대답을 듣는다. 이 PC 안에서만 처리한다: 소리는 메모리에만 두고 저장하거나 밖으로 보내지 않는다. 로봇을 움직이지 않는다.

시선 환경에는 음성 인식이 없어 venvs/bedside의 파이썬으로 이 파일을 따로 돌리고(child) 글자만 받는다(Ear).
말 구간 자르기와 글자 변환은 팀 음성 노드(ros2_ws/src/bedside_voice)의 것과 voice.yaml 값을 쓴다.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PYTHON = REPO / "venvs/bedside/bin/python"
MIN_SPEECH_S = 0.15        # voice.yaml(0.25)보다 짧게: "네" 한 마디. 임시값


class Ear:
    """ok: 마이크와 인식기가 살아 있는지. on_text(글, 확신도, 크기, 말을 시작한 때 monotonic)."""

    def __init__(self, on_text, python=PYTHON):
        self.on_text, self.seen, self.why = on_text, 0.0, "음성 인식을 준비하는 중이에요"
        self.p = None
        if not Path(python).exists():
            self.why = f"음성 인식 환경이 없어요 ({python})"
            return
        self.p = subprocess.Popen([str(python), "-u", __file__], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                  env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        threading.Thread(target=self._read, daemon=True).start()

    @property
    def ok(self) -> bool:
        return time.monotonic() - self.seen < 2.0

    def _read(self):
        for line in self.p.stdout:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("alive"):
                self.seen, self.why = time.monotonic(), ""
            elif "why" in d:
                self.seen, self.why = 0.0, d["why"]
            elif d.get("text"):
                self.on_text(d["text"], d["conf"], d["rms"], d["t0"])
        self.seen, self.why = 0.0, self.why or "음성 인식이 꺼졌어요. 웹을 다시 켜 주세요"


def settings() -> dict:
    import yaml
    v = yaml.safe_load((REPO / "ros2_ws/src/bedside_voice/config/voice.yaml").read_text(encoding="utf-8"))
    v["vad"]["min_speech_s"] = MIN_SPEECH_S
    v["stt"]["hotwords"] = ""                  # 물건 이름 힌트는 짧은 대답에 끼어들 수 있어 뺀다
    return v


def child():
    import queue
    import signal

    import numpy as np
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # Ctrl+C는 웹이 받는다. 웹이 꺼지면 parent()가 끈다
    sys.path[:0] = [str(REPO / "ros2_ws/src" / p) for p in ("bedside_voice", "bedside_core")]
    from bedside_voice.mic import MicHealth
    from bedside_voice.stt import WhisperSTT, clean_transcript
    from bedside_voice.vad import CHUNK, SR, Endpointer, SileroVAD
    out = sys.stdout
    sys.stdout = sys.stderr                    # 라이브러리가 찍는 글이 섞이지 않게

    def send(**d):
        print(json.dumps(d, ensure_ascii=False), file=out, flush=True)

    def parent():                              # 웹이 꺼지면 같이 꺼진다
        sys.stdin.read()
        os._exit(0)
    threading.Thread(target=parent, daemon=True).start()
    v = settings()
    stt, cut = WhisperSTT(v["stt"]), Endpointer(SileroVAD(), v["vad"])
    health = MicHealth(v["mic"]["stale_s"], v["mic"]["zero_s"], v["mic"]["floor"])
    chunks, talks = queue.Queue(), queue.Queue()

    def write():
        while True:
            audio, t0 = talks.get()
            text, conf = stt(audio)
            text = clean_transcript(text, 1, v["stt"]["hallucinations"])
            if text:
                send(text=text, conf=round(conf, 2), rms=float(np.sqrt(np.mean(audio * audio))), t0=t0)
    threading.Thread(target=write, daemon=True).start()
    import sounddevice as sd
    last = 0.0
    try:
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=CHUNK,
                            callback=lambda d, *_: chunks.put((d[:, 0].copy(), time.monotonic()))):
            while True:
                try:
                    c, t = chunks.get(timeout=1.0)
                except queue.Empty:
                    send(why="마이크 소리가 끊겼어요")
                    continue
                health.feed(c, t)
                audio = cut.feed(c)
                if audio is not None:
                    talks.put((audio, t - len(audio) / SR + v["vad"]["pad_s"]))      # 앞에 붙인 여유는 뺀다
                if t - last > 0.5:
                    last = t
                    send(alive=True) if health.ok(t) else send(why="마이크에서 소리가 안 들어와요 (음소거인지 봐 주세요)")
    except Exception as e:
        send(why=f"마이크를 못 열었어요 ({type(e).__name__})")


if __name__ == "__main__":
    child()
