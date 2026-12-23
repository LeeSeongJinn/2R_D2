"""Enter 없이 듣기: 말이 시작되면 녹음하고 조용해지면 끝낸다. 로봇은 움직이지 않는다.

silero-vad (MIT, third_party/silero_vad/LICENSE)를 고쳐 쓴다. 원본: bedside_robot_paper_code.zip의 04_소리/silero-vad
  SileroVAD  ← tinygrad_model.py의 TinySileroVAD를 PyTorch로 옮김 (가중치는 원본 그대로)
  Endpointer ← utils_vad.py의 VADIterator. 바꾼 것: 위치 대신 말 앞부분까지 붙인 소리를 돌려주고, 짧은 소리는 버리고, 최대 길이에서 끊는다
"""
from __future__ import annotations

import json
import queue
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional

import numpy as np

WEIGHTS = Path(__file__).resolve().parents[2] / "third_party" / "silero_vad" / "silero_vad_16k.safetensors"
CHUNK, CONTEXT, SR = 512, 64, 16000


def read_safetensors(path) -> dict:
    raw = Path(path).read_bytes()
    n = int.from_bytes(raw[:8], "little")
    out = {}
    for k, v in json.loads(raw[8:8 + n]).items():
        if k != "__metadata__":
            if v["dtype"] != "F32":
                raise ValueError(f"{k}: {v['dtype']}는 읽지 못합니다")
            a, b = v["data_offsets"]
            out[k] = np.frombuffer(raw[8 + n + a:8 + n + b], np.float32).reshape(v["shape"]).copy()
    return out


class SileroVAD:
    """소리 512개(32ms) → 사람 말일 확률."""

    def __init__(self, path=WEIGHTS):
        import torch
        from torch import nn
        self.torch = torch
        self.net = nn.ModuleDict({
            "stft_conv": nn.Conv1d(1, 258, 256, stride=128, bias=False),
            "conv1": nn.Conv1d(129, 128, 3, padding=1), "conv2": nn.Conv1d(128, 64, 3, stride=2, padding=1),
            "conv3": nn.Conv1d(64, 64, 3, stride=2, padding=1), "conv4": nn.Conv1d(64, 128, 3, padding=1),
            "lstm_cell": nn.LSTMCell(128, 128), "final_conv": nn.Conv1d(128, 1, 1)}).eval()
        self.net.load_state_dict({k: torch.from_numpy(v) for k, v in read_safetensors(path).items()})
        self.reset()

    def reset(self) -> None:
        self.state, self.context = None, np.zeros(CONTEXT, np.float32)

    def __call__(self, chunk: np.ndarray) -> float:
        t, m = self.torch, self.net
        x = np.concatenate([self.context, chunk]).astype(np.float32)
        self.context = x[-CONTEXT:]
        with t.no_grad():
            y = m["stft_conv"](t.nn.functional.pad(t.from_numpy(x)[None, None], (0, 64), "reflect"))
            y = (y[:, :129] ** 2 + y[:, 129:] ** 2).sqrt()
            for k in ("conv1", "conv2", "conv3", "conv4"):
                y = m[k](y).relu()
            self.state = m["lstm_cell"](y.squeeze(-1), self.state)
            return float(m["final_conv"](self.state[0].unsqueeze(-1).relu()).sigmoid().mean())


class Endpointer:
    """소리 조각을 차례로 넣으면, 말 한마디가 끝났을 때 그 소리를 돌려준다."""

    def __init__(self, prob: Callable[[np.ndarray], float], v: dict):
        self.prob, self.v = prob, v
        self.pre: deque = deque(maxlen=max(1, round(v["pad_s"] * SR / CHUNK)))
        self.buf: Optional[list] = None
        self.voiced = self.quiet = 0

    def feed(self, chunk: np.ndarray) -> Optional[np.ndarray]:
        p, s = self.prob(chunk), CHUNK / SR
        if self.buf is None:
            if p < self.v["threshold"]:
                self.pre.append(chunk)
                return None
            self.buf, self.voiced, self.quiet = list(self.pre), 0, 0
        self.buf.append(chunk)
        if p >= self.v["threshold"]:
            self.voiced, self.quiet = self.voiced + 1, 0
        elif p < self.v["threshold"] - 0.15 or self.quiet:
            self.quiet += 1
        if self.quiet * s < self.v["end_silence_s"] and len(self.buf) * s < self.v["max_s"]:
            return None
        audio, ok = np.concatenate(self.buf), self.voiced * s >= self.v["min_speech_s"]
        self.buf = None
        self.pre.clear()
        return audio if ok else None


def listen(vad: SileroVAD, v: dict, warn: Callable[[str], None] = print) -> np.ndarray:
    """말 한마디를 들을 때까지 기다린다. 마이크는 이 함수 안에서만 열려 있다 → 로봇이 움직이는 동안의 소리는 쌓이지 않는다."""
    import sounddevice as sd
    q: queue.Queue = queue.Queue()
    vad.reset()
    ep, t0, heard = Endpointer(vad, v), time.monotonic(), False
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=CHUNK, callback=lambda d, *_: q.put(d[:, 0].copy())):
        while True:
            try:
                c = q.get(timeout=3.0)
            except queue.Empty:
                raise RuntimeError("마이크에서 소리가 오지 않습니다") from None
            if not heard and np.any(c):
                heard = True
            elif not heard and time.monotonic() - t0 > 2.0:
                warn("마이크 소리가 0입니다. 다른 터미널에서 음소거를 푸세요: wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0")
                heard = True
            out = ep.feed(c)
            if out is not None:
                return out


# ───────── 누르고 있는 동안만 듣기 ─────────
class Keys:
    """터미널에서 키를 하나씩 읽는다. with를 벗어나면 터미널 설정을 되돌리고, 쌓인 스페이스를 버린다."""

    def __enter__(self):
        import sys
        import termios
        import tty
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)                             # Ctrl+C는 그대로 동작한다
        termios.tcflush(self.fd, termios.TCIFLUSH)
        return self

    def __exit__(self, *exc):
        import termios
        termios.tcsetattr(self.fd, termios.TCSAFLUSH, self.old)

    def get(self, timeout: Optional[float] = None) -> Optional[str]:
        """누른 키. timeout초 동안 없으면 None."""
        import os
        import select
        if not select.select([self.fd], [], [], timeout)[0]:
            return None
        return os.read(self.fd, 1).decode("latin-1") or "q"          # 입력이 닫히면 끝낸다


def until_release(get: Callable[[float], Optional[str]], v: dict, now: Callable[[], float] = time.monotonic) -> None:
    """터미널은 키를 뗀 것을 알려 주지 않는다. 누르고 있으면 같은 글자가 계속 오므로, 끊기면 뗀 것으로 본다."""
    t0, wait = now(), v["hold_first_s"]                    # 첫 반복은 늦게 온다 (키보드 설정의 delay)
    while now() - t0 < v["max_s"]:
        k = get(wait)
        if k is None:
            return
        if k == " ":
            wait = v["hold_gap_s"]


def hold_to_talk(v: dict, on_start: Callable[[], None] = lambda: None) -> Optional[np.ndarray]:
    """스페이스를 누르고 있는 동안의 소리만 돌려준다. q를 누르면 None."""
    import sounddevice as sd
    chunks: list = []
    on = [False]

    def cb(d, *_):
        if on[0]:
            chunks.append(d[:, 0].copy())
    with Keys() as keys, sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=CHUNK, callback=cb):
        while True:
            k = keys.get()
            if k in ("q", "Q"):
                return None
            if k == " ":
                break
        on[0] = True
        on_start()
        until_release(keys.get, v)
        on[0] = False
    return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
