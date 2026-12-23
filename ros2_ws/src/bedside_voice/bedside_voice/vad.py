"""말 구간 자르기 (silero-vad, MIT. models/LICENSE). legacy/leash_arm/hw/listen.py에서 옮김."""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Callable, Optional

import numpy as np

WEIGHTS = Path(__file__).resolve().parent / "models" / "silero_vad_16k.safetensors"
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
