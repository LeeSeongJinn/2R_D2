"""호출어 ("귀요미"). 부른 뒤 잠깐, 그리고 로봇이 물어본 뒤 잠깐만 말을 명령으로 받는다. 옆 사람 대화로 로봇이 움직이지 않게 한다.

정지어·긴급어·도와달라는 말은 호출어 없이도 늘 받는다 (voice_node.py가 이 검사보다 먼저 가른다).
engine: text = 글자로 바꾼 말의 맨 앞에서 이름을 찾는다. porcupine = 소리에서 바로 찾는다 (Picovoice 키와 만든 호출어 파일이 있어야 한다).
"""
from __future__ import annotations

import os

import numpy as np

from bedside_core.dialog.emergency_words import compact


class Gate:
    def __init__(self, cfg: dict):
        self.on = cfg["engine"] != "off"
        self.names = sorted((compact(n) for n in cfg["names"]), key=len, reverse=True)
        self.open_s, self.answer_s, self.until = cfg["open_s"], cfg["answer_s"], float("-inf")

    def wake(self, now: float) -> None:
        self.until = max(self.until, now + self.open_s)

    def asked(self, now: float) -> None:
        """로봇이 말을 마쳤다. 대답할 때는 이름을 부르지 않아도 된다."""
        self.until = max(self.until, now + self.answer_s)

    def close(self) -> None:
        """한 마디를 받았다. 다음 말은 다시 불러야 한다."""
        self.until = float("-inf")

    def take(self, text: str, began: float, now: float) -> str | None:
        """받을 말. None이면 부르지 않은 말, ""이면 이름만 불렀다. began: 말을 시작한 시각 (글자로 바꾸는 시간은 빼고 잰다)."""
        if not self.on:
            return text
        rest = self._after_name(text)
        if rest is not None:
            self.wake(now)
            return rest
        return text if began <= self.until else None

    def _after_name(self, text: str) -> str | None:
        got = compact(text)
        for n in self.names:
            if got.startswith(n):
                for i in range(len(text) + 1):              # 이름이 끝나는 자리까지 원래 글에서 잘라 낸다 (띄어쓰기는 상관없다)
                    if compact(text[:i]) == n:
                        return text[i:].strip(" ,.!?~")
        return None


class Porcupine:
    """소리 512개 → 호출어가 들렸는지. 키는 .env의 PICOVOICE_ACCESS_KEY."""

    def __init__(self, cfg: dict):
        import pvporcupine
        key = os.environ.get("PICOVOICE_ACCESS_KEY", "")
        if not key:
            raise RuntimeError(".env에 PICOVOICE_ACCESS_KEY가 없습니다")
        self.p = pvporcupine.create(access_key=key, keyword_paths=[cfg["keyword_file"]], model_path=cfg["model_file"], sensitivities=[cfg["sensitivity"]])

    def __call__(self, chunk: np.ndarray) -> bool:
        return self.p.process((np.clip(chunk, -1, 1) * 32767).astype(np.int16)) >= 0


def make_detector(cfg: dict, warn=print):
    """porcupine을 쓸 수 없으면 이유를 알리고 글자로 찾는 방법만 쓴다 (글자로 찾기는 늘 같이 한다)."""
    if cfg["engine"] != "porcupine":
        return None
    try:
        return Porcupine(cfg)
    except Exception as e:
        warn(f"호출어를 소리로 찾지 못해 글자로만 찾습니다: {e}")
        return None
