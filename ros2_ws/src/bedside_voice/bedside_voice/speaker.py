"""이 노트북 스피커로 나가는 소리를 듣는다 (PipeWire). 마이크로 되돌아온 그 소리를 사람 말로 받지 않으려고 쓴다. 소리는 저장하지 않는다."""
from __future__ import annotations

import re
import subprocess
import time

import numpy as np

from .vad import CHUNK, SR

# 기본 스피커를 따라간다. 재생하는 것이 없으면 아무것도 오지 않는다 (확인함: 2026-12-26). setpriv: 음성 노드가 죽으면 같이 꺼진다
RECORD = ["setpriv", "--pdeathsig", "TERM", "pw-record", "-P", "{ stream.capture.sink=true node.passive=true }",
          "--rate", str(SR), "--channels", "1", "--format", "f32", "--latency", "32ms", "-"]


def audible(volume: str) -> bool:
    """wpctl get-volume의 출력. 음소거나 음량 0이면 False. 읽지 못했으면 True."""
    found = re.search(r"Volume:\s*([0-9.]+)", volume)
    return not found or "[MUTED]" not in volume and float(found.group(1)) > 0


class Sink:
    """기본 스피커가 소리를 내는 상태인지. pw-record로 읽는 소리는 음량·음소거를 거치기 전의 것이라 따로 묻는다."""

    def __init__(self, every_s: float = 1.0):
        self.every_s, self.at, self.on = every_s, float("-inf"), True

    def __call__(self) -> bool:
        if time.monotonic() - self.at >= self.every_s:
            try:
                self.on = audible(subprocess.run(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"], capture_output=True, text=True, timeout=1).stdout)
            except (OSError, subprocess.SubprocessError):
                self.on = True
            self.at = time.monotonic()
        return self.on


def listen(on_chunk, warn, command=RECORD, retry_s: float = 5.0, can_hear=lambda: True) -> None:
    """끝나지 않는다. 끊기면 한 번 알리고 계속 다시 잇는다. 못 듣는 동안에는 노트북 소리를 가리지 못할 뿐, 마이크는 그대로 듣는다."""
    warned = False
    while True:
        why = "끊김"
        try:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as p:
                while len(raw := p.stdout.read(CHUNK * 4)) == CHUNK * 4:
                    if can_hear():
                        on_chunk(np.frombuffer(raw, np.float32))
        except OSError as e:
            why = str(e)
        if not warned:
            warn(f"스피커 소리를 읽지 못해 노트북에서 나는 소리를 가려내지 못합니다: {why}")
            warned = True
        time.sleep(retry_s)
