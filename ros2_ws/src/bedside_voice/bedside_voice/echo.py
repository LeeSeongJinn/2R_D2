"""스피커로 나간 소리(로봇의 안내)를 지운 마이크 소리를 듣는다 (PipeWire echo-cancel). 소리는 저장하지 않는다.

이것이 없거나 죽으면 voice_node가 원래 마이크로 듣는다. "멈춰"를 듣는 길은 끊기지 않는다."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np

from .vad import CHUNK, SR

NAME = "leash_mic"                                    # echo.conf의 node.name
TIED = ["setpriv", "--pdeathsig", "TERM"]             # 음성 노드가 죽으면 같이 꺼진다
QUIET = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}


def ready() -> bool:
    """지운 마이크가 생겼는지. 없는데 이름으로 녹음하면 PipeWire가 말없이 원래 마이크로 잇는다."""
    out = subprocess.run(["pw-cli", "ls", "Node"], capture_output=True, text=True, timeout=3).stdout
    return f'"{NAME}"' in out


def once(conf, on_chunk, is_ready=ready, make=None, record=None, wait_s: float = 5.0) -> str:
    """한 번 켜서 끊길 때까지 듣는다. 돌려주는 것: 끊긴 이유."""
    make = make or [*TIED, "pipewire", "-c", str(Path(conf).resolve())]      # 전체 경로가 아니면 pipewire는 자기 설정 폴더에서 찾는다
    record = record or [*TIED, "pw-record", "--target", NAME, "--rate", str(SR), "--channels", "1", "--format", "f32", "--latency", "32ms", "-"]
    with subprocess.Popen(make, **QUIET) as maker:
        try:
            end = time.monotonic() + wait_s
            while not is_ready():
                if maker.poll() is not None or time.monotonic() > end:
                    return "켜지지 않음"
                time.sleep(0.2)
            with subprocess.Popen(record, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as p:
                try:
                    while maker.poll() is None and len(raw := p.stdout.read(CHUNK * 4)) == CHUNK * 4:
                        on_chunk(np.frombuffer(raw, np.float32))
                finally:
                    p.terminate()
            return "끊김"
        finally:
            maker.terminate()


def listen(conf, on_chunk, warn, retry_s: float = 5.0, **kw) -> None:
    """끝나지 않는다. 끊기면 한 번 알리고 계속 다시 켠다."""
    warned = False
    while True:
        try:
            why = once(conf, on_chunk, **kw)
        except (OSError, subprocess.SubprocessError) as e:
            why = str(e)
        if not warned:
            warn(f"로봇 목소리를 지우지 못해 원래 마이크로 듣습니다: {why}")
            warned = True
        time.sleep(retry_s)
