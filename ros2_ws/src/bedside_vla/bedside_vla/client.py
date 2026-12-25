"""모델 프로그램에 사진과 로봇 상태를 보내고 앞으로의 관절 길을 받는다. 로봇에 명령하지 않는다.

밖에서는 rad, m, 모델과는 도와 폭 비율(0~1)로 주고받는다 (모델이 그렇게 배웠다).
"""
from __future__ import annotations

import socket
import time

import numpy as np

from bedside_core.safety import joint_path

from . import wire

WIDTH_MAX = 0.1          # 학습 때 폭을 나눈 값 (m). tools/config/act.yaml의 width_max_mm과 같아야 한다

CLOSED = 0.05            # 폭이 이보다 좁으면 닫은 것 (m). 열면 0.100, 티슈를 잡으면 0.001


class PolicyError(RuntimeError):
    pass


def pick_model(cfg: dict, smolvla: bool) -> dict:
    """act.yaml에서 쓸 모델 설정. SmolVLA면 이름, 파일, 할 일 글만 바뀐다."""
    return {**cfg["model"], **cfg["smolvla"]} if smolvla else cfg["model"]


def model_for(cfg: dict, thing: str, task: str) -> dict:
    """물건 하나를 시킬 SmolVLA 설정. 배우지 않은 물건이면 PolicyError: 모델은 모르는 말에도 그럴듯한 길을 답한다."""
    m = pick_model(cfg, True)
    if thing not in m.get("knows", []):
        raise PolicyError(f"{m['name']} v{m['version']}은 {thing}을 배우지 않았습니다 (배운 것: {', '.join(m.get('knows', [])) or '없음'})")
    return {**m, "task": task}


class PolicyClient:
    def __init__(self, m: dict, links=None):
        """m["answer"]가 moves면 손끝 움직임으로 답하는 모델이라, 관절 길로 바꾸는 데 links(act.yaml limits.links)가 필요하다."""
        self.m, self.n, self.links, self.moves = m, 0, links, m.get("answer", "joints") == "moves"
        if self.moves and links is None:
            raise PolicyError("손끝 움직임으로 답하는 모델은 links가 필요합니다")
        try:
            self.sock = socket.create_connection((m["host"], m["port"]), timeout=m["timeout_s"])
            wire.send(self.sock, {"hello": 1})
            head, _ = wire.recv(self.sock)
        except (OSError, ValueError) as e:
            raise PolicyError(f"모델 프로그램에 연결할 수 없습니다: {e}") from e
        if head.get("sha256") != m["sha256"]:
            self.close()
            raise PolicyError("켜져 있는 모델이 설정의 모델과 다릅니다")

    def ask(self, image_bgr: np.ndarray, joints, width: float) -> tuple:
        """(관절 길 [n, 6] rad, 그리퍼 열기 값 [n]). 늦거나 이상하면 PolicyError. 그 뒤로는 이 연결을 쓰지 않는다."""
        self.n += 1
        try:
            end = time.monotonic() + self.m["timeout_s"]
            self.sock.settimeout(self.m["timeout_s"])
            shut = float(width) < CLOSED
            state = [float(shut), float(not shut)] if self.moves else [*np.degrees(joints).tolist(), min(float(width) / WIDTH_MAX, 1.0)]
            wire.send(self.sock, {"n": self.n, "shape": list(image_bgr.shape), "state": state, "task": self.m.get("task", "")}, np.ascontiguousarray(image_bgr).tobytes())
            head, _ = wire.recv(self.sock)
            if time.monotonic() > end:
                raise PolicyError("모델의 답이 늦습니다")
            if head.get("error") or head.get("n") != self.n:
                raise PolicyError(f"모델이 답하지 못했습니다: {head.get('error', '순서가 어긋남')}")
            a = np.asarray(head["action"], float)
        except (OSError, ValueError, KeyError, TypeError) as e:
            self.close()
            raise PolicyError(f"모델의 답을 받지 못했습니다: {e}") from e
        if a.shape != (self.m["chunk"], 7) or not np.isfinite(a).all():
            raise PolicyError(f"모델의 답 모양이 이상합니다: {a.shape}")
        if self.moves:
            return joint_path.follow(joints, a[:, :6], self.links), a[:, 6]
        return np.radians(a[:, :6]), a[:, 6]

    def close(self) -> None:
        self.sock.close()
