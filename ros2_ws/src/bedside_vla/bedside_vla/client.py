"""모델 프로그램에 사진과 로봇 상태를 보내고 앞으로의 관절 길을 받는다. 로봇에 명령하지 않는다.

밖에서는 rad, m, 모델과는 도와 폭 비율(0~1)로 주고받는다 (모델이 그렇게 배웠다).
"""
from __future__ import annotations

import socket
import time

import numpy as np

from . import wire

WIDTH_MAX = 0.1          # 학습 때 폭을 나눈 값 (m). tools/config/act.yaml의 width_max_mm과 같아야 한다


class PolicyError(RuntimeError):
    pass


def pick_model(cfg: dict) -> dict:
    """act.yaml에서 휴지를 뽑는 모델 설정: 함께 쓰는 값(model)에 smolvla의 이름, 파일, 할 일 글을 더한다."""
    return {**cfg["model"], **cfg["smolvla"]}


def model_for(cfg: dict, thing: str, task: str) -> dict:
    """물건 하나를 시킬 SmolVLA 설정. 배우지 않은 물건이면 PolicyError: 모델은 모르는 말에도 그럴듯한 길을 답한다."""
    m = pick_model(cfg)
    if thing not in m.get("knows", []):
        raise PolicyError(f"{m['name']} v{m['version']}은 {thing}을 배우지 않았습니다 (배운 것: {', '.join(m.get('knows', [])) or '없음'})")
    return {**m, "task": task}


class PolicyClient:
    def __init__(self, m: dict):
        self.m, self.n = m, 0
        try:
            self.sock = socket.create_connection((m["host"], m["port"]), timeout=m["timeout_s"])
            wire.send(self.sock, {"hello": 1})
            head, _ = wire.recv(self.sock)
        except (OSError, ValueError) as e:
            raise PolicyError(f"모델 프로그램에 연결할 수 없습니다: {e}") from e
        if head.get("sha256") != m["sha256"]:
            self.close()
            raise PolicyError("켜져 있는 모델이 설정의 모델과 다릅니다")

    def ask(self, image_bgr: np.ndarray, joints, width: float, spot=None) -> tuple:
        """(관절 길 [n, 6] rad, 그리퍼 열기 값 [n]). 늦거나 이상하면 PolicyError. 그 뒤로는 이 연결을 쓰지 않는다.
        spot: 물건 표시 사진 (회색 한 장). 그것을 배운 모델(act.yaml mix의 spots)만."""
        self.n += 1
        try:
            end = time.monotonic() + self.m["timeout_s"]
            self.sock.settimeout(self.m["timeout_s"])
            state = [*np.degrees(joints).tolist(), min(float(width) / WIDTH_MAX, 1.0), *self.m.get("toward", ())]      # toward: 손끝에서 물건까지 (자리를 배운 모델만)
            wire.send(self.sock, {"n": self.n, "shape": list(image_bgr.shape), "state": state, "task": self.m.get("task", ""), "spot": spot is not None},
                      np.ascontiguousarray(image_bgr).tobytes() + (b"" if spot is None else np.ascontiguousarray(spot).tobytes()))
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
        return np.radians(a[:, :6]), a[:, 6]

    def close(self) -> None:
        self.sock.close()
