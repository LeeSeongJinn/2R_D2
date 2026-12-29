"""지금 환자. 화면(backend)이 고르고, 음성·manager·robot이 매번 다시 읽는다. 목소리와 환자 카드가 이 하나로 같이 바뀐다.

아무도 고르지 않았으면(파일 없음) 전과 같다: 등록한 누구의 목소리든 받고, 카드는 설정값을 쓴다.
파일이 깨졌거나 모르는 환자면 None이다. 카드가 없는 것으로 보아 전달을 거부하고, 음성 명령도 받지 않는다.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from ..config import config_path, load_config


class Who:
    def __init__(self, path, people: list):
        """people: [{id, name}]. name은 목소리를 등록한 이름과 같다 (tools/voice_id/enroll.py --name)."""
        self.path, self.names = Path(path), {p["id"]: p["name"] for p in people}

    def id(self, default: str = "") -> Optional[str]:
        """고른 환자. 아무도 안 골랐으면 default, 알 수 없으면 None."""
        try:
            got = json.loads(self.path.read_text(encoding="utf-8"))["id"]
        except FileNotFoundError:
            return default
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return got if isinstance(got, str) and got in self.names else None

    def name(self) -> Optional[str]:
        """고른 환자의 이름. 아무도 안 골랐으면 "", 알 수 없으면 None."""
        return self.names.get(got, "") if (got := self.id()) is not None else None

    def choose(self, patient_id: str) -> None:
        if patient_id not in self.names:
            raise KeyError(patient_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")               # 읽는 쪽이 반쯤 쓴 것을 보지 않게 바꿔 끼운다
        tmp.write_text(json.dumps({"id": patient_id}), encoding="utf-8")
        os.replace(tmp, self.path)


def make_who(cfg: dict, root) -> Optional[Who]:
    return Who(Path(root) / cfg["files"]["who"], cfg["patients"]) if cfg.get("patients") else None


def open_who(root, mock: bool) -> Optional[Who]:
    """설정을 따로 읽지 않는 프로그램(음성)용."""
    return make_who(load_config(config_path(root, "common.yaml"), config_path(root, "mock.yaml" if mock else "real.yaml")), root)
