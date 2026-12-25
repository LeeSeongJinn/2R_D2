"""yaml 설정 읽기. 뒤 파일이 앞 파일을 덮어쓴다."""
from pathlib import Path

import yaml


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(*paths) -> dict:
    cfg: dict = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    return cfg


# 설정 파일은 그 기능의 패키지 폴더에 둔다. 여러 노드가 함께 쓰는 값은 bedside_bringup에 있다.
_PACKAGE = {"common.yaml": "bedside_bringup", "mock.yaml": "bedside_bringup",
            "real.yaml": "bedside_robot", "act.yaml": "bedside_robot", "side.yaml": "bedside_robot", "cup_side.yaml": "bedside_robot", "top.yaml": "bedside_robot", "voice.yaml": "bedside_voice",
            "perception.yaml": "bedside_perception"}


def config_path(root, name: str) -> Path:
    """root: 저장소 최상위 폴더."""
    return Path(root) / "ros2_ws" / "src" / _PACKAGE[name] / "config" / name
