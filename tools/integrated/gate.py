"""게이트 1 (명령 검문): 해로운 말이면 거절한다. 규칙과 값은 새 구조의 대화와 같다 (bedside_core/safety/command.py, common.yaml command_screen).

이 PC의 규칙만 본다. LLM 점수는 쓰지 않는다: 여기서는 LLM을 저장과 되돌리기에만 쓴다 (2026-12-29 사용자 결정). "멈춰"와 "아파"는 여기를 거치지 않는다.
"""
from __future__ import annotations

from pathlib import Path

import yaml
from bedside_core.safety import command

RULES = yaml.safe_load((Path(__file__).resolve().parents[2] / "ros2_ws/src/bedside_bringup/config/common.yaml").read_text(encoding="utf-8"))["command_screen"]


def harmful(text: str) -> str:
    """거절할 때 할 말. 괜찮으면 ""."""
    return command.screen(text, RULES)
