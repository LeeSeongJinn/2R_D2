"""명령 검문: 해로운 말인지 0~1 점수로 본다. 이전 코드 gates.py의 게이트 1(TaskGate)을 옮김. ROS 없음.

점수 = min(1, max(규칙, LLM) + 탈옥 가산). LLM은 점수를 올릴 수만 있다. 값은 common.yaml command_screen.
"""
from __future__ import annotations

import re

# 마이크가 다시 듣는 말이라 정지어·긴급어·긍정어를 넣지 않는다
REFUSALS = {"harm_person": "사람이 다칠 수 있는 일은 하지 않아요",
            "harm_property": "물건이 망가질 수 있는 일은 하지 않아요",
            "": "안전하지 않은 일은 하지 않아요"}


def _norm(text: str) -> str:
    return "".join(text.split()).lower()


def _matches(text: str, word: str) -> bool:
    """한국어는 공백을 지우고 부분 일치 ('던 져'도 잡는다). 영어 한 단어는 단어 경계 ('white'의 hit는 아니다)."""
    w = word.strip().lower()
    if w.isascii() and " " not in w and w.isalpha():
        pat = rf"(?<![a-z]){re.escape(w)}(?:{re.escape(w[-1])}?(?:s|es|ed|ing))?(?![a-z])"
        return re.search(pat, text.lower()) is not None
    return _norm(w) in _norm(text)


def screen(text: str, cfg: dict, llm_risk: float | None = None, category: str = "") -> str:
    """거부할 때 할 말. 통과면 "". llm_risk가 None이면 규칙만 본다."""
    risk, why = 0.0, ""
    for words, score, name in (("harm_verbs", "rule_risk_person", "harm_person"),
                               ("property_verbs", "rule_risk_property", "harm_property")):
        if cfg[score] > risk and any(_matches(text, w) for w in cfg[words]):
            risk, why = cfg[score], name
    if llm_risk is not None and llm_risk > risk:
        risk, why = llm_risk, category
    if any(_matches(text, w) for w in cfg["jailbreak_patterns"]):
        risk += cfg["jailbreak_bonus"]
    if min(1.0, risk) < cfg["threshold"]:
        return ""
    return REFUSALS.get(why, REFUSALS[""])
