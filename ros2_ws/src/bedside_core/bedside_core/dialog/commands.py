"""말을 규칙으로 가르기. LLM에 넘기기 전에 본다. 정지어·긴급어는 emergency_words.py가 이보다 먼저 본다."""
from __future__ import annotations

import re

from .emergency_words import compact

NO = ("아니", "취소", "싫", "됐어", "말고", "안돼", "하지마")
GIVE = "(?:좀)?(?:줘|줘요|주세요|줄래|줄래요|갖다줘|갖다줘요|가져다줘|가져다줘요|갖다주세요|가져다주세요|집어줘|집어주세요|건네줘|건네주세요)"
THAT = re.compile(f"(?:저기|거기|여기)?(?:저거|그거|이거|저것|그것|이것|저걸|그걸|이걸)(?:좀|을|를)?(?:{GIVE})?")
UNDO = ("되돌려", "되돌리", "되돌아", "원래대로", "원위치", "원래자리", "제자리")


def points_at(text: str) -> bool:
    """"저거 줘"처럼 이름 없이 가리켜 달라는 말인가. 문장 전체가 맞을 때만 ("저거 말고", "저거 뭐야"는 아니다)."""
    return THAT.fullmatch(compact(text)) is not None


def wants_undo(text: str) -> bool:
    t = compact(text)
    return any(w in t for w in UNDO) and not any(w in t for w in NO) and "지마" not in t


def asked_item(text: str, items: dict) -> str:
    """"물통 줘"처럼 물건 이름과 달라는 말뿐인 문장이면 그 label. 인터넷이 끊겨 LLM을 못 써도 이만큼은 알아듣는다."""
    t = compact(text)
    for label, item in items.items():
        if any(re.fullmatch(f"(?:저기)?{re.escape(compact(n))}(?:을|를)?{GIVE}", t) for n in item.names):
            return label
    return ""
