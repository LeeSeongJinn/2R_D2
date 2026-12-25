"""정지어·긴급어 판정. LLM을 거치지 않는다. 헷갈리면 멈추는 쪽으로 본다("안 아파"도 긴급)."""
from __future__ import annotations

import re
from typing import Optional

STOP, EMERGENCY = "STOP", "EMERGENCY"
# 긴급어는 legacy/config/patient.yaml에서 가져옴
EMERGENCY_WORDS = ("아파", "아프", "아퍼", "숨차", "숨이차", "숨막", "숨이막", "숨을못", "숨못",
                   "숨쉬기힘", "숨이안", "가슴이답답", "살려")
STOP_WORDS = ("멈춰", "멈추", "멈쳐", "정지", "그만", "스톱", "스탑")
IGNORE = ("아파트",)
# 정지할 일은 아니지만 사람의 도움이 필요해 보이는 말 → 간호사 호출. "아니"가 섞여도 부르는 쪽으로 본다
HELP_WORDS = ("어지러", "어지럽", "토할", "토나", "도와", "불편")


def compact(text: Optional[str]) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", (text or "").lower())


def classify(text: Optional[str]) -> Optional[str]:
    t = compact(text)
    for w in IGNORE:
        t = t.replace(w, "")
    if any(w in t for w in EMERGENCY_WORDS):
        return EMERGENCY
    return STOP if any(w in t for w in STOP_WORDS) else None


def wants_help(text: Optional[str]) -> bool:
    return any(w in compact(text) for w in HELP_WORDS)


# 간호사를 불러 달라는 말. 글자 변환이 "강호사"·"깐호사"처럼 적기도 한다 (2026-12-25 실제 기록).
# 로봇이 하는 말("간호사를 부를게요")은 걸리지 않게 "부를"은 넣지 않는다
_NURSE = re.compile(r"(간호|강호|깐호|간오)(사|원).{0,3}(불러|부르|불르|호출)")


def calls_nurse(text: Optional[str]) -> bool:
    return _NURSE.search(compact(text)) is not None
