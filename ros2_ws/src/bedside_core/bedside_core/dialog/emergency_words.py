"""정지어·긴급어 판정. LLM을 거치지 않는다. 헷갈리면 멈추는 쪽으로 본다("안 아파"도 긴급)."""
from __future__ import annotations

import re
from typing import Optional

STOP, EMERGENCY = "STOP", "EMERGENCY"
# 긴급어는 legacy/config/patient.yaml에서 가져옴
EMERGENCY_WORDS = ("아파", "아프", "아퍼", "숨차", "숨이차", "숨막", "숨이막", "숨을못", "숨못",
                   "숨쉬기힘", "숨이안", "가슴이답답", "살려",
                   # 2026-12-25에 더함: 자주 쓰는데 빠져 있던 말
                   "숨쉬기가힘", "숨쉬기도힘", "숨쉬는게힘", "숨이가빠", "숨가빠", "호흡", "가슴이조", "가슴이뻐근", "끼었", "꼈어", "꼈다", "손껴", "손이껴", "다쳤", "다친거같",
                   "다친것같", "쓰러질", "쓰러졌", "응급", "비상")
CRY = re.compile(r"(?:^|[\s,.!?~])(?:아야+|아+악+|악+|피가? ?나[^ ]*)(?=$|[\s,.!?~])")      # "받아야"에 걸리지 않게 따로 떨어진 것만
STOP_WORDS = ("멈춰", "멈추", "멈쳐", "멈처", "멈췄", "멈춤", "정지", "그만", "스톱", "스탑", "스토프", "움직이지마", "오지마", "위험해", "위험하")
# 평소 대답에도 쓰는 말이라 로봇이 움직이는 중에만 정지로 본다
MOVING_STOP_WORDS = ("잠깐", "잠시만", "기다려", "하지마", "안돼", "안되", "비켜", "저리가", "부딪", "조심", "무서")
IGNORE = ("아파트",)
_AS_MUCH = re.compile(r"그만큼|그만한(?!다|대)")      # "그만"이 들어 있지만 정지어가 아닌 말 (2026-12-31). "이제 그만한다"는 정지어다
# 정지할 일은 아니지만 사람의 도움이 필요해 보이는 말 → 간호사 호출. "아니"가 섞여도 부르는 쪽으로 본다
HELP_WORDS = ("어지러", "어지럽", "토할", "토나", "도와", "불편", "구역질", "메스꺼", "울렁", "속이안좋", "선생님불러", "사람불러", "사람좀불러", "누구없", "누가좀", "넘어졌", "넘어질", "떨어질것같")


def compact(text: Optional[str]) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", (text or "").lower())


def classify(text: Optional[str], moving: bool = False) -> Optional[str]:
    """moving: 로봇이 움직이는 중. "잠깐만"·"안 돼"도 정지로 본다."""
    t = compact(text)
    for w in IGNORE:
        t = t.replace(w, "")
    if any(w in t for w in EMERGENCY_WORDS) or CRY.search(text or ""):
        return EMERGENCY
    return STOP if stops(t, moving) else None


def stops(text: Optional[str], moving: bool = False) -> bool:
    """정지어가 있는지. 긴급어는 보지 않는다."""
    t = _AS_MUCH.sub(" ", compact(text))
    return any(w in t for w in STOP_WORDS + (MOVING_STOP_WORDS if moving else ()))


_STOP_ONCE = re.compile("|".join(STOP_WORDS))


def stop_count(text: Optional[str]) -> int:
    """늘 정지로 보는 말이 몇 번 나오는지. "멈춰 멈춰"는 2."""
    return len(_STOP_ONCE.findall(_AS_MUCH.sub(" ", compact(text))))


def wants_help(text: Optional[str]) -> bool:
    return any(w in compact(text) for w in HELP_WORDS)


# 간호사를 불러 달라는 말. 글자 변환이 "강호사"·"깐호사"처럼 적기도 한다 (2026-12-25 실제 기록).
# 로봇이 하는 말("간호사를 부를게요")은 걸리지 않게 "부를"은 넣지 않는다
_NURSE = re.compile(r"(간호|강호|깐호|간오)(사|원).{0,3}(불러|부르|불르|호출)")


def calls_nurse(text: Optional[str]) -> bool:
    return _NURSE.search(compact(text)) is not None
