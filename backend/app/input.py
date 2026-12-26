"""환자 화면에서 누른 것을 '말'(Utterance)이나 정지로 바꾸는 규칙. ROS를 모른다.

로봇에 직접 명령하지 않는다: manager의 확인과 안전 판단을 그대로 거친다. "멈춤"만 정지(Emergency STOP)로 보낸다.
모의 전용: 입력을 켜면 backend 전체를 도메인 77, 이 PC 안으로 고정한다 (실제 로봇에서는 누르기만으로 팔이 움직일 수 있어 아직 열지 않는다).
"""
from __future__ import annotations

FIXED = {"yes": "응", "no": "아니", "nurse": "간호사 불러"}


def phrase(pick, items: dict) -> str:
    """화면이 고른 것 → 말. 정해 둔 것 밖이면 ""."""
    if not isinstance(pick, str):
        return ""
    if pick in FIXED:
        return FIXED[pick]
    return f"{items[pick][0]} 줘" if pick in items else ""


def same_page(origin_header, content_type, origin: str) -> bool:
    """다른 웹 페이지가 몰래 보내지 못하게: 우리 화면의 Origin과 JSON만 받는다."""
    return origin_header == origin and (content_type or "").split(";")[0].strip() == "application/json"


def deliver(pick, items: dict, send, stop) -> int:
    """고른 것을 보낸다. 돌려주는 값은 HTTP 상태 코드."""
    if pick == "stop":                  # 정지는 말로 바꾸지 않고 robot에 바로 (manager를 거치지 않는다)
        stop()
        return 200
    text = phrase(pick, items)
    if not text:
        return 400
    send(text)
    return 200


def pin_mock_env(env) -> None:
    env["ROS_DOMAIN_ID"] = "77"
    env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
