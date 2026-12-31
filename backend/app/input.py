"""환자 화면에서 누른 것을 '말'(Utterance)이나 정지로 바꾸는 규칙. ROS를 모른다.

로봇에 직접 명령하지 않는다: manager의 확인과 안전 판단을 그대로 거친다. "멈춤"만 정지(Emergency STOP)로 보낸다.
켜는 방법은 둘이다 (main.py):
  --input            모의 전용. backend 전체를 도메인 77, 이 PC 안으로 고정하고 모두 누를 수 있다.
  --touch safe|all   실제 로봇 (2026-12-26 사용자 요청). safe는 팔을 출발시키지 못하는 것(취소, 아니오, 멈춤)만.
                     all은 물건과 "예"까지다. 화면에 로그인이 없어 주소에 닿는 누구나 팔을 출발시킬 수 있다.
"""
from __future__ import annotations


FIXED = {"yes": "응", "no": "아니", "cancel": "취소", "full": "다 먹었어"}      # full: 입 앞에서 기다릴 때 그만 먹기. 과자를 접시에 도로 둔다
EYE_JOBS = {"snack": "feed", "power_strip": "plug"}     # 책상 카메라가 본 것 → 그것을 보면 시작하는 일. 그 칸이 있는 화면에서만 (2026-12-30 사용자: 말로 되는 것은 눈으로도). 충전기를 보면 가져다주기, 멀티탭을 보면 꽂기. 옆 사람의 확인(/answer)은 손으로만
SNACK_SAID = "간식 먹여줘"              # 간식은 가져다주는 것이 아니라 먹여 달라고 말한다
SAFE = ("cancel", "no", "stop", "full")          # 팔을 출발시키지 못하는 것
# 누른 것이 통하는 화면. 여기 없는 것(물건)은 ITEM_SCREENS. 멈춤은 어느 화면에서나
SCREENS = {"yes": ("confirm",), "no": ("confirm",), "cancel": ("busy", "confirm", "choose"), "full": ("eating",)}
ITEM_SCREENS = ("idle", "done", "choose")


def allowed(level: str, items: dict) -> list:
    """이 화면에서 누를 수 있게 켠 것. level: "" (보기만) | safe | all."""
    return [] if not level else list(SAFE) if level == "safe" else [*SAFE, "yes", *items]


def eyes_level(level: str, pick, items: dict, by_eyes: bool, eye_pick: bool) -> str:
    """받을 범위. 눈으로 고른 물건을 받기로 했으면 (--eyes), 누르기가 safe여도 그 물건만은 받는다. "예"는 열지 않는다."""
    return "all" if by_eyes and eye_pick and isinstance(pick, str) and pick in items else level


def eyes_pick(mock_input: bool, touch: str, gaze: dict) -> bool:
    """눈으로 고른 물건과 "예"를 받을까. 아니면 연습이다 (화면에서 고르는 것만 보인다).
    실제 로봇에서는 얼마나 맞는지 재서 통과한 뒤 backend.yaml의 gaze.enabled를 켜야 한다."""
    return mock_input or touch == "all" and bool(gaze.get("enabled"))


def item_of(box: dict, labels: dict, items: dict) -> str:
    """책상 카메라가 찾은 물건 → 물건 id. labels: 모델 이름 → id (perception.yaml). 우리가 주는 물건이 아니면 "".
    items: 누를 수 있는 것 전부 (State.picks)."""
    if box["name"] in EYE_JOBS:
        return EYE_JOBS[box["name"]] if EYE_JOBS[box["name"]] in items else ""
    found = labels.get(box["name"], "")
    if found in items:
        return found
    return next((i for i, names in items.items() if box["label"] in names), "")


def named(gaze: dict, labels: dict, items: dict, names: dict) -> dict:
    """시선 한 줄에 물건 id와 화면 이름을 붙인다. target도 id로 바꾼다 (모르는 물건을 보고 있으면 None)."""
    boxes = [{**b, "id": (i := item_of(b, labels, items)), "name": names.get(i) or b["label"]} for b in gaze["boxes"]]
    target = next((b["id"] for b in boxes if b["n"] == gaze["target"]), "")
    return {**gaze, "boxes": boxes, "target": target or None}


def phrase(pick, items: dict) -> str:
    """화면이 고른 것 → 말. 정해 둔 것 밖이면 ""."""
    if not isinstance(pick, str):
        return ""
    if pick in FIXED:
        return FIXED[pick]
    if pick in ("snack", "feed") and pick in items:
        return SNACK_SAID
    return f"{items[pick][0]} 줘" if pick in items else ""


def own_origins(host: str, port: int) -> tuple:
    """우리 화면의 주소들. 이 PC 안에서만 열었으면 localhost로 열어도 같은 화면이다 (2026-12-29: localhost로 연 화면의 고르기와 [멈춤]이 모두 거절됐다)."""
    return tuple(f"http://{h}:{port}" for h in ((host, "localhost") if host == "127.0.0.1" else (host,)))


def same_page(origin_header, content_type, origins: tuple) -> bool:
    """다른 웹 페이지가 몰래 보내지 못하게: 우리 화면의 Origin과 JSON만 받는다."""
    return origin_header in origins and (content_type or "").split(";")[0].strip() == "application/json"


def deliver(pick, items: dict, send, stop, screen: str | None = None, level: str = "all", item: str = "", on=None) -> int:
    """고른 것을 보낸다. 돌려주는 값은 HTTP 상태 코드.
    screen, item: 지금 화면과 묻고 있는 물건. on: 누른 사람의 화면에 보였던 물건 ("예"는 같아야 한다). screen이 None이면 화면을 보지 않는다."""
    if isinstance(pick, str) and (pick in FIXED or pick in items or pick == "stop"):
        if pick not in allowed(level, items):
            return 403
        fits = SCREENS.get(pick, ITEM_SCREENS if pick in items else None)
        if screen is not None and (fits is not None and screen not in fits or pick == "yes" and on != item):
            return 409
    if pick == "stop":                  # 정지는 말로 바꾸지 않고 robot에 바로 (manager를 거치지 않는다)
        stop()
        return 200
    text = phrase(pick, items)
    if not text:
        return 400
    send(text)
    return 200


def answer_text(data: dict, ask: dict | None) -> str:
    """옆 사람 확인에 누른 것 → 통합 프로그램에 보낼 글. 지금 묻고 있는 질문의 답이 아니면 ""."""
    n, ok = data.get("id"), data.get("ok")
    if ask is None or type(n) is not int or n != ask["id"] or not isinstance(ok, bool):
        return ""
    return f"{'확인' if ok else '아니오'} {n}"


def pin_mock_env(env) -> None:
    env["ROS_DOMAIN_ID"] = "77"
    env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
