"""말을 규칙으로 가르기. LLM에 넘기기 전에 본다. 정지어·긴급어는 emergency_words.py가 이보다 먼저 본다."""
from __future__ import annotations

import re

from .emergency_words import compact

NO = ("아니", "취소", "싫", "됐어", "말고", "안돼", "하지마")
GIVE = "(?:좀)?(?:줘|줘요|주세요|줄래|줄래요|갖다줘|갖다줘요|가져다줘|가져다줘요|갖다주세요|가져다주세요|갖다줄래|갖다줄래요|가져다줄래|가져다줄래요|갖다줄수있어|가져다줄수있어|줄수있어|줄수있어요|줘봐|줘봐요|달라고|가지고와|가지고와줘|가지고와주세요|가져와|가져와줘|가져와주세요|집어줘|집어주세요|건네줘|건네주세요)"
FEED = "(?:좀)?(?:먹여줘|먹여줘요|먹여주세요|먹여줄래|먹여줄래요|먹여줄수있어|먹을래|먹고싶어)"      # 음식에만
THAT = re.compile(f"(?:저기|거기|여기)?(?:저거|그거|이거|저것|그것|이것|저걸|그걸|이걸|있는거|있는것|있는걸)(?:좀|을|를)?(?:{GIVE})?")
CLOSER = ("(?:좀)?(?:더)?(?:가까이|가까운데로?|가까운곳으?로?|이쪽으로|이리로?|내쪽으로|제쪽으로|여기로|내옆에|제옆에|내옆으로|제옆으로)(?:좀)?(?:더)?"
          "(?:놔줘|놔줘요|놔주세요|놓아줘|놓아주세요|옮겨줘|옮겨줘요|옮겨주세요|밀어줘|밀어줘요|밀어주세요|당겨줘|당겨주세요|갖다놔줘|갖다놔주세요|가져다놔줘|가져다놔주세요|둬줘|둬주세요)")
UNDO = ("되돌려", "되돌리", "되돌아", "원래대로", "원위치", "원래자리", "제자리", "돌려놔", "돌려놓", "다시갖다놔", "다시갖다놓", "다시가져다놔", "다시가져다놓", "도로갖다", "도로가져다")


def points_at(text: str) -> bool:
    """"저거 줘"처럼 이름 없이 가리켜 달라는 말인가. 문장 전체가 맞을 때만 ("저거 말고", "저거 뭐야"는 아니다)."""
    return THAT.fullmatch(compact(text)) is not None


TABLE = ("테이블", "책상", "탁자", "식탁", "상차림", "물건배치", "물건자리")
SAVE = re.compile(r"(?:저장|세이브)(?!한|된|했던|했었|해둔|해놓은|해놨던|하지|안)|기억해(?!둔|놓은|줬)|외워(?!둔)")
SAVED = re.compile(r"저장(?:한|된|했던|했었던|해둔|해놓은|해놨던)|기억해(?:둔|놓은)|외워둔")
LOAD = ("불러", "재현", "복원", "되돌", "돌려", "로해", "처럼해", "대로해", "만들어", "맞춰", "바꿔", "차려", "보여")
TIME = re.compile(r"어제|어젯밤|그저께|그제|오늘(?:새벽|아침|점심|낮|저녁|오전|오후)|\d+월\d+일|(?<!\d)\d{1,2}일|(?:\d+|이틀|사흘|하루)일?전|[월화수목금토일]요일|(?:\d+|한|두|세|네|섯|곱|덟|홉|열)시(?!간)")
HERE = ("이대", "그대", "이거", "이것", "이걸", "")      # "이대로 저장해", "지금 상태로 저장해"는 이름이 아니다


def wants_table(text: str) -> str:
    """"지금 테이블 저장해" → "save", "어제 저녁 테이블로 해 줘" → "load", 아니면 ""."""
    t = compact(text)
    if "지마" in t or "취소" in t or "말고" in t:
        return ""
    if SAVED.search(t) or any(w in t for w in LOAD) and TIME.search(t) and any(w in t for w in (*TABLE, "되돌", "불러", "처럼", "대로")):
        return "load" if any(w in t for w in (*LOAD, "해줘", "해놔", "해주세요")) else ""
    return "save" if SAVE.search(t) and (any(w in t for w in TABLE) or re.match("(?:지금|이대로|이상태|현재)", t)) else ""


def table_name(text: str) -> str:
    """저장할 이름. "아침 먹을 때로 저장해" → "아침 먹을 때". 붙이지 않았으면 ""."""
    m = re.search(r"^(.*?)(?:이라고|라고|으로|로)\s*(?:저장|세이브|기억해|외워)", text.strip())
    if not m:
        return ""
    words = m[1].split()
    while words and re.fullmatch(rf"지금|현재|이|상태|(?:{'|'.join(TABLE)})(?:을|를|은|는)?", words[0]):
        words.pop(0)
    name = " ".join(words)
    return "" if compact(name) in HERE else name[:20]


def wants_undo(text: str) -> bool:
    t = compact(text)
    if wants_table(text):
        return False
    return any(w in t for w in UNDO) and not any(w in t for w in NO) and "지마" not in t


def wants_closer(text: str, items: dict) -> str:
    """"휴지 가까이 놔줘"처럼 건네지 말고 가까이 옮겨 달라는 문장이면 그 물건의 label."""
    t = compact(text)
    for label, item in items.items():
        if any(re.fullmatch(f"(?:저기)?{re.escape(compact(n))}(?:상자|통|곽|갑)?(?:을|를)?{CLOSER}", t) for n in item.names):
            return label
    return ""


def asked_item(text: str, items: dict) -> str:
    """"물통 줘"처럼 물건 이름과 달라는 말뿐인 문장이면 그 label. 인터넷이 끊겨 LLM을 못 써도 이만큼은 알아듣는다."""
    t = compact(text)
    for label, item in items.items():
        ask = f"(?:{GIVE}|{FEED})" if item.intake == "food" else GIVE
        if any(re.fullmatch(f"(?:저기)?{re.escape(compact(n))}(?:을|를)?{ask}", t) for n in item.names):
            return label
    return ""
