"""LLM 대신 쓰는 단어 맞추기. 실제 LLM(Claude·GPT)은 같은 interpret를 구현해 바꿔 넣는다."""
import re
from dataclasses import dataclass

from ..dialog.commands import points_at, table_name, wants_closer, wants_table, wants_undo
from ..dialog.emergency_words import compact


@dataclass(frozen=True)
class Intent:
    kind: str                 # deliver | closer | choose | that | undo | call_nurse | cancel | unknown | many(여럿이라 가려서 집을 수 없음) | save_table | load_table
    label: str = ""
    options: tuple = ()       # choose일 때 되물을 물건들
    risk: float | None = None # LLM이 매긴 해로움 0~1. None: 점수 없음 (규칙만 본다)
    category: str = ""        # harm_person | harm_property | benign
    name: str = ""            # save_table일 때 붙일 이름
    when: object = None       # load_table일 때 찾는 때 (memory/tables.py When). None이면 말에서 직접 뽑는다


class FakeLLM:
    def interpret(self, text: str, items: dict) -> Intent:
        t = compact(text)
        if "간호사" in t:
            return Intent("call_nurse")
        if any(w in t for w in ("취소", "아니", "말고", "됐어")):
            return Intent("cancel")
        if wants_table(text):
            return Intent("save_table", name=table_name(text)) if wants_table(text) == "save" else Intent("load_table")
        if wants_undo(text):
            return Intent("undo")
        if points_at(text):
            return Intent("that")
        if wants_closer(text, items):
            return Intent("closer", wants_closer(text, items))
        names = sorted(((n, label) for label, i in items.items() for n in i.names),
                       key=lambda x: -len(x[0]))
        if any(w in t for w in ("치워", "치우", "가져가", "버려")):          # 갖다 달라는 말이 아니다
            return Intent("unknown")
        for name, label in names:
            # 한 글자 이름("물")은 낱말의 처음에 있을 때만 ("콧물", "선물", "물건"은 아니다)
            if compact(name) in t if len(name) > 1 else re.search(rf"(?:^|\s){name}(?!건|어|론|리)", text):
                return Intent("deliver", label)
        return Intent("unknown")
