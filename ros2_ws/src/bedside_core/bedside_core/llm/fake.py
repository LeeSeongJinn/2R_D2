"""LLM 대신 쓰는 단어 맞추기. 실제 LLM(Claude·GPT)은 같은 interpret를 구현해 바꿔 넣는다."""
from dataclasses import dataclass

from ..dialog.commands import points_at, wants_undo
from ..dialog.emergency_words import compact


@dataclass(frozen=True)
class Intent:
    kind: str                 # deliver | choose | that | undo | call_nurse | cancel | unknown
    label: str = ""
    options: tuple = ()       # choose일 때 되물을 물건들


class FakeLLM:
    def interpret(self, text: str, items: dict) -> Intent:
        t = compact(text)
        if "간호사" in t:
            return Intent("call_nurse")
        if any(w in t for w in ("취소", "아니", "말고", "됐어")):
            return Intent("cancel")
        if wants_undo(text):
            return Intent("undo")
        if points_at(text):
            return Intent("that")
        names = sorted(((n, label) for label, i in items.items() for n in i.names),
                       key=lambda x: -len(x[0]))
        for name, label in names:
            if compact(name) in t:
                return Intent("deliver", label)
        return Intent("unknown")
