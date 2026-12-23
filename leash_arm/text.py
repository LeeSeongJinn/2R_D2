"""한국어 문장 도우미 — 판정 이유는 대시보드와 음성에 그대로 나가므로 조사를 바르게 붙인다."""
from __future__ import annotations

_PAIRS = {"을/를": ("을", "를"), "이/가": ("이", "가"), "은/는": ("은", "는"), "와/과": ("과", "와"),
          "으로/로": ("으로", "로")}


def has_batchim(word: str) -> bool | None:
    """마지막 글자에 받침이 있으면 True, 없으면 False, 한글이 아니면 None."""
    if not word:
        return None
    c = word[-1]
    if not ("가" <= c <= "힣"):
        return None
    return (ord(c) - 0xAC00) % 28 != 0


def josa(word: str, pair: str) -> str:
    """josa('물컵', '을/를') → '물컵을', josa('가위', '이/가') → '가위가'."""
    with_b, without_b = _PAIRS[pair]
    b = has_batchim(word)
    if pair == "으로/로" and b and (ord(word[-1]) - 0xAC00) % 28 == 8:   # ㄹ 받침은 '로'
        return word + "로"
    if b is None:
        return f"{word}{with_b}({without_b})"
    return word + (with_b if b else without_b)
