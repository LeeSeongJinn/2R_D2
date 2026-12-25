"""한국어 조사 고르기."""


def josa(word: str, pair: str) -> str:
    """낱말 뒤에 맞는 조사를 붙인다. pair: "을를", "이가", "은는", "과와". 한글로 끝나지 않으면 받침이 없는 것으로 본다."""
    last = ord(word[-1]) - 0xAC00 if word else -1
    return word + pair[0 if 0 <= last < 11172 and last % 28 else 1]
