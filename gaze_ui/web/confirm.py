"""'이걸 가져다드릴까요?'에 대한 답을 받는 입력. 로봇을 움직이지 않는다.

지금은 예/아니오 카드 응시(GazeCards)다. 나중에 고개 끄덕임·젓기로 바꿀 때는 Confirm과 같은 모양(begin, step)의 클래스를
새로 만들어 flow.Flow(confirm=...)에 넘기면 된다. 흐름(flow.py)은 이 파일 밖의 입력을 보지 않는다.
"""
from __future__ import annotations

YES, NO = "yes", "no"


class Confirm:
    """확인 입력의 모양. step()은 'yes' / 'no' / None(아직)."""
    title = ""

    def begin(self, item: dict, now: float) -> None:
        raise NotImplementedError

    def step(self, now: float, gaze: dict) -> str | None:
        raise NotImplementedError

    def progress(self) -> dict:
        """화면에 보여 줄 진행 (대상 이름 → 0~1)."""
        return {}


class GazeCards(Confirm):
    """책상의 예 카드(1번 점)나 아니오 카드(3번 점)를 hold초 보면 답. 고른 물건도 후보에 넣어, 물건을 계속 보는 것이 '예'가 되지 않게 한다."""
    title = "예/아니오 카드 응시"

    def __init__(self, dwell_cls, cards: list, hold: float, limit: float):
        self.dwell_cls, self.cards, self.hold, self.limit, self.d = dwell_cls, cards, hold, limit, None
        self.last = None                           # 앞 질문에 답한 카드. 눈을 떼기 전에는 새 질문의 답으로 세지 않는다

    def begin(self, item: dict, now: float) -> None:
        self.d = self.dwell_cls([*self.cards, item["angle"]], self.hold, self.limit, now)

    def step(self, now: float, gaze: dict) -> str | None:
        got = self.d.step(now, gaze)
        if self.last is not None:
            if gaze.get("state") == "ok" and self.d.cur != self.last:
                self.last = None
            self.d.score[:] = 0
            return None
        self.last = got if got in (0, 1) else None
        return {0: YES, 1: NO}.get(got)            # 2(물건)를 다 봐도 답이 아니다: 계속 기다린다

    def progress(self) -> dict:
        if self.d is None:
            return {}
        p = self.d.progress()
        return {YES: p[0], NO: p[1]}


class HeadNod(Confirm):
    """고개 끄덕임(예)·젓기(아니오). 아직 만들지 않았다 (자리만)."""
    title = "고개 끄덕임/젓기"

    def __init__(self, *_, **__):
        raise NotImplementedError("고개 끄덕임 인식은 아직 없어요 (confirm.py HeadNod)")
