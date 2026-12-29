"""'이걸 가져다드릴까요?'에 대한 답을 받는 입력. 로봇을 움직이지 않는다.

고개 끄덕임·젓기(HeadNod)와 음성(Voice)을 함께 받는다(Either): 둘 중 먼저 들어온 답 (2026-12-28 사용자: 카드는 쓰지 않는다. GazeCards는 --cards일 때만).
고개짓은 실제 얼굴 확인 전이라 가짜 로봇일 때만 켜진다 (fetch_app.py, --no-nod로 끔). 다른 입력은 Confirm과 같은
모양(begin, step)의 클래스를 만들어 flow.Flow(confirm=...)에 넘긴다. 흐름(flow.py)은 이 파일 밖의 입력을 보지 않는다.
"""
from __future__ import annotations

import math
import re
import sys
from collections import deque
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "ros2_ws/src/bedside_core"))
from bedside_core.dialog.commands import GIVE  # noqa: E402
from bedside_core.dialog.commands import NO as NO_WORDS  # noqa: E402
from bedside_core.dialog.emergency_words import compact  # noqa: E402

YES, NO = "yes", "no"

# 고개짓 기준. 모두 임시값 (실제 얼굴로 확인 전)
NOD_DEG = 6.0           # 위아래로 이만큼(도) 넘게 움직여야 한 번
SHAKE_DEG = 8.0         # 좌우로
NODS, SHAKES = 4, 3     # 예: 내림·올림·내림·올림. 아니오: 왼쪽·오른쪽·왼쪽
SWING_S = 0.8           # 한 번 움직이는 데 이보다 오래 걸리면 고개짓이 아니라 다른 곳을 본 것
SIDE = 0.6              # 다른 방향으로도 이 비율보다 많이 움직였으면 답이 아니다
JITTER = 1.5            # 가만히 있을 때의 떨림 (도)
STILL_S, STILL_DEG = 0.4, 4.0     # 질문 뒤 고개가 이만큼 멈춰야 세기 시작한다
GAP_S, KEEP_S = 0.5, 4.0          # 얼굴을 이만큼 놓치면 처음부터 / 기억하는 시간


class Confirm:
    """확인 입력의 모양. step()은 'yes' / 'no' / None(아직)."""
    title = ""
    ask = "예 카드나 아니오 카드를 봐 주세요"      # 질문 뒤에 붙는 안내

    def begin(self, item: dict, now: float) -> None:
        raise NotImplementedError

    def step(self, now: float, gaze: dict) -> str | None:
        raise NotImplementedError

    def progress(self) -> dict:
        """화면에 보여 줄 진행 (대상 이름 → 0~1)."""
        return {}


class GazeCards(Confirm):
    """책상의 예 카드(1번 점)나 아니오 카드(이 웹은 2번 점)를 hold초 보면 답. 고른 물건도 후보에 넣어, 물건을 계속 보는 것이 '예'가 되지 않게 한다."""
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


class Swings:
    """한 방향 각도(도)가 deg 넘게 오르내린 횟수 n. 한 번에 SWING_S보다 오래 걸리면 천천히 고개를 돌린 것으로 보고 처음부터 센다."""

    def __init__(self, deg: float):
        self.deg = deg
        self.clear()

    def clear(self) -> None:
        self.n, self.way, self.hi, self.lo, self.at, self.begin = 0, 0, None, None, 0.0, 0.0

    def step(self, t: float, v: float) -> None:
        if self.n and t - self.at > SWING_S:                   # 하다가 멈췄다
            self.clear()
        if self.hi is None:
            self.hi = self.lo = (t, v)
        # 끝점은 값은 그대로 두고 시각만 새로 한다: 가만히 있던 시간이 움직인 시간에 들어가지 않게
        if v >= self.hi[1] - JITTER:
            self.hi = (t, max(v, self.hi[1]))
        if v <= self.lo[1] + JITTER:
            self.lo = (t, min(v, self.lo[1]))
        if self.way <= 0 and v - self.lo[1] >= self.deg:
            self._count(t, 1, self.lo[0])
            self.hi = (t, v)
        elif self.way >= 0 and self.hi[1] - v >= self.deg:
            self._count(t, -1, self.hi[0])
            self.lo = (t, v)

    def _count(self, t: float, way: int, since: float) -> None:
        quick = t - since <= SWING_S
        if not quick or not self.n:
            self.n, self.begin = 0, since
        self.n, self.way, self.at = self.n + quick, way, t


class HeadNod(Confirm):
    """고개를 두 번 끄덕이면 예, 저으면 아니오. gaze["head"] = [좌우, 위아래] 도 (떨림 필터를 거치기 전 값).

    '예'는 팔을 움직이므로 어렵게(내렸다 올리기 두 번), '아니오'는 쉽게(한 번 반) 받는다. 비스듬히 움직인 것은 답이 아니다.
    질문이 바뀔 때마다 고개가 잠깐 멈춘 뒤부터 센다: 앞 질문에 답하던 고개짓이 다음 질문의 답이 되지 않게."""
    title = "고개 끄덕임/젓기"

    def __init__(self):
        self.pitch, self.yaw = Swings(NOD_DEG), Swings(SHAKE_DEG)
        self._reset()

    def _reset(self) -> None:
        self.ready, self.seen = False, deque()
        self.pitch.clear()
        self.yaw.clear()

    def begin(self, item: dict, now: float) -> None:
        self._reset()

    def _range(self, k: int, since: float) -> float:
        v = [s[k] for s in self.seen if s[0] >= since]
        return max(v) - min(v) if v else 0.0

    def step(self, now: float, gaze: dict) -> str | None:
        head, t = gaze.get("head"), gaze.get("t", now)
        if head is None or not all(math.isfinite(v) for v in head) or (self.seen and t - self.seen[-1][0] > GAP_S):
            self._reset()                                      # 얼굴을 놓쳤다: 이어서 세지 않는다
            return None
        if self.seen and t <= self.seen[-1][0]:                # 같은 사진을 두 번 세지 않는다
            return None
        self.seen.append((t, float(head[0]), float(head[1])))
        while t - self.seen[0][0] > KEEP_S:
            self.seen.popleft()
        if not self.ready:
            still = t - STILL_S
            self.ready = (self.seen[0][0] <= still and sum(s[0] >= still for s in self.seen) >= 4
                          and max(self._range(1, still), self._range(2, still)) < STILL_DEG)
            return None
        self.yaw.step(t, self.seen[-1][1])
        self.pitch.step(t, self.seen[-1][2])
        for s, k, need, ans in ((self.yaw, 1, SHAKES, NO), (self.pitch, 2, NODS, YES)):
            if s.n >= need:
                big, side = self._range(k, s.begin), self._range(3 - k, s.begin)
                self._reset()
                if side > big * SIDE:
                    return None                                # 비스듬하다: 다시 하게 한다
                print(f"고개짓: {'예' if ans == YES else '아니오'} (폭 {big:.0f}도, 다른 쪽 {side:.0f}도)", flush=True)
                return ans
        return None

    def progress(self) -> dict:
        return {YES: round(min(self.pitch.n / NODS, 1.0), 3), NO: round(min(self.yaw.n / SHAKES, 1.0), 3)}


# 말 전체가 승낙일 때만 '예'. "어"는 말버릇과 헷갈려 받지 않는다
YES_SAID = re.compile("(?:예|네|넵|넹|응|그래|그래요|맞아|맞아요|맞습니다|좋아|좋아요|부탁해|부탁해요|부탁합니다|이거|(?:가져다|갖다)?(?:줘|줘요|주세요))+")
NO_SAID = (*NO_WORDS, "아뇨", "필요없", "안할", "안줘")
YES_CONF, YES_RMS = 0.4, 0.005      # '예'는 팔을 움직이므로 확신도와 소리 크기를 본다. 임시값 (크기는 voice.yaml command_rms와 같음)


def answer(text: str) -> str | None:
    """대답 한 마디 → 'yes' / 'no' / None. 둘 다 들어 있으면 아니오."""
    t = compact(text)
    if any(w in t for w in NO_SAID) or t in ("노", "안"):
        return NO
    return YES if YES_SAID.fullmatch(t) else None


def loud(conf: float, rms: float) -> bool:
    return conf >= YES_CONF and rms >= YES_RMS


# 글자 변환이 "줘"를 이렇게 적는다 (합성 음성 "휴지 줘" → "휴지조"·"휴지죠", 2026-12-28). 물건을 고르는 데만 쓴다: 그 뒤에 다시 묻는다
MISHEARD = "(?:좀)?(?:갖다|가져다)?(?:죠|조|져)"


# 물과 과자에만 어울리는 말. 고르기만 하고, 그 뒤에 "네"라고 해야 움직인다
WANT = "(?:좀)?(?:(?:따라|부어|먹여|마시게해|먹게해)(?:줘|줘요|주세요|줄래|줄래요|조|죠)|(?:마시고|먹고)싶어(?:요)?|마실래(?:요)?|먹을래(?:요)?)"
THIRSTY = re.compile("(?:나|저)?(?:너무|좀)?(?:목말라|목말라요|목이말라|목이말라요|목마르다)")


def asked(text: str, groups: list) -> list:
    """"휴지 줘", "휴지"처럼 물건 이름과 달라는 말뿐이면 그 물건을 부르는 이름들, 아니면 []. groups: 같은 물건의 이름 묶음들 (items.yaml)."""
    t = compact(text)
    for names in groups:
        if any(re.fullmatch(f"(?:저기|거기|여기)?{re.escape(compact(n))}(?:상자|통|곽)?(?:을|를|이요|요)?(?:{GIVE}|{MISHEARD}|{WANT})?", t) for n in names):
            return list(names)
        if "물" in names and THIRSTY.fullmatch(t):
            return list(names)
    return []


class Voice(Confirm):
    """"네" / "아니"라고 말하면 답. hear()는 듣는 스레드가, step()은 흐름이 부른다."""
    title = "음성"
    ask = "네, 또는 아니라고 말씀해 주세요"

    def __init__(self, quiet):
        """quiet(): 로봇의 안내가 끝난 때 (monotonic), 말하는 중이면 None. 그 뒤에 시작한 말만 답이다: 스피커 소리를 답으로 듣지 않게."""
        self.quiet, self.since, self.got = quiet, None, None

    def begin(self, item: dict, now: float) -> None:
        self.got, self.since = None, now

    def hear(self, text: str, conf: float, rms: float, t0: float) -> None:
        end = self.quiet()
        if self.since is None or end is None or t0 < max(self.since, end):
            return
        a = answer(text)
        if a == NO or (a == YES and self.got is None and loud(conf, rms)):
            self.got = a

    def step(self, now: float, gaze: dict) -> str | None:
        got, self.got = self.got, None
        if got:
            self.since = None                                  # 답은 한 번. 다음 질문(begin)부터 다시 듣는다
        return got


class Either(Confirm):
    """여러 입력을 함께 받는다. 서로 다르면 '아니오'가 이기고, 다른 입력이 '아니오' 쪽으로 절반 넘게 찼으면 '예'를 받지 않는다."""

    def __init__(self, *ways: Confirm, ask: str = ""):
        self.ways, self.title, self.ask = ways, " + ".join(w.title for w in ways), ask or ways[0].ask

    def begin(self, item: dict, now: float) -> None:
        for w in self.ways:
            w.begin(item, now)

    def step(self, now: float, gaze: dict) -> str | None:
        got = [w.step(now, gaze) for w in self.ways]           # 모두 부른다: 하나가 답해도 나머지가 뒤처지지 않게
        if NO in got:
            return NO
        return YES if YES in got and self.progress().get(NO, 0) < 0.5 else None

    def progress(self) -> dict:
        p = [w.progress() for w in self.ways]
        return {k: max(x.get(k, 0) for x in p) for k in (YES, NO)}
