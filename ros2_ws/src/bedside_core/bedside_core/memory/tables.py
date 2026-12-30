"""테이블 저장("지금 테이블 저장해")과, "어제 저녁 테이블로 해 줘"에 맞는 저장을 찾기. ROS 없음, 길이 m, 각도 rad.

tables/<id>.json 하나가 저장 하나다: 날짜와 시각(시간대 포함), 이름, 물건마다 자리. 사진과 환자 정보는 넣지 않는다.
말에서 날짜와 시각을 뽑는 것과 맞는 저장을 고르는 것은 여기서 한다. LLM은 말을 When으로 바꾸기만 한다.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path

from ..dialog.emergency_words import compact

PARTS = {"새벽": (0, 6), "아침": (5, 11), "오전": (0, 12), "점심": (11, 15), "낮": (11, 17), "오후": (12, 24), "저녁": (17, 22), "밤": (19, 28)}      # 밤은 다음 날 새벽 4시까지
HOURS = {"한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10, "열한": 11, "열두": 12}
WEEK = "월화수목금토일"
NEAR_MIN, NEAR_MIN_EXACT = 30, 10       # "7시"는 앞뒤 30분, "7시 10분"은 앞뒤 10분까지 같은 때로 본다


@dataclass(frozen=True)
class When:
    """찾는 때. 비어 있는 것은 말하지 않은 것."""
    day: date | None = None
    part: str = ""
    hour: int | None = None          # 말한 숫자 그대로 (0~24)
    minute: int | None = None
    name: str = ""
    last: bool = False               # "아까", "마지막에 저장한"

    def __bool__(self) -> bool:
        return self != When()


class Tables:
    def __init__(self, folder: Path, clock=lambda: datetime.now().astimezone()):
        self.dir, self.clock = Path(folder) / "tables", clock

    def save(self, name: str, objects: list) -> dict:
        now = self.clock()
        i = now.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:4]
        self.dir.mkdir(parents=True, exist_ok=True)
        e = {"id": i, "t": now.isoformat(timespec="seconds"), "name": " ".join(name.split())[:20], "objects": objects}
        tmp = self.dir / f".{i}.tmp"
        tmp.write_text(json.dumps(e, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.dir / f"{i}.json")          # 쓰다가 꺼져도 반쪽 파일이 남지 않게
        return e

    def all(self) -> list:
        """저장한 것들, 오래된 것부터. 읽을 수 없는 파일은 뺀다."""
        out = []
        for f in sorted(self.dir.glob("*.json")):
            try:
                e = json.loads(f.read_text(encoding="utf-8"))
                time_of(e)
                if e["id"] == f.stem and isinstance(e["name"], str) and all(isinstance(o["name"], str) for o in e["objects"]):
                    out.append(e)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
        return sorted(out, key=time_of)

    def get(self, i: str) -> dict | None:
        return next((e for e in self.all() if e["id"] == i), None)


def brief(e: dict) -> dict:
    """대화에 쓰는 만큼만 (자리는 뺀다)."""
    return {"id": e["id"], "t": e["t"], "name": e["name"], "items": list(dict.fromkeys(o["name"] for o in e["objects"]))}


def time_of(e: dict) -> datetime:
    """저장한 곳의 시각 그대로 (시간대가 바뀌어도 "저녁 7시"는 저녁 7시다)."""
    return datetime.fromisoformat(e["t"]).replace(tzinfo=None)


def _num(s: str) -> int:
    return int(s) if s.isdigit() else HOURS[s]


def _date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def past(month: int | None, day: int, today: date) -> date | None:
    """연도(와 달)를 말하지 않은 날짜 → 오늘이거나 가장 가까운 지난날."""
    for back in range(0, 60 if month else 12):
        y, m = (today.year - back, month) if month else ((today.year * 12 + today.month - 1 - back) // 12, (today.month - 1 - back) % 12 + 1)
        d = _date(y, m, day)
        if d and d <= today:
            return d
    return None


def when(text: str, now: datetime) -> When:
    """말에서 뽑은 때. "어제 저녁 7시 10분" → When(어제, 저녁, 7, 10)."""
    t, today, day = compact(text), now.date(), None
    if m := re.search(r"(?:(\d{4})년)?(\d{1,2})월(\d{1,2})일", t):
        day = _date(int(m[1]), int(m[2]), int(m[3])) if m[1] else past(int(m[2]), int(m[3]), today)
        if day is None:
            day = date.min                                   # 없는 날짜(2월 30일). 날짜를 안 말한 것으로 보고 아무거나 고르지 않는다
    elif m := re.search(r"(\d{1,3}|하루|이틀|사흘)(?:일)?전", t):
        day = today - timedelta(days={"하루": 1, "이틀": 2, "사흘": 3}.get(m[1]) or int(m[1])) if "일전" in t or not m[1].isdigit() else None
    elif m := re.search(r"(?<!\d)(\d{1,2})일(?!전)", t):
        day = past(None, int(m[1]), today) or date.min
    elif m := re.search(rf"(지난주)?([{WEEK}])요일", t):
        gone = (today.weekday() - WEEK.index(m[2])) % 7
        day = today - timedelta(days=today.weekday() + 7 - WEEK.index(m[2]) if m[1] else gone)
    elif any(w in t for w in ("그저께", "그제", "엊그제")):
        day = today - timedelta(days=2)
    elif "어제" in t or "어젯밤" in t:
        day = today - timedelta(days=1)
    elif "오늘" in t:
        day = today
    part = next((p for p in ("새벽", "아침", "오전", "점심", "오후", "저녁", "밤", "낮") if p in t.replace("한낮", "낮")), "")
    hour = minute = None
    if m := re.search(rf"(\d{{1,2}}|열한|열두|{'|'.join(k for k in HOURS if len(k) > 1 or k != '열')}|열)시(?!간)(?:(\d{{1,2}})분|(반))?", t):
        hour, minute = _num(m[1]), 30 if m[3] else int(m[2]) if m[2] else None
    return When(day, part, hour, minute, last=any(w in t for w in ("아까", "방금", "마지막", "최근", "가장나중")))


def _hours(w: When) -> tuple:
    """말한 시를 하루 24시로 (여럿일 수 있다: "7시"는 7시나 19시). 밤 12시~3시는 24~27."""
    h = w.hour
    if h is None or not 0 <= h <= 24:
        return ()
    if h > 12:
        return (h,)
    if w.part in PARTS:
        lo, hi = PARTS[w.part]
        fit = tuple(x for x in (h % 12, h % 12 + 12, h % 12 + 24) if lo <= x <= hi)
        return fit or (h,)
    return (h % 12, h % 12 + 12)


def match(tables: list, w: When) -> list:
    """w에 맞는 저장들, 최근 것부터. 아무것도 말하지 않았으면 마지막 것 하나."""
    out = sorted(tables, key=time_of, reverse=True)
    if w.name:
        want = compact(w.name)
        named = [e for e in out if e["name"] and (compact(e["name"]) in want or want in compact(e["name"]))]
        if not named and not replace(w, name=""):
            return []
        out = named or out                                   # GPT가 "저녁 먹을 때"를 이름으로 줬지만 그런 이름이 없으면 때로만 찾는다
    if w.hour is not None and not _hours(w):
        return []

    def fits(e: dict) -> bool:
        t = time_of(e)
        for shift in (0, 24) if w.part == "밤" else (0,):    # "어제 밤"은 오늘 새벽 4시까지
            d, h = t.date() - timedelta(days=shift // 24), t.hour + shift
            mins = h * 60 + t.minute
            if w.day is not None and d != w.day:
                continue
            if w.hour is not None:
                near = NEAR_MIN if w.minute is None else NEAR_MIN_EXACT
                if any(abs(mins - (x * 60 + (w.minute or 0))) <= near for x in _hours(w)):
                    return True
            elif not w.part or PARTS[w.part][0] <= h < PARTS[w.part][1]:
                return True
        return False
    out = [e for e in out if fits(e)]
    return out[:1] if w.last or not w else out


def named_in(text: str, tables: list) -> str:
    """말에 들어 있는 저장 이름 (가장 긴 것)."""
    t = compact(text)
    return max((e["name"] for e in tables if e["name"] and compact(e["name"]) in t), key=len, default="")


def look_for(text: str, tables: list, now: datetime) -> When:
    """말 → 찾는 때. 저장 이름이 들어 있으면 그 글자는 빼고 때를 읽는다 ("아침 먹을 때"의 아침은 이름이다)."""
    name = named_in(text, tables)
    return replace(when(compact(text).replace(compact(name), "", 1) if name else text, now), name=name)


def say_time(e: dict, now: datetime) -> str:
    t = time_of(e)
    days = (now.date() - t.date()).days
    day = {0: "오늘", 1: "어제", 2: "그저께"}.get(days) or (f"{t.year}년 " if t.year != now.year else "") + f"{t.month}월 {t.day}일"
    return f"{day} {'오전' if t.hour < 12 else '오후'} {t.hour % 12 or 12}시" + (f" {t.minute}분" if t.minute else "")


def say_table(e: dict, now: datetime) -> str:
    return f"{say_time(e, now)}에 저장한 " + (f"'{e['name']}' " if e["name"] else "") + "테이블"
