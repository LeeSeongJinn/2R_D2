"""탁자의 컵과 병 자리를 기억(저장)하고, 그때처럼 되돌린다. all_vla.py와 undo_trial.py가 쓴다.

저장은 재기만 한다 (안 움직인다). 되돌리기는 fetch_thing.put_back을 물건마다 하나씩 부른다. 모델은 쓰지 않는다. 실물 확인 2026-12-29 (사용자, undo_trial.py).
저장 파일은 data/tables/*.json (물건 자리와 시각만, 사진 없음).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import asdict, replace

import numpy as np

import fetch_thing as ft
import record_pick as rp
from bedside_core.memory import tables
from bedside_robot import put_back as way

sp = rp.sp
NAMES = {"cup": "컵", "bottle": "병"}
ASIDE = 0.13                         # 비켜 놓을 자리는 다른 물건과 그 갈 곳에서 이만큼은 떨어진 곳 [m] (임시값)
NEARBY = (0.04, 0.06, 0.08, 0.10)    # 원래 자리로 길이 없을 때 이만큼 떨어진 자리까지 [m] (임시값)
TRIES = 4                            # 그런 자리를 몇 군데까지 해 볼지


def _other(key: str) -> str:
    return "bottle" if key == "cup" else "cup"


def _station(table, key: str):
    return table.cup if key == "cup" else table.bottle


def remember(table, say) -> dict:
    """홈에서 보이는 컵과 병의 자리 {이름: Spot}. 움직이지 않는다."""
    table.survey([], ways=False)
    out = {}
    for key in NAMES:
        for left in (2, 1, 0):
            try:
                out[key] = s = _station(table, key).look()
                say(f"{NAMES[key]}: 앞 {s.x * 100:.1f}, 왼쪽 {s.y * 100:.1f}cm")
                break
            except (sp.NotYet, RuntimeError) as e:
                if not left:
                    say(f"{NAMES[key]}: 기억하지 못함 ({e})")
    return out


def pack(goals: dict) -> list:
    """memory.tables에 저장할 모양."""
    return [{"label": k, "name": NAMES[k], "x": float(s.x), "y": float(s.y), "spot": {a: float(v) for a, v in asdict(s).items()}} for k, s in goals.items()]


def unpack(objects: list) -> dict:
    return {o["label"]: sp.Spot(**o["spot"]) for o in objects if o["label"] in NAMES}


def listing(got: list, now, most: int = 12) -> list:
    """저장한 것들(최근 것부터)을 날짜와 시간대로 묶은 글."""
    out, head = [], ""
    for e in got[:most]:
        t = tables.time_of(e)
        part = next(n for h, n in ((5, "새벽"), (11, "아침"), (14, "점심"), (17, "오후"), (21, "저녁"), (24, "밤")) if t.hour < h)
        day = tables.say_time(e, now).split(" 오전 ")[0].split(" 오후 ")[0]
        if f"{day} {part}" != head:
            head = f"{day} {part}"
            out.append(f"[{head}]")
        out.append(f"  {t.hour}시 {t.minute:02d}분" + (f" '{e['name']}'" if e["name"] else "") + f": {', '.join(tables.brief(e)['items'])}")
    return out + ([f"그 밖에 {len(got) - most}개 더 있어요"] if len(got) > most else [])


def _off(a, b) -> float:
    return float(np.hypot(a.x - b.x, a.y - b.y))


def _at(spot, x: float, y: float):
    """spot의 물건을 (x, y)에 둔 Spot. 로봇에서 본 방향을 그대로 둬서 잡는 자세가 비슷하다."""
    return replace(spot, x=float(x), y=float(y), yaw=spot.yaw + math.atan2(y, x) - math.atan2(spot.y, spot.x))


def _fits(st, goal) -> bool:
    """방금 홈에서 본 화면에서 비어 있고, 내려놓을 길도 있는 자리인지."""
    return (st.sees(goal) and not way.blocked(goal, st.thing, st.cfg) and not st.beside(goal)
            and any(next(way._places(goal, t, st.thing, st.cfg, []), None) for t in st.cfg["side"]["tilt"]))


def _aside(st, now, clear: list):
    """비켜 놓을 자리들, clear(다른 물건이 있는 곳과 갈 곳)에서 먼 것부터 몇 개."""
    auto = st.cfg["record"]["auto"]
    spots = [_at(now, x, y) for x in np.arange(auto["x"][0], auto["x"][1] + 1e-6, 0.05) for y in np.arange(auto["y"][0], auto["y"][1] + 1e-6, 0.05)]
    room = lambda s: min(_off(s, c) for c in clear)  # noqa: E731
    spots = sorted((s for s in spots if room(s) > ASIDE and _off(s, now) > 0.05), key=lambda s: (-round(min(room(s), 0.20), 2), _off(s, now)))
    return itertools.islice((s for s in spots if _fits(st, s)), TRIES)


def _close(st, goal):
    """goal에서 가장 가까운, 놓을 수 있는 자리들."""
    for far in NEARBY:
        yield from (s for s in (_at(goal, goal.x + far * math.cos(a), goal.y + far * math.sin(a)) for a in np.arange(8) * math.pi / 4) if _fits(st, s))


def undo(table, goals: dict, use, say) -> bool:
    """자리가 달라진 것을 하나씩 돌려놓는다. 로봇이 멈춰 섰으면 False. 부딪힘 검사는 늘 그대로 지킨다. 길이 막히면 (2026-12-29 사용자 요청: 치워 달라고 하지 말고 스스로):
    1. 다른 것을 먼저 돌려놓고 다시  2. 막는 컵이나 병을 잠깐 비켜 놓고 옮긴 뒤 그것도 돌려놓는다  3. 들어가는 방향과 기울기를 넓혀 다시  4. 그래도 안 되면 갈 수 있는 가장 가까운 자리에 놓는다
    use(Station): 그 물건의 속도와 쥐는 힘을 팔에 정한다."""
    watch, goals = table.bottle.watch, dict(goals)
    was = {st: (st.policy, st.whole, st.search) for st in (table.cup, table.bottle)}
    OK, why, changed = ("returned", "already"), {}, []             # changed: 물건이 옮겨져 길이 달라졌을 수 있는지

    class Stop(Exception):
        pass

    def put(key: str, goal, tell: bool = True, wide: bool = False) -> bool:
        st = _station(table, key)
        table.survey([], ways=False)                              # 하나를 옮길 때마다 다시 잰다
        use(st)
        st.only = "wide" if wide else "usual"
        try:
            for _ in range(3):                                    # 사진이 흔들려 못 잰 것만 다시. 길이 없는 것은 다시 해도 같다
                st.noway, st.cfg["side"]["tilt"] = False, st.usual["tilt"][:1]      # 각도는 measure가 다시 정한다. put_back이 미리 다 따져 보는 시간을 던다
                result, why[key] = ft.put_back(st, goal, watch, say, lambda s: None, tries=1 if wide else 2, looks=1)
                if result != "refused" or st.noway or why[key].startswith("원래 자리에"):
                    break
        finally:
            st.only = None
        if result == "halted" or watch():
            say(f"[{NAMES[key]}] 멈춤: {why[key]}")
            raise Stop
        changed.append(result == "returned")
        if result in OK and tell:
            say(f"[{NAMES[key]}] 됨: {why[key]}")
        return result in OK

    def seen(key: str):
        table.survey([], ways=False)
        try:
            return _station(table, key).look()
        except (sp.NotYet, RuntimeError):
            return None

    def move_aside(key: str, other: str) -> bool:
        """other를 비켜 놓고 key를 돌려놓는다. 비켜 놓은 것은 할 일에 다시 넣는다."""
        mine, block = seen(key), seen(other)
        if mine is None or block is None:
            return False
        for spot in _aside(_station(table, other), block, [mine, goals[key], *([goals[other]] if other in left else [])]):
            say(f"{NAMES[other]}이 길을 막아 잠깐 비켜 놓습니다")
            if put(other, spot, tell=False):
                goals.setdefault(other, block)                    # 저장할 때 없던 것이면 비키기 전 자리로
                if other not in left:
                    left.append(other)
                return put(key, goals[key]) or not why[key].startswith("원래 자리에") and put(key, goals[key], wide=True)
        return False

    def nearest(key: str) -> bool:
        if seen(key) is None:
            return False
        for spot in itertools.islice(_close(_station(table, key), goals[key]), TRIES):
            if put(key, spot, tell=False):
                say(f"[{NAMES[key]}] 됨: 원래 자리로는 길이 없어 {_off(spot, goals[key]) * 100:.0f}cm 옆에 놓았어요")
                return True
        return False

    left, moved, turned = list(goals), set(), set()
    try:
        for st in was:                                            # 실물에서 확인한 그대로: 모델 없이 잰 자리로
            st.policy, st.whole, st.search = None, False, False
        while left:
            changed.clear()
            for k in list(left):
                if put(k, goals[k]):
                    left.remove(k)
            if any(changed):
                continue
            key = next((k for k in left if k not in moved and NAMES[_other(k)] in why[k]), None)      # 막는 것을 알면 바로 비켜 놓는다
            if key is None:
                key = next((k for k in left if k not in turned), None)
                if key:                                           # 까닭을 모르면 들어가는 방향과 기울기를 넓혀 다시 찾는다
                    turned.add(key)
                    say(f"{NAMES[key]}: 다른 각도로 길을 다시 찾습니다")
                    if put(key, goals[key], wide=True):
                        left.remove(key)
                    continue
                key = next((k for k in left if k not in moved), None)
            if key:
                moved.add(key)                                    # 물건마다 한 번만. 서로 비키라고 되풀이하지 않는다
                if move_aside(key, _other(key)):
                    left.remove(key)
                continue
            for key in left:
                if not nearest(key):
                    say(f"[{NAMES[key]}] 못 옮김: {why.get(key, '')}")
            break
        return True
    except Stop:
        return False
    finally:
        for st, (policy, whole, search) in was.items():
            st.policy, st.whole, st.search = policy, whole, search
