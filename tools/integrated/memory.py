"""탁자의 컵과 병 자리를 기억(저장)하고, 그때처럼 되돌린다. session.py가 쓴다.

저장은 재기만 한다 (안 움직인다). 되돌리기는 fetch_thing.put_back을 물건마다 하나씩 부른다. 모델은 쓰지 않는다. 실물 확인 2026-12-29 (사용자).
저장 파일은 data/tables/*.json (물건 자리와 시각만, 사진 없음).
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, replace

import cv2
import numpy as np

import fetch_thing as ft
import record_pick as rp
from bedside_core.memory import tables
from bedside_core.safety import body
from bedside_robot import side_pick

from . import room
from .settings import C

sp = rp.sp
NAMES = {"cup": "컵", "bottle": "병"}
HIDDEN, APART = C["memory"]["hidden"], C["memory"]["apart"]


def _other(key: str) -> str:
    return "bottle" if key == "cup" else "cup"


def _station(table, key: str):
    return table.cup if key == "cup" else table.bottle


def remember(table, say, seen: bool = False) -> dict:
    """홈에서 보이는 컵과 병의 자리 {이름: Spot}. 움직이지 않는다. seen: 방금 table.survey를 했다."""
    if not seen:
        table.survey([], ways=False)
    out = {}
    for key in NAMES:
        for left in (2, 1, 0):
            try:
                out[key] = s = _station(table, key).look(moves=False)      # 되돌릴 때는 출발 전에 옆의 손을 다시 본다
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


def _hides(st, spot, post) -> bool:
    """홈에서 볼 때 spot에 둔 이 물건이 post(아직 옮길 다른 물건)를 가리는지. 가리면 그 물건도, 그 앞의 이 물건도 다시 재지 못한다."""
    pose = sp.camera_pose(np.asarray(st.cfg["start_joints"], float), st.links, st.hand, st.tcp)

    def shape(o, table: float):
        u = np.round(sp.pixels(body.shell(o, table), st.k, pose)).astype(np.int32)
        return cv2.fillConvexPoly(np.zeros((480, 848), np.uint8), cv2.convexHull(np.clip(u, -3000, 3000)), 1), np.linalg.norm(pose[:3, 3] - [o.x, o.y, o.top])
    (mine, near), (other, far) = shape(side_pick.post_of(spot, st.thing), spot.table), shape(post, spot.table)
    return near < far and int((mine & other).sum()) > HIDDEN * max(1, int(other.sum()))


def _aside(st, now, clear: list, hidden=None) -> list:
    """now에 있는 물건을 잠깐 비켜 놓을 자리들, clear(옮길 물건의 지금 자리와 갈 자리, body.Post)에서 먼 것부터. hidden: 가리면 안 되는 물건 (body.Post)."""
    area, out = C["memory"]["area"], []
    for x in np.arange(area["x"][0], area["x"][1] + 1e-6, C["memory"]["grid"]):
        for y in np.arange(area["y"][0], area["y"][1] + 1e-6, C["memory"]["grid"]):
            s = replace(now, x=float(x), y=float(y), yaw=now.yaw + math.atan2(y, x) - math.atan2(now.y, now.x))      # 로봇에서 본 방향은 그대로
            pts = body.shell(side_pick.post_of(s, st.thing), s.table)
            free = min(float(body.distance(pts, o).min()) for o in [*st.cfg.get("others", ()), *clear])
            if free > APART and st.sees(s) and not st.beside(s) and not (hidden and _hides(st, s, hidden)):
                out.append((-round(min(free, C["memory"]["plenty"]), 2), _off(s, now), s))
    return [s for *_, s in sorted(out, key=lambda v: v[:2])]


@room.opened()
def undo(table, goals: dict, use, say, tell=None) -> bool:
    """자리가 달라진 것을 하나씩 돌려놓는다. 로봇이 멈춰 섰으면 False.
    옆 물건과 정한 거리만큼 떨어져 있지 않아도, 닿지 않는 길(memory.space)이 있으면 그 가운데 틈이 가장 넓은 길로 간다 (2027-01-02 사용자).
    둘 다 막히면 막는 컵이나 병을 한 번 비켜 놓고 다시 한다. 그래도 안 되면 건드리지 않고 안 된다고 말한다 (2026-12-31 사용자).
    use(Station): 그 물건의 속도와 쥐는 힘을 팔에 정한다. tell(글): 안 된다는 말을 소리로."""
    watch, near, goals = table.bottle.watch, table.cup.cfg["fetch"]["undo"]["near"], dict(goals)
    was = {st: (st.policy, st.whole, st.search, st.cfg["side"]["space"]) for st in (table.cup, table.bottle)}
    left, stuck, why, moved = list(goals), set(), {}, set()       # stuck: 안 된 뒤로 아무것도 옮겨지지 않은 물건. moved: 이 물건을 위해 이미 한 번 비켜 놓아 봤다

    def put(key: str, goal) -> str:
        st = _station(table, key)
        table.survey([], ways=False)                              # 하나를 옮길 때마다 다시 잰다
        use(st)
        st.only = "room"
        try:
            for _ in range(3):                                    # 사진이 흔들려 못 잰 것만 다시. 길이 없는 것은 다시 해도 같다
                st.noway, st.cfg["side"]["tilt"] = False, st.usual["tilt"][:1]      # 각도는 measure가 다시 정한다. put_back이 미리 다 따져 보는 시간을 던다
                result, why[key] = ft.put_back(st, goal, watch, say, lambda s: None, tries=2, looks=1)
                if result != "refused" or st.noway or why[key].startswith("원래 자리"):
                    break
        finally:
            st.only = None
        if result == "halted" or watch():
            say(f"[{NAMES[key]}] 멈춤: {why[key]}")
            return "halted"
        if result == "returned":
            stuck.clear()
        return result

    def make_room(key: str) -> str:
        """key를 막는 다른 것을 비켜 놓는다. 비켜 놓은 것은 할 일에 넣는다."""
        o = _other(key)
        st, mine = _station(table, o), next(iter(table.got[key]), None)
        try:
            now = st.look()
        except (sp.NotYet, RuntimeError):
            return "refused"
        if mine is None:
            return "refused"
        clear = [mine, *(side_pick.post_of(goals[k], _station(table, k).thing) for k in (key, o) if k in goals)]
        for spot in _aside(st, now, clear, mine)[:C["memory"]["spots"]]:
            say(f"{NAMES[o]}을 잠깐 비켜 놓습니다")
            result = put(o, spot)
            if result == "returned":
                goals.setdefault(o, now)                          # 저장할 때 없던 것이면 비키기 전 자리로
                if o not in left:
                    left.append(o)
            if result != "refused" or not why[o].startswith("원래 자리"):      # 집는 것부터 막혔으면 놓을 자리를 바꿔도 같다
                return result
        return "refused"

    try:
        for st in was:                                            # 실물에서 확인한 그대로: 모델 없이 잰 자리로
            st.policy, st.whole, st.search = None, False, False
            st.cfg["side"].update(space=C["memory"]["space"], roomy=C["memory"]["roomy"], beside=was[st][3])      # beside: 손 앞을 볼 때 옆 물건으로 치고 빼는 거리는 전과 같게. 줄이면 갑을 병으로 보고 38mm 벗어났다고 했다 (시뮬 2027-01-02)
        while left:
            table.survey([], ways=False)
            for k in [k for k in left if k not in stuck]:
                o = _other(k)
                still = next(iter(table.got[o]), None) if o in left and o not in stuck else None
                if still is not None and _off(still, goals[o]) > near and _hides(_station(table, k), goals[k], still):
                    continue                                      # 여기 두면 아직 옮길 다른 것이 가린다. 그것부터
                result = put(k, goals[k])
                if result == "halted":
                    return False
                if result in ("returned", "already"):
                    say(f"[{NAMES[k]}] 됨: {why[k]}")
                    left.remove(k)
                else:
                    stuck.add(k)
            if set(left) - stuck:
                continue
            # 다른 것이 막는 물건만. 그것이 이미 제자리에 있으면 치우지 않는다: 병 때문에 잘 놓은 컵을 다시 치워 컵이 틀어졌다 (시뮬 2027-01-02)
            k = next((k for k in left if k not in moved and NAMES[_other(k)] in why[k] and (_other(k) in left or _other(k) not in goals)), None)
            if k is None:
                break
            moved.add(k)
            if make_room(k) == "halted":
                return False
        for k in left:
            say(f"[{NAMES[k]}] 못 옮김: {why[k]}")
            if tell:
                tell(cannot(NAMES[k], why[k]))
        return True
    finally:
        for st, (policy, whole, search, space) in was.items():
            st.policy, st.whole, st.search = policy, whole, search
            st.cfg["side"]["space"] = space
            for k in ("roomy", "beside"):
                st.cfg["side"].pop(k, None)


def cannot(name: str, why: str) -> str:
    """소리로 할 말. 이유는 첫 문장만, 괄호 안의 숫자는 뺀다 (화면의 글에는 다 있다)."""
    short = re.sub(r"\s*\([^)]*\)", "", why).split(". ")[0].strip(" .")
    return f"{name}은 되돌릴 수 없어요. {short}"
