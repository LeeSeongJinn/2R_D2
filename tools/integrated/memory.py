"""탁자의 컵과 병 자리를 기억(저장)하고, 그때처럼 되돌린다. session.py가 쓴다.

저장은 재기만 한다 (안 움직인다). 되돌리기는 fetch_thing.put_back을 물건마다 하나씩 부른다. 모델은 쓰지 않는다. 실물 확인 2026-12-29 (사용자).
저장 파일은 data/tables/*.json (물건 자리와 시각만, 사진 없음).
"""
from __future__ import annotations

import re
from dataclasses import asdict

import cv2
import numpy as np

import fetch_thing as ft
import record_pick as rp
from bedside_core.memory import tables
from bedside_core.safety import body
from bedside_robot import side_pick

from .settings import C

sp = rp.sp
NAMES = {"cup": "컵", "bottle": "병"}
HIDDEN, LEAST = C["memory"]["hidden"], C["memory"]["ways"][-1][0]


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


def undo(table, goals: dict, use, say, tell=None) -> bool:
    """자리가 달라진 것을 하나씩 돌려놓는다. 로봇이 멈춰 섰으면 False. 갈 길이 없으면 그 물건은 건드리지 않고 안 된다고 말한다 (2026-12-31 사용자).
    옆 물건과의 틈은 넓은 것부터 5mm까지 좁혀 찾는다 (2027-01-02 사용자가 10~15mm 제한을 없애라고 함. 0mm는 시뮬에서 옆 물건을 눌렀다. 길 찾기는 stations.py _undo). 비켜 놓기는 하지 않는다.
    다른 것이 옮겨지면 길이 열릴 수 있어 그때만 다시 해 본다. use(Station): 그 물건의 속도와 쥐는 힘을 팔에 정한다. tell(글): 안 된다는 말을 소리로."""
    watch, near = table.bottle.watch, table.cup.cfg["fetch"]["undo"]["near"]
    was = {st: (st.policy, st.whole, st.search, dict(st.cfg["side"]), st.cfg["things"][st.key]["hold"]) for st in (table.cup, table.bottle)}
    left, stuck, why = list(goals), set(), {}                     # stuck: 안 된 뒤로 아무것도 옮겨지지 않은 물건. 다시 해도 같다

    def put(key: str) -> str:
        st = _station(table, key)
        table.survey([], ways=False)                              # 하나를 옮길 때마다 다시 잰다
        use(st)
        st.only = "undo"
        try:
            for _ in range(3):                                    # 사진이 흔들려 못 잰 것만 다시. 길이 없는 것은 다시 해도 같다
                st.noway = False
                st.cfg["side"].update(tilt=st.usual["tilt"][:1], space=LEAST)       # 각도와 틈은 measure가 다시 정한다. put_back이 미리 다 따져 보는 시간을 던다
                result, why[key] = ft.put_back(st, goals[key], watch, say, lambda s: None, tries=2, looks=1)
                if result != "refused" or st.noway or why[key].startswith("원래 자리"):
                    break
        finally:
            st.only = None
        if result == "halted" or watch():
            say(f"[{NAMES[key]}] 멈춤: {why[key]}")
            return "halted"
        return result

    def hides(key: str) -> bool:
        """여기 두면 아직 옮길 다른 것이 가리는지."""
        o = _other(key)
        still = next(iter(table.got[o]), None) if o in left and o not in stuck else None
        return still is not None and _off(still, goals[o]) > near and _hides(_station(table, key), goals[key], still)

    try:
        for st in was:                                            # 실물에서 확인한 그대로: 모델 없이 잰 자리로
            st.policy, st.whole, st.search = None, False, False
        b = table.bottle                                          # 붓지 않고 옮기기만 하므로, 비뚤게 잡혀도 단단히 쥐었으면 옮긴다. 놓을 때 책상에 누르지 않는다
        b.cfg["side"]["drop"] = C["memory"]["drop"]
        b.cfg["things"][b.key]["hold"] = [b.cfg["things"][b.key]["hold"][0], C["memory"]["hold"]]
        while set(left) - stuck:
            table.survey([], ways=False)
            todo = [k for k in left if k not in stuck]
            todo = [k for k in todo if not hides(k)] or todo[:1]  # 가리지 않는 것부터. 서로 가리면 그냥 앞의 것부터 (전에는 아무것도 못 옮기고 끝없이 돌았다)
            for k in todo:
                result = put(k)
                if result == "halted":
                    return False
                if result in ("returned", "already"):
                    say(f"[{NAMES[k]}] 됨: {why[k]}")
                    left.remove(k)
                    if result == "returned":
                        stuck.clear()
                        break                                     # 자리가 바뀌었다. 가리는지 다시 본다
                else:
                    stuck.add(k)
        for k in left:
            say(f"[{NAMES[k]}] 못 옮김: {why[k]}")
            if tell:
                tell(cannot(NAMES[k], why[k]))
        return True
    finally:
        for st, (policy, whole, search, side, hold) in was.items():
            st.policy, st.whole, st.search, st.cfg["things"][st.key]["hold"] = policy, whole, search, hold
            st.cfg["side"].clear()
            st.cfg["side"].update(side)


def cannot(name: str, why: str) -> str:
    """소리로 할 말. 이유는 첫 문장만, 괄호 안의 숫자는 뺀다 (화면의 글에는 다 있다)."""
    short = re.sub(r"\s*\([^)]*\)", "", why).split(". ")[0].strip(" .")
    return f"{name}은 되돌릴 수 없어요. {short}"
