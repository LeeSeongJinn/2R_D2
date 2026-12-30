"""물건 하나의 자리와 방향 재기 (옆에서 잡기, 위에서 잡기). 홈에서 한 번, 가까이 가서 한 번 더 잰다. 로봇에 명령하지 않는다. 길이 m, 각도 rad.

가운데는 팀의 objects.locate가 뚜껑으로 재고, 방향은 몸통 옆면의 깊이 점에 네모를 맞춰 구한다 (square).
네모난 어깨가 있는 병은 윗면(어깨, 뚜껑은 뺌)의 점으로도 잰다 (top_square). 어느 것을 쓸지는 record.yaw_from (2026-12-28). 높이는 record.size_from_depth면 깊이로 재고, 아니면 자로 잰 값(side.yaml height)을 쓴다.
몸통 폭은 재지 않는다. 정해진 물건이라 자로 잰 half를 쓴다.
"""
from __future__ import annotations

import copy
import math

import cv2
import numpy as np

from bedside_core.safety import body, joint_path
from bedside_core.korean import josa
from bedside_perception import objects
from bedside_robot.side_pick import Spot, grip_z
from bedside_robot.top_pick import from_top, grasp_z


class NotYet(RuntimeError):
    """지금은 출발할 수 없다. 사람에게 보여 줄 이유."""


class Unseen(NotYet):
    """안 보이거나 화면 끝에 걸렸다. 카메라를 옆으로 돌리면 보일 수 있다."""


class Turned(NotYet):
    """선 것을 찾는데 누워 있거나 그 반대다. other: 그 자세로 놓인 것을 잡는 설정의 이름 (없으면 "")."""

    def __init__(self, text: str, other: str = ""):
        super().__init__(text)
        self.other = other


camera_pose = joint_path.camera


def square(xy, side: float, c0, step: float = 2.0) -> tuple:
    """점들이 한 변 side인 네모의 옆면에 놓이는 (각도 0~90도, 어긋남 평균 m). 가운데는 c0 근처에서 조금 옮겨 본다. 튀는 점은 덜 친다."""
    best, h = None, side / 2
    for a in np.radians(np.arange(0, 90, step)):
        u, c = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]), np.array(c0, float)
        for _ in range(12):
            q = (xy - c) @ u
            k = np.argmax(np.abs(q), 1)
            v = q[np.arange(len(q)), k]
            e, move = np.abs(v) - h, np.zeros(2)
            w = 1 / (1 + (e / 0.004) ** 2)
            for j in (0, 1):
                m = k == j
                if w[m].sum() > 5:
                    move[j] = (w[m] * e[m] * np.sign(v[m])).sum() / w[m].sum() * min(1.0, w[m].sum() / (0.15 * w.sum()))
            c = c + u @ move
            if np.abs(move).max() < 1e-5:
                break
        miss = float(np.mean(np.minimum(np.abs(e), 0.01)))
        if best is None or miss < best[1]:
            best = float(a), miss
    return best


LAST: dict = {}       # 마지막 look에서 잰 방향들 {"body": (도, 어긋남 mm) 또는 None, "top": ...}. 비교용 (tools/sim/yaw_compare.py)


def top_square(p, table: float, thing: dict, c0, c: dict):
    """윗면(어깨)의 점으로 잰 (각도 0~90도 rad, 어긋남 m) 또는 None. 홈 자세는 위에서 비스듬히 보므로 수평인 윗면은 네 모서리가 다 보인다.
    어깨 높이(thing.shoulder) 근처의 점에서 가운데 뚜껑(thing.cap_r 안)을 빼고, 돌려 보아 두 축의 폭(2~98%) 합이 가장 작은 각도를 쓴다.
    어긋남 = 그 폭들이 자로 잰 한 변(2*half)에서 벗어난 평균의 절반."""
    if not thing.get("shoulder"):
        return None
    z0, lo, hi = table + thing["shoulder"], *c["top_band"]
    band = p[(p[:, 2] > z0 - lo) & (p[:, 2] < z0 + hi)][:, :2]
    band = band[np.hypot(band[:, 0] - c0[0], band[:, 1] - c0[1]) > thing.get("cap_r", 0.0) + 0.003]
    if len(band) < c["top_points"]:
        return None
    xy = band - np.median(band, 0)

    def widths(a):
        u = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        q = xy @ u
        return np.percentile(q, 98, 0) - np.percentile(q, 2, 0)
    grid = np.radians(np.arange(0, 90, 1.0))
    a = grid[int(np.argmin([widths(g).sum() for g in grid]))]
    fine = a + np.radians(np.arange(-1, 1.01, 0.1))
    a = float(fine[int(np.argmin([widths(g).sum() for g in fine]))]) % (math.pi / 2)
    return a, float(np.abs(widths(a) - 2 * thing["half"]).mean() / 2)


def turn_gap(a: float, b: float) -> float:
    """네모의 두 방향 차이 (rad, 0~45도). 90도마다 같다."""
    d = (a - b) % (math.pi / 2)
    return min(d, math.pi / 2 - d)


def sized(thing: dict, s: Spot) -> dict:
    """잰 자리의 높이를 넣은 물건 설정. z는 가운데, top은 꼭대기다. thing은 고치지 않는다."""
    return {**thing, "height": s.top - s.table}


def inside(shape, keep_px, e: int) -> np.ndarray:
    """믿고 재는 화면 안쪽 (H, W): keep_px의 테두리에서 e 픽셀 들어온 곳."""
    inner = np.zeros(shape, np.uint8)
    cv2.fillPoly(inner, [np.asarray(keep_px, np.int32)], 1)
    return cv2.erode(cv2.copyMakeBorder(inner, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), np.ones((2 * e + 1, 2 * e + 1), np.uint8))[1:-1, 1:-1] > 0


OFF = 0.05        # 테이블 구역(perception.yaml objects.area)에서 이만큼 넘게 벗어나야 다른 책상의 것이다


def on_desk(found: list, depth_m, k, t, pcfg: dict) -> list:
    """찾은 것들에서, 보이는 점이 거의 다 테이블 구역 밖에 있는 것(다른 책상의 컵)을 뺀 것. 거리를 모르거나 걸쳐 있으면 빼지 않는다.
    뒤 책상의 빨간 컵이 화면 위 끝에 잘려 "옆에 있는 컵을 못 쟀어요"로 물을 세 번 거절했다 (실물 2026-12-30 21:04~21:09)."""
    x1, y1, x2, y2 = pcfg["area"]

    def away(f) -> bool:
        p = _points(depth_m, np.asarray(f.mask).astype(bool), k, t)
        out = (p[:, 0] < x1 - OFF) | (p[:, 0] > x2 + OFF) | (p[:, 1] < y1 - OFF) | (p[:, 1] > y2 + OFF)
        return len(p) >= 50 and out.mean() > 0.95
    return [f for f in found if not away(f)]


def look(found: list, depth_m, k, t, label: str, thing: dict, names: dict, keep_px, pcfg: dict, c: dict, yaw=None, alone: bool = True) -> Spot:
    """찾은 물건들(eyes.Seen) → 잡을 물건의 자리. 출발하면 안 되는 상황이면 NotYet. k: (fx, fy, cx, cy), t: camera_pose, c: side.yaml의 record.
    yaw: 몸통이 안 보여 방향을 못 잴 때 대신 쓸 값 (앞서 잰 것). 자리는 뚜껑으로 재므로 그래도 맞다. alone: 다른 물건이 보이면 출발하지 않는다 (시연 녹화)."""
    found = on_desk(found, depth_m, k, t, pcfg)
    name, mine = thing["name"], [s for s in found if s.label == label]
    others = [names.get(s.label, s.label) for s in found if s.label != label]
    if not mine:
        raise Unseen(f"{josa(name, '이가')} 안 보여요")
    if len(mine) > 1:
        raise NotYet(f"{josa(name, '이가')} {len(mine)}개 보여요. 하나만 두세요")
    if others and alone:
        raise NotYet(f"{', '.join(others)}도 보여요. 팔이 지나가니 {name}만 두세요")
    m = np.asarray(mine[0].mask)
    if (m & ~inside(m.shape, keep_px, c["edge_px"])).any():
        raise Unseen(f"{josa(name, '이가')} 화면 끝에 걸려요. 가운데 쪽으로 옮겨 주세요")
    pcfg = copy.deepcopy(pcfg)
    size = pcfg["sizes"][label]
    # 서 있는 모양이 있는 물건만 높이를 깊이로 잴 수 있다. 위에서 잡는 물건은 자로 잰 값을 쓴다
    measuring = c["size_from_depth"] and "standing" in size and not thing.get("ruler")      # ruler: 투명해서 깊이로 높이를 못 재는 것
    if measuring:
        size["standing"].pop("true_height", None)
    elif "height" in thing and thing.get("posture", "standing") == "standing":      # 자로 잰 높이. 눕혀 잡는 설정의 높이를 선 것에 쓰면 섰는지 못 알아본다
        size.get("standing", size)["true_height"] = thing["height"]
    fx, fy, cx, cy = k
    try:
        got, skipped = objects.locate([(label, mine[0].conf, m)], depth_m, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), t, pcfg)
    except objects.NotGraspable as why:
        raise NotYet(str(why)) from why
    if not got:
        raise NotYet(skipped[0][2] if skipped else f"{name}의 거리를 못 쟀어요")
    f = got[0]
    if f.posture != thing.get("posture", "standing"):
        raise Turned(f"{josa(name, '이가')} " + ("누워 있어요. 세워 주세요" if f.posture == "lying" else "서 있어요. 눕혀 주세요"), thing.get("other", ""))
    table = f.z - f.height / 2
    height = f.height if measuring else thing.get("height", f.height)
    if not c["table_z"][0] <= table <= c["table_z"][1]:
        raise NotYet(f"테이블 높이가 이상하게 재졌어요 ({table * 1000:.0f}mm)")
    if from_top(thing):
        top = table + thing["mid"] if "mid" in thing else f.top_z      # 누운 컵은 입구 쪽이 더 높다. 잡는 곳의 높이를 쓴다
        return Spot(f.x, f.y, grasp_z(table, top, thing), f.yaw, top, table)
    if thing.get("round"):
        return Spot(f.x, f.y, grip_z(table, table + height, thing), 0.0, table + height, table)
    p = _points(depth_m, cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, k, t)
    part = p[(p[:, 2] > table + thing["body_z"][0]) & (p[:, 2] < table + thing["body_z"][1])]
    seen, miss = square(part[:, :2], 2 * thing["half"], (f.x, f.y)) if len(part) >= c["body_points"] else (None, 0.0)
    top = top_square(p, table, thing, (f.x, f.y), c) if c.get("yaw_from", "body") != "body" else None
    LAST.clear()
    LAST.update(body=None if seen is None else (seen, miss), top=top, points=(len(part), None))
    side_ok, top_ok = seen is not None and miss <= c["yaw_miss"], top is not None and top[1] <= c["top_miss"]
    if c.get("loose"):                                       # 녹화 (Station.go_around): 방향이 애매해도 덜 어긋난 쪽으로 간다. 앞에 가서 다시 잰다 (2026-12-30 사용자)
        both = [(m / c[k], a) for k, a, m in (("yaw_miss", seen, miss), ("top_miss", *(top or (None, 0.0)))) if a is not None]
        yaw = min(both)[1] if both else 0.0 if yaw is None else yaw
        return Spot(f.x, f.y, grip_z(table, table + height, thing), yaw, table + height, table)
    if top_ok and side_ok and turn_gap(top[0], seen) > c["yaw_agree"]:      # 둘 다 잘 맞는데 서로 다르면 어느 쪽도 믿지 않고 다시 잰다
        raise NotYet(f"{name} 윗면과 옆면으로 잰 방향이 달라요 ({math.degrees(turn_gap(top[0], seen)):.0f}도). 다시 잴게요")
    if top_ok:
        yaw = top[0]
    elif side_ok:
        yaw = seen
    elif yaw is None:
        raise NotYet(f"{name} 몸통이 잘 안 보여요 (점 {len(part)}개)" if seen is None else f"{josa(name, '이가')} 어느 쪽을 보는지 못 쟀어요 (어긋남 {miss * 1000:.1f}mm)")
    return Spot(f.x, f.y, grip_z(table, table + height, thing), yaw, table + height, table)


def again(found: list, depth_m, k, t, label: str, thing: dict, pcfg: dict, c: dict, old: Spot) -> Spot:
    """가까이 간 자리에서 다시 잰 자리. 다른 물건이 보여도 된다 (홈에서 이미 봤다).
    old에서 c["moved"]보다 먼 것은 잘못 본 것으로 친다: 2026-12-24 맞은편에 앉은 사람을 0.95로 병이라고 했다."""
    (h, w), why = depth_m.shape, f"{josa(thing['name'], '이가')} 안 보여요"
    c = {**c, "size_from_depth": False}                 # 높이는 홈에서 잰 것(sized)을 쓴다. 가까이에서는 다시 재지 않는다
    for one in (s for s in found if s.label == label):
        try:
            s = look([one], depth_m, k, t, label, thing, {}, [[0, 0], [w, 0], [w, h], [0, h]], pcfg, c, old.yaw)
        except NotYet as e:
            why = str(e)
            continue
        if math.hypot(s.x - old.x, s.y - old.y) <= c["moved"]:
            return s
        why = f"{josa(thing['name'], '이가')} 너무 멀리 옮겨졌어요"
    raise NotYet(why)


def upright(depth_m, k, t, old: Spot, r: float, label: str) -> list:
    """이름 없이 깊이만으로 찾은 것: old 둘레 r 안에 테이블에서 솟아 있는 가장 큰 덩어리를 label이라고 친 것 (eyes.Seen과 같은 모양). 없으면 빈 목록.
    가까이에서 위에서 보면 인식기가 못 알아보는 물건(뚜껑 연 병)에 쓴다. 크기와 자리는 again()이 똑같이 검사한다."""
    from eyes import Seen
    at = np.zeros((*depth_m.shape, 3))
    at[depth_m > 0] = _points(depth_m, np.ones(depth_m.shape, bool), k, t)
    on = (depth_m > 0) & (np.hypot(at[..., 0] - old.x, at[..., 1] - old.y) < r) & (at[..., 2] > old.table + 0.02) & (at[..., 2] < old.top + 0.03)
    n, blobs, stats, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8))
    if n < 2:
        return []
    i = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    x, y, w, h = stats[i, :4].tolist()
    return [Seen(label, 1.0, [x, y, x + w, y + h], blobs == i)]


def still_there(depth_m, k, t, old: Spot, r: float = 0.045) -> bool:
    """홈에서 잰 자리에 병이 그대로 서 있는지: 병 윗부분 높이에 있는 점의 80% 이상이 그 자리의 r 안에 있다 (r은 네모난 병의 모서리까지).
    투명한 병은 볼 때마다 보이는 부분이 달라 점들의 가운데가 16~33mm 흔들렸다. 실물 사진 2장에서 이 비율은 92%, 100%, 4cm 옮기면 74% 이하."""
    p = _points(depth_m, np.ones(depth_m.shape, bool), k, t)
    p = p[(p[:, 2] > old.table + 0.65 * (old.top - old.table)) & (p[:, 2] < old.top + 0.03)]
    far = np.hypot(p[:, 0] - old.x, p[:, 1] - old.y)
    inside = int((far < r).sum())
    return inside >= 1000 and inside >= 0.8 * int((far < 0.10).sum())


def table_of(found: list, depth_m, k, t, label: str, names: dict, pcfg: dict) -> list:
    """테이블에 있는 물건 모두 (objects.Found). 크기까지 재야 한다. label 말고 하나라도 못 재면 NotYet."""
    found = on_desk(found, depth_m, k, t, pcfg)
    fx, fy, cx, cy = k
    try:
        got, skipped = objects.locate([(s.label, s.conf, np.asarray(s.mask)) for s in found], depth_m, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), t, pcfg)
    except objects.NotGraspable as why:
        raise NotYet(str(why)) from why
    bad = [(n, why) for n, _, why in skipped if n != label and "테이블 구역 밖" not in why and "더 확실한" not in why]
    if bad:
        raise NotYet(f"옆에 있는 {josa(names.get(bad[0][0], bad[0][0]), '을를')} 못 쟀어요 ({bad[0][1]})")
    return got


def scene_of(got: list, names: dict) -> list:
    """저장할 테이블 (memory/episodes.py)."""
    return [{"label": f.label, "name": names.get(f.label, f.label), "posture": f.posture, "conf": round(float(f.conf), 3),
             **{k: round(float(getattr(f, k)), 4) for k in ("x", "y", "z", "length", "width", "height", "yaw")}} for f in got]


def around(got: list, label: str, names: dict, things: dict) -> list:
    """label 말고 테이블에 같이 있는 물건들 (body.Post). 피해서 지나갈 때 쓴다.
    things: side.yaml·top.yaml의 물건들. 몸통이 뚜껑보다 넓은 병과 컵은 자로 잰 폭을 쓴다."""
    out = []
    for f in (f for f in got if f.label != label):
        name, mine = names.get(f.label, f.label), things.get(f.label, {})
        if f.posture == "standing" and "half" in mine and not from_top(mine):
            wide = mine.get("widest", mine["half"]) * (1.0 if mine.get("round") else math.sqrt(2))        # 네모난 병은 어느 쪽을 보는지 모르니 모서리까지
            out.append(body.Post(name, f.x, f.y, wide, 0.0, f.top_z, round=True))
        else:
            out.append(body.Post(name, f.x, f.y, f.length / 2, f.yaw, f.top_z, f.width / 2))
    return out


def _points(depth_m, use, k, t) -> np.ndarray:
    """use인 픽셀들의 자리 (N, 3), 로봇 기준 m."""
    v, u = np.nonzero(use & (depth_m > 0))
    z = depth_m[v, u]
    return np.c_[(u - k[2]) / k[0] * z, (v - k[3]) / k[1] * z, z] @ t[:3, :3].T + t[:3, 3]


def middle(deep: list) -> np.ndarray:
    """이어서 찍은 깊이 그림들의 픽셀마다 가운데 값 (못 잰 0은 뺀다). 한 장의 튀는 깊이로 물건을 잘못 재지 않게."""
    a = np.sort(np.where(np.stack(deep) > 0, np.stack(deep).astype(float), np.inf), axis=0)
    n = np.isfinite(a).sum(0)
    return np.where(n > 0, np.take_along_axis(a, np.maximum(n - 1, 0)[None] // 2, 0)[0], 0.0)


def tall(depth_m, k, t, x: float, y: float, r: float):
    """(x, y) 둘레 r 안에서 가장 높은 곳 (튀는 점은 뺀다). 점이 모자라면 None."""
    p = _points(depth_m, np.ones(depth_m.shape, bool), k, t)
    z = p[np.hypot(p[:, 0] - x, p[:, 1] - y) < r, 2]
    return float(np.percentile(z, 90)) if len(z) >= 30 else None


def standing_at(mask, depth_m, k, t, posts: list) -> bool:
    """찾은 물건이 자리를 이미 아는 것(posts) 가운데 하나인지. 그보다 높이 솟은 것은 그 위에 놓인 다른 물건이다."""
    if not posts:
        return False
    p = _points(depth_m, np.asarray(mask).astype(bool), k, t)
    if not len(p):
        return False
    at = np.array([[*np.median(p[:, :2], axis=0), 0.0]])              # 가운데가 그 자리 바로 위인지. 긴 멀티탭을 원으로 보면 옆의 휴지 갑까지 멀티탭이 된다
    high = float(np.percentile(p[:, 2], 95))
    return any(float(body.distance(at, o)[0]) < 0.03 and high < o.top + 0.02 for o in posts)


def paper(found: list, depth_m, k, t, names: dict, pcfg: dict, c: dict) -> np.ndarray:
    """티슈 갑 위로 나온 휴지인 픽셀 (H, W). 갑에 붙어 솟은 덩어리가 휴지가 닿는 범위(c["paper"]) 안에서 끝날 때만 휴지로 본다.
    조금이라도 그 밖으로 이어지면 (갑에 얹은 손은 팔이 이어진다) 하나도 빼지 않는다. 갑을 못 쟀을 때도."""
    none, p = np.zeros(depth_m.shape, bool), c["paper"]
    try:
        box = [g for g in table_of([s for s in found if s.label == p["label"]], depth_m, k, t, "", names, pcfg)]
    except NotYet:
        return none
    if len(box) != 1:
        return none
    mine, rest = (np.any([none, *[np.asarray(s.mask).astype(bool) for s in found if (s.label == p["label"]) == b]], axis=0) for b in (True, False))
    at = np.zeros((*depth_m.shape, 3))
    at[depth_m > 0] = _points(depth_m, ~none, k, t)
    up = (depth_m > 0) & ~rest & (at[..., 2] > box[0].top_z - p["down"])
    blobs = cv2.connectedComponents((up | mine).astype(np.uint8))[1]
    up &= np.isin(blobs, np.unique(blobs[mine]))
    out = up & ((np.hypot(at[..., 0] - box[0].x, at[..., 1] - box[0].y) > p["reach"]) | (at[..., 2] > box[0].top_z + p["up"]))
    return none if out.sum() > p["spill"] else up & ~out


def beside(mask, depth_m, k, t, s: Spot, thing: dict, c: dict, known=()) -> int:
    """물건 바로 옆에 솟아 있는 점의 수."""
    return len(beside_points(mask, depth_m, k, t, s, thing, c, known))


def beside_points(mask, depth_m, k, t, s: Spot, thing: dict, c: dict, known=()) -> np.ndarray:
    """물건 바로 옆에 솟아 있는 점들: 손이나 다른 물건. 물건 윤곽 언저리는 깊이가 섞이므로 뺀다.
    known: 자리를 아는 것들 (body.Post). 그 점은 세지 않는다."""
    p = _points(depth_m, cv2.dilate(np.asarray(mask).astype(np.uint8), np.ones((c["blur_px"], c["blur_px"]), np.uint8)) == 0, k, t)
    for o in known:
        p = p[body.distance(p, o) > 0.015]
    return p[(np.hypot(p[:, 0] - s.x, p[:, 1] - s.y) < c["around"]) & (p[:, 2] > s.table + 0.03) & (p[:, 2] < s.top + 0.25)]


def covered(img, mask, k, t, table: float, c: dict) -> tuple:
    """책상에서 나무색이 아닌 넓은 자리들의 점 (N, 2) m과, 물건에 가려 못 본 자리의 점. 접시처럼 낮아서 깊이로는 못 보는 것을 찾는다.
    mask: 이미 아는 물건들의 픽셀. 거기 가린 자리는, 보이는 조각들을 이으면 접시일 데만 덮인 것으로 친다 (병에 가린 접시 위에 병을 놓았다. 실물 2026-12-30 13:31).
    그늘은 밝기만 바뀌므로 색조(Lab의 a, b)만 비교한다."""
    g = c["bare"]
    xy = np.stack(np.meshgrid(np.arange(*g["x"], g["cell"]), np.arange(-g["y"], g["y"], g["cell"]), indexing="ij"), -1)
    u = np.round(pixels(np.c_[xy.reshape(-1, 2), np.full(xy[..., 0].size, table)], k, t)).astype(int)
    h, w = img.shape[:2]
    known = cv2.dilate(np.asarray(mask).astype(np.uint8), np.ones((c["blur_px"], c["blur_px"]), np.uint8)) > 0
    ok = (u[:, 0] >= 0) & (u[:, 0] < w) & (u[:, 1] >= 0) & (u[:, 1] < h)
    inside_ = ok.copy()
    ok[ok] = ~known[u[ok, 1], u[ok, 0]]
    behind = np.zeros(len(u), np.uint8)
    if not ok.any():
        return np.empty((0, 2)), np.empty((0, 2))
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(float)[u[ok, 1], u[ok, 0], 1:]
    odd = np.zeros(len(u), np.uint8)
    odd[ok] = np.linalg.norm(lab - np.median(lab, 0), axis=1) > g["chroma"]
    n = max(1, round(g["thin"] / g["cell"]))
    odd = cv2.morphologyEx(odd.reshape(xy.shape[:2]), cv2.MORPH_OPEN, np.ones((n, n), np.uint8))
    behind[inside_ & ~ok] = 1
    behind = behind.reshape(odd.shape)
    # 가린 자리를 건너 이어진 조각들은 한 물건으로 보고 넓이를 센다
    count, group = cv2.connectedComponents(cv2.dilate(odd, np.ones((3, 3), np.uint8)) | behind)
    out = np.zeros_like(odd)
    for i in range(1, count):
        part = (group == i) & (odd > 0)
        if part.sum() * g["cell"] ** 2 <= g["least"]:
            continue
        hull = np.zeros_like(odd)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.argwhere(part)[:, ::-1].astype(np.int32).reshape(-1, 1, 2)), 1)
        out |= part.astype(np.uint8) | (hull & behind)
    return xy[out > 0], xy[(behind > 0) & (out == 0)]


def lumps(mask, depth_m, k, t, s: Spot, thing: dict, c: dict, known=()) -> list:
    """책상에서 솟아 있는데 무엇인지 모르는 덩어리들 (body.Post). 잡을 물건(s)과 known(자리를 아는 것들)은 뺀다. 덩어리는 block 크기의 네모 여러 개로 나눠, 솟은 점이 있는 데만 덮는다."""
    g, me = c["lumps"], body.Post("", s.x, s.y, thing.get("widest", thing["half"]) * (1.0 if thing.get("round") else math.sqrt(2)), 0.0, s.top, round=True)
    p = _points(depth_m, cv2.dilate(np.asarray(mask).astype(np.uint8), np.ones((c["blur_px"], c["blur_px"]), np.uint8)) == 0, k, t)
    (x0, x1), wide, cell = g["x"], g["y"], g["cell"]
    p = p[(p[:, 0] > x0) & (p[:, 0] < x1) & (np.abs(p[:, 1]) < wide) & (p[:, 2] > s.table + 0.03) & (p[:, 2] < s.top + 0.25)]
    for o in (*known, me):
        p = p[body.distance(p, o) > 0.015]
    if len(p) <= c["around_points"]:
        return []
    ij = ((p[:, :2] - [x0, -wide]) / cell).astype(int)
    grid = np.zeros((int((x1 - x0) / cell) + 2, int(2 * wide / cell) + 2), np.uint8)
    grid[ij[:, 0], ij[:, 1]] = 1
    n, lab = cv2.connectedComponents(cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    out, at = [], lab[ij[:, 0], ij[:, 1]]
    for i in range(1, n):
        q = p[at == i]
        if len(q) <= c["around_points"]:
            continue
        out += pieces(q, g["block"], "모르는 물건")
    return out


def pieces(q, block: float, name: str) -> list:
    """점들 (N, 3)을 block 크기의 네모 여러 개(body.Post)로 덮은 것. 전체를 네모 하나로 싸면 휜 덩어리가 옆의 컵까지 덮었다 (실물 2026-12-30 12:02, 틈 -5mm)."""
    out, box = [], np.floor(q[:, :2] / block).astype(int)
    for b in np.unique(box, axis=0):
        r = q[(box == b).all(1)]
        lo, hi = r[:, :2].min(0), r[:, :2].max(0)
        out.append(body.Post(name, *((lo + hi) / 2).tolist(), max(float(hi[0] - lo[0]) / 2, 0.002), 0.0, float(r[:, 2].max()), max(float(hi[1] - lo[1]) / 2, 0.002)))
    return out


def surface(f, depth_m, k, t, table: float, block: float, name: str) -> list:
    """무엇인지는 알지만 크기를 못 잰 물건(f): 보이는 겉면 그대로를 덮은 것 (body.Post). 보이는 점이 적으면 []."""
    p = _points(depth_m, cv2.erode(np.asarray(f.mask).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, k, t)
    p = p[(p[:, 2] > table + 0.02) & (p[:, 2] < table + 0.40)]
    return pieces(p, block, name) if len(p) >= 150 else []


def ahead(depth_m, k, t, tip, r, table: float, thing: dict, others=(), near: float = 0.0, fingers: float = 0.0) -> tuple:
    """손 바로 앞 10cm 안에 서 있는 것: (점의 수, 한쪽 끝, 다른 쪽 끝). 끝은 손끝에서 손가락이 벌어지는 방향으로 잰 m. 깊이만 본다.
    others: 이미 재어 둔 옆 물건들(body.Post). 그 자리에서 near 안의 점은 뺀다. 손가락이 그것에 닿는지는 길 검사가 따로 본다."""
    p = _points(depth_m, np.ones(depth_m.shape, bool), k, t)
    p = p[(p[:, 2] > table + thing["body_z"][0]) & (p[:, 2] < table + thing["body_z"][1])]
    for o in others:
        p = p[body.distance(p, o) > near]
    q = (p - tip) @ r
    x = q[(q[:, 2] > 0.005) & (q[:, 2] < 0.10) & (np.abs(q[:, 0]) < 0.12), 0]
    # 손가락 밖(fingers)에 떨어져 있는 옆 물건은 이 물건이 아니다. 갑이 13~19cm 옆에 있으면 가운데 있는 병을 27~45mm 벗어났다고 했다 (실물 2026-12-30, 7회).
    # 손가락 안쪽에 있거나 물건과 이어져 있는 것은 빼지 않는다. 자리를 아는 옆 물건에 손가락이 닿는지는 길 검사가 본다
    count, edge = np.histogram(x, np.arange(-0.12, 0.1201, 0.005))
    empty = count <= 0.05 * count.max(initial=0)
    for sign in (1, -1) if fingers else ():                  # 녹화만 (Station.goes). 다른 프로그램에서는 옆에 온 손일 수 있어 전처럼 넣고 잰다
        far = np.flatnonzero(empty & (sign * (edge[:-1] + 0.0025) > fingers - 0.010))
        if len(far):
            cut = sign * float(min(sign * (edge[far] + 0.0025)))
            x = x[sign * x < max(sign * cut, 0.0)]
    return (len(x), *np.percentile(x, [1, 99]).tolist()) if len(x) else (0, 0.0, 0.0)


def steady(spots: list, same: float, fold: int = 4) -> Spot:
    """이어서 잰 것들의 평균. 서로 same보다 다르면 NotYet (흔들리거나 잘못 잰 것). fold: 한 바퀴에 같은 모양이 몇 번 나오는지 (네모 4, 긴 물건 2)."""
    xy = np.array([[s.x, s.y] for s in spots])
    apart = float(np.linalg.norm(xy[:, None] - xy[None], axis=-1).max())
    if apart > same:
        raise NotYet(f"잴 때마다 자리가 달라요 ({apart * 1000:.0f}mm). 다시 해 주세요")
    turn = np.exp(1j * fold * np.array([s.yaw for s in spots])).mean()          # 90도(긴 물건은 180도)마다 같은 방향
    z, top, table = (float(np.mean([getattr(s, k) for s in spots])) for k in ("z", "top", "table"))
    return Spot(*xy.mean(0).tolist(), z, float(np.angle(turn) / fold % (2 * math.pi / fold)), top, table)


def typical(spots: list, n: int) -> list:
    """가운데 값에 가장 가까운 n개. 잴 때마다 조금씩 달라도 튄 것을 빼고 쓸 때."""
    xy = np.array([[s.x, s.y] for s in spots])
    return [spots[i] for i in np.argsort(np.linalg.norm(xy - np.median(xy, 0), axis=1))[:n]]


def move_hint(x: float, y: float, area: dict) -> str:
    """놓을 수 있는 곳이면 "", 아니면 어느 쪽으로 옮길지."""
    r, (near, far), cm, out = math.hypot(x, y), area["r"], lambda d: f"{math.ceil(d * 100 - 1e-6)}cm", []
    if r > far:
        out.append("로봇 쪽으로 " + cm(r - far))
    if r < near:
        out.append("로봇에서 멀리 " + cm(near - r))
    if abs(y) > area["y"]:
        out.append(f"로봇에서 봐서 {'오른쪽' if y > 0 else '왼쪽'}으로 " + cm(abs(y) - area["y"]))
    return ", ".join(out)


def outline(area: dict, table: float, n: int = 12) -> np.ndarray:
    """놓아도 되는 곳의 테두리 점들 (N, 3)."""
    (a, b), y = area["r"], np.linspace(-area["y"], area["y"], n)
    ring = np.r_[np.c_[np.sqrt(b * b - y * y), y], np.c_[np.sqrt(a * a - y * y), y][::-1]]
    return np.c_[ring, np.full(len(ring), table)]


def pixels(pts, k, t) -> np.ndarray:
    v = (np.atleast_2d(pts) - t[:3, 3]) @ t[:3, :3]
    return np.c_[v[:, 0] / v[:, 2] * k[0] + k[2], v[:, 1] / v[:, 2] * k[1] + k[3]]
