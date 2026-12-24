"""옆에서 잡기: 카메라로 물건을 계속 보며 다가가 → 가까이에서 다시 재고 → 앞에 서고 → 곧게 다가가 멈추고 → 닫고 → 올린다. ROS 없음, 길이 m, 각도 rad.

티슈와 같은 방법이다: 멈춰서 본다 → 남은 길을 다시 만들어 전부 검사한다 → 움직인다. 홈에서 잰 자리만 믿고 갔다가, 그 사이 옮겨진 병을 4.6cm 비껴 빈손으로 닫았다 (2026-12-24 19:35).
팔꿈치는 위, 팔뚝은 아래로, 물건을 보는 방향보다 왼쪽으로 조금(side.turn) 비껴 들어간다. 손은 수평에서 조금(side.tilt) 아래를 본다.
로봇의 왼쪽으로 크게 돌아 들어가는 길은 버렸다: 실물에서 다가가다가 46N으로 멈췄고, 사용자가 그렇게 관절을 돌리지 말라고 했다.
1·2·3번 관절은 홈에서 고르게 돌고, 손목(4·5·6번)은 가는 내내 카메라가 물건을 보게 맞춘다 (시연 사진에 물건이 계속 남는다).
물건 자리는 부를 때마다 카메라로 잰 값이다. 길은 움직이기 전에 전부 만들어 검사하고, 이동과 감시(힘, 속도, 도착, 멈춤)는 ActRun 것을 그대로 쓴다.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import numpy as np

from bedside_core.korean import josa
from bedside_core.safety import body, joint_path

from .act_run import ActRun, Halt, Touch

LEGS = ("far", "front", "near", "up")          # 멀리서 오기, 앞에 서기, 다가가기, 들어 올리기. 돌아올 때는 거꾸로


class NoWay(RuntimeError):
    """이 자리의 물건은 옆에서 잡을 수 없다. 이유."""


class Miss(Halt):
    """길은 다 갔는데 물건을 잡지 못했다."""


@dataclass
class Spot:
    """카메라로 잰 물건. z는 가운데 높이, yaw는 옆면이 베이스 x축에서 돌아간 각도, top은 꼭대기 높이."""
    x: float
    y: float
    z: float
    yaw: float
    top: float
    table: float = -0.005     # 물건 자리의 테이블 높이


@dataclass
class Plan:
    turn: float           # 로봇에서 물건을 보는 방향에서 비껴 들어가는 각도
    tilt: float           # 손이 수평에서 아래로 기운 각도
    grasp: np.ndarray     # 멈춰서 닫을 때의 손끝 자리
    legs: dict            # LEGS마다 관절 점들. 첫 점은 그 구간을 시작하는 자리
    down: np.ndarray      # 내려놓는 자리의 관절
    table: float = -0.005


def merge(act: dict, side: dict) -> dict:
    """act.yaml 위에 side.yaml을 겹친 설정. act는 고치지 않는다."""
    c = copy.deepcopy(act)
    for k, v in side.items():
        if isinstance(v, dict) and isinstance(c.get(k), dict):
            c[k].update(v)                     # limits, force: side.yaml에 적은 것만 바꾼다
        else:
            c[k] = v
    return c


def for_thing(cfg: dict, thing: dict) -> dict:
    """물건 하나에만 쓰는 값(things.<물건>.only)을 겹친 설정. 다른 물건의 값은 바뀌지 않는다."""
    c = copy.deepcopy(cfg)
    for part, v in thing.get("only", {}).items():
        for k, x in v.items():
            c[part][k] = {**c[part][k], **x} if isinstance(x, dict) else x
    return c


def facing(az: float, tilt: float) -> np.ndarray:
    """손끝 방향 (3x3): az 쪽으로, 수평에서 tilt만큼 아래로 본다. 카메라가 위, 손가락은 좌우로 벌어진다."""
    z = np.array([math.cos(az) * math.cos(tilt), math.sin(az) * math.cos(tilt), -math.sin(tilt)])
    x = np.array([-math.sin(az), math.cos(az), 0.0])
    return np.column_stack([x, np.cross(z, x), z])


def _spin(v) -> np.ndarray:
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    x, y, z = np.asarray(v) / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def _between(a, b) -> np.ndarray:
    """방향 a를 b로 옮기는 가장 작은 회전."""
    v, c = np.cross(a, b), float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    return np.eye(3) if s < 1e-12 else _spin(v / s * math.atan2(s, c))


def _angles(m) -> np.ndarray:
    """회전 (3x3) → 회전 벡터 (180도보다 작을 때)."""
    v = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]) / 2
    s = float(np.linalg.norm(v))
    return np.zeros(3) if s < 1e-12 else v / s * math.atan2(s, (np.trace(m) - 1) / 2)


def _shoulder(p, r, links):
    """손끝이 p, 방향이 r일 때의 1·2·3번 관절 (팔꿈치는 위). 닿지 않으면 None."""
    up, a, b, tip = links[0][2] + links[1][2], links[2][2], links[3][2] + links[4][2], links[5][2] + links[6][2]
    w = p - r[:, 2] * tip
    far, h = math.hypot(w[0], w[1]), w[2] - up
    c = (far * far + h * h - a * a - b * b) / (2 * a * b)
    if abs(c) > 1:
        return None
    q3 = math.acos(c)
    return np.array([math.atan2(w[1], w[0]), math.atan2(far, h) - math.atan2(b * math.sin(q3), a + b * math.cos(q3)), q3])


def _wrist(q, r, near) -> np.ndarray:
    """앞의 세 관절이 q일 때 손끝 방향이 r이 되는 4·5·6번 관절. 앞 값(near)과 이어지는 쪽."""
    a, b = q[0], q[1] + q[2]
    m = (np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
         @ np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])).T @ r
    out = []
    for s in (1, -1):
        w = np.array([math.atan2(s * m[1, 2], s * m[0, 2]), s * math.acos(max(-1.0, min(1.0, m[2, 2]))), math.atan2(s * m[2, 1], -s * m[2, 0])])
        out.append(near + (w - near + math.pi) % (2 * math.pi) - math.pi)
    return min(out, key=lambda w: np.abs(w - near).max())


def swing(home, p1, r1, look, links, n: int = 80):
    """home에서 손끝 자리 p1, 방향 r1까지 돌아 들어가는 관절 점 n개. 가는 내내 look(물건 가운데)이 사진에서 고르게 움직인다. 닿지 않으면 None."""
    home, tip = np.asarray(home, float), links[5][2] + links[6][2]
    end = _shoulder(p1, r1, links)
    if end is None:
        return None
    p0, r0 = joint_path.frame(home, links)
    see0, see1 = (r.T @ (look - (p - r[:, 2] * tip)) for p, r in ((p0, r0), (p1, r1)))      # 손목에서 본 물건 방향 (손끝 좌표계)
    see0, see1, w = see0 / np.linalg.norm(see0), see1 / np.linalg.norm(see1), _angles(r0.T @ r1)
    out, near = [], home[3:]
    for i in range(1, n + 1):
        s = i / n
        q = home[:3] + (end - home[:3]) * s
        p, r = joint_path.frame(np.r_[q, home[3:]], links)
        to = look - (p - r[:, 2] * tip)                                                     # 손목 가운데는 앞의 세 관절이 정한다
        r = r0 @ _spin(w * s)
        r = _between(r @ (see0 + (see1 - see0) * s) / np.linalg.norm(see0 + (see1 - see0) * s), to / np.linalg.norm(to)) @ r
        near = _wrist(q, r, near)
        out.append(np.r_[q, near])
    last = joint_path.reach(out[-1], p1, r1, links)                                         # 관절 사이의 몇 mm 어긋남까지 맞춘다
    if last is None or np.abs(last - out[-1]).max() > 0.07:
        return None
    return [*out[:-1], last]


def _paths(spot: Spot, turn: float, tilt: float, cfg: dict, far=None):
    """홈에서 가서 잡아 올리는 길 전부. far(이미 지나온 관절 점들)가 있으면 그 끝에서 이어 간다. 닿지 않는 곳이 있으면 None."""
    s, links, home = cfg["side"], cfg["limits"]["links"], np.array(cfg["start_joints"] if far is None else far[-1], float)
    r1, mid = facing(math.atan2(spot.y, spot.x) + turn, tilt), np.array([spot.x, spot.y, spot.z])
    grasp = mid - r1[:, 2] * s["back"]
    come = swing(home, grasp - r1[:, 2] * s["stand"], r1, mid, links)
    near = come and joint_path.line(come[-1], grasp, links)
    up = near and joint_path.line(near[-1], grasp + [0, 0, s["lift"]], links)
    down = near and joint_path.reach(near[-1], grasp + [0, 0, s["drop"]], r1, links)
    if not up or down is None:
        return None
    come, rest = [home, *come], {"near": [come[-1], *near], "up": [near[-1], *up]}
    if far is not None:
        return Plan(turn, tilt, grasp, {"far": list(far), "front": come, **rest}, down, spot.table)
    tips = [joint_path.pose(q, links)[0] for q in come]
    low = [i for i, p in enumerate(tips) if p[2] < s["split_z"] or np.linalg.norm(p - mid) < s["look"]]
    cut = low[0] - 1 if low else len(come) - 2                                              # come[cut]에서 멈춰 다시 잰다. 거기까지는 높은 길
    if cut < 1:
        return None
    return Plan(turn, tilt, grasp, {"far": come[:cut + 1], "front": come[cut:], **rest}, down, spot.table)


def post_of(spot: Spot, thing: dict) -> body.Post:
    return body.Post(thing["name"], spot.x, spot.y, thing.get("widest", thing["half"]), spot.yaw, spot.top, thing.get("half2", 0.0), thing.get("round", False))


def guard(now, points, cfg: dict, post=None, held=None) -> str:
    """그리퍼·카메라·손목이 테이블, 잡을 물건, 옆의 다른 물건(cfg["others"])에 닿는지. held: 쥔 물건의 점들 (body.in_hand)."""
    s = cfg["side"]
    return body.check(now, points, cfg["limits"]["links"], cfg["body"], s["floor"], post, s["gap"], cfg.get("others", ()), s["space"], held)


def held_by(p: Plan, spot: Spot, thing: dict, links) -> np.ndarray:
    """닫은 뒤 손과 함께 움직이는 물건의 점들."""
    return body.in_hand(body.shell(post_of(spot, thing), spot.table), p.legs["up"][0], links)


def _why_not(p: Plan, post: body.Post, cfg: dict, legs=LEGS) -> str:
    """앞으로 갈 길(legs) 전부의 검사. 들어 올리는 동안은 물건과의 틈을 보지 않는다. 돌아올 때는 같은 길이라 따로 보지 않는다."""
    c, held = cfg["limits"], None
    for name in legs:
        now, points = p.legs[name][0], p.legs[name][1:]
        if name == "up" and cfg.get("others"):
            held = body.in_hand(body.shell(post, p.table), now, c["links"])
        why = joint_path.check(now, points, c) or guard(now, points, cfg, None if name == "up" else post, held)
        if why:
            return why
    return ""


def ways(spot: Spot, s: dict, near=None, free: bool = False) -> list:
    """들어갈 (방향, 기울기)들, 좋은 것부터: 네모난 물건의 옆면에 똑바른 것, side.tilt에서 앞에 적은 것, near(없으면 side.turn)에 가까운 것.
    방향은 side.turn에서 spread 안만 쓰고, 옆면과는 skew까지 비뚤어도 된다. free: 둥근 물건이라 옆면이 없다."""
    quarter, step, near = math.pi / 2, math.radians(5), s["turn"] if near is None else near
    if free:
        n = int(s["spread"] / step + 1e-9)
        return [w[-2:] for w in sorted((k, round(abs(s["turn"] + i * step - near), 6), s["turn"] + i * step, tilt) for i in range(-n, n + 1) for k, tilt in enumerate(s["tilt"]))]
    side = spot.yaw - math.atan2(spot.y, spot.x) - s["turn"]
    first, n = (side + quarter / 2) % quarter - quarter / 2, round(s["skew"] / step)         # side.turn에서 가장 가까운 옆면까지의 각도 (-45~45도)
    out = {(abs(i), k, round(abs(s["turn"] + face + i * step - near), 6), s["turn"] + face + i * step, tilt)
           for face in (first - quarter, first, first + quarter) for i in range(-n, n + 1) if abs(face + i * step) <= s["spread"] + 1e-9
           for k, tilt in enumerate(s["tilt"])}
    return [w[-2:] for w in sorted(out)]


def plan(spot: Spot, thing: dict, cfg: dict, old: Plan | None = None) -> Plan:
    """검사를 모두 통과한 길. old가 있으면 그 far의 끝(지금 선 자리)에서 이어 가는 길. 없으면 NoWay(처음 고른 방향의 이유)."""
    whys = []
    for turn, tilt in ways(spot, cfg["side"], old and old.turn, thing.get("round", False)):
        p = _paths(spot, turn, tilt, cfg, old and old.legs["far"])
        why = _why_not(p, post_of(spot, thing), cfg, LEGS[1:] if old else LEGS) if p else "팔이 닿지 않아요"
        if not why:
            return p
        whys.append(why)
    raise no_way(whys, thing["name"])


def no_way(whys: list, name: str) -> NoWay:
    """못 가는 이유들에서 사람이 풀 수 있는 것을 먼저 말한다: 다른 물건이 막으면 그 물건, 아니면 처음 고른 방향의 이유."""
    block = next((w for w in whys if w.startswith("가는 길에")), "")
    if block:
        return NoWay(f"{block}. 조금 떨어뜨려 주세요")
    return NoWay(f"{whys[0] if whys else '들어갈 방향이 없어요'}. {josa(name, '을를')} 조금 돌리거나 옮겨 주세요")


def widen(cfg: dict, now) -> dict:
    """홈으로 돌아올 때만 쓰는 설정. 사람이 손으로 옮겨 둔 지금 자세의 관절이나 기울기가 범위를 조금(side.outside) 벗어나 있으면 거기까지만 넓힌다."""
    c, now = copy.deepcopy(cfg), np.asarray(now, float)
    m, tilt = c["limits"], joint_path.pose(now, cfg["limits"]["links"])[1]
    lo, hi, most = np.array(m["joint_min"], float), np.array(m["joint_max"], float), min(m["low"]["tilt"], m["high"]["tilt"])
    if max((lo - now).max(), (now - hi).max(), tilt - most) <= c["side"]["outside"]:
        m.update(joint_min=np.minimum(lo, now - 1e-3).tolist(), joint_max=np.maximum(hi, now + 1e-3).tolist())
        for zone in ("low", "high"):
            m[zone] = {**m[zone], "tilt": max(m[zone]["tilt"], tilt + 0.05)}
    return c


def way_home(now, cfg: dict):
    """온 길을 모를 때(프로그램을 다시 켰을 때) 홈까지의 길들 (검사 통과). 낮은 곳이면 먼저 손끝 반대쪽으로 물러난다. 없으면 이유(글)."""
    c, s, now = cfg["limits"], cfg["side"], np.asarray(now, float)
    p, r = joint_path.frame(now, c["links"])
    why = "홈까지 갈 길이 없어요"
    for back in ((s["stand"], s["stand"] / 2, 0.0) if p[2] < s["split_z"] else (0.0,)):
        first = joint_path.line(now, p - r[:, 2] * back, c["links"]) if back else []
        if first is None:
            continue
        legs, at, bad = [first] if first else [], now, ""
        legs.append(list(joint_path.split(first[-1] if first else now, [cfg["start_joints"]], 0.05)[1:]))
        for leg in legs:
            bad = bad or joint_path.check(at, leg, c) or guard(at, leg, cfg)
            at = leg[-1]
        if not bad:
            return legs
        why = bad
    return why


class SideRun(ActRun):
    """Plan 하나를 따라 간다: pick()으로 가서 잡아 올리고 leave()로 내려놓고 온 길로 돌아온다. 문제가 있으면 멈춘 뒤 이유를, 잘 되면 ""를 돌려준다."""

    FRONT, NEAR = "앞에 서기", "곧게 다가가기"

    def __init__(self, cfg: dict, arm, p: Plan, spot: Spot, thing: dict, watch=lambda: "", say=lambda s: None, before=lambda text: "", rec=None, aim=None, ahead=None):
        """rec: 녹화기 (event). aim(관절): 가까이 간 자리에서 다시 잰 Spot, 못 재면 RuntimeError. ahead(관절): 물건이 손가락 사이로 들어올 자리에 없으면 그 이유."""
        super().__init__(cfg, arm, None, None, watch, say, before, aim=aim)
        self.p, self.spot, self.post, self.thing, self.rec, self.ahead = p, spot, post_of(spot, thing), thing, rec, ahead
        self.load = None                                                        # 쥔 물건의 점들 (옆의 다른 물건과 부딪히는지 볼 때)
        self.leg, self.held, self.lost, self.why = "", False, False, None      # 지금 있는 구간, 쥐고 있는지, 올리다 놓쳤는지, 멈춘 이유

    def pick(self) -> str:
        return self._safely(self._pick)

    def leave(self) -> str:
        return self._safely(self._leave)

    def then(self, todo) -> str:
        """들고 있는 동안의 다른 움직임 하나를 같은 감시로."""
        return self._safely(todo)

    def _safely(self, todo) -> str:
        def loop():
            self.why = None
            try:
                todo()
            except Halt as e:
                self.why = e                   # 왜 멈췄는지 (Miss인지) 부른 쪽이 안다
                raise
        self._loop, self.r.ok = loop, False
        self.run()                             # 멈춤과 오류 처리는 ActRun 그대로
        return "" if self.r.ok else self.r.reason

    def _event(self, name: str, **kw) -> None:
        if self.rec:
            self.rec.event(name, **kw)

    def _move(self, now, points) -> None:
        c = self.c
        why = guard(now, points, c, None if self.held else self.post, self.load if self.held else None)
        if why:
            raise Halt(why)
        super()._move(now, points)

    def _to(self, name: str, text: str, look=None) -> None:
        """look: 움직이기 직전에 할 확인. 사람에게 묻는 동안에도 물건이 움직일 수 있어서, 묻고 나서 보고 바로 간다."""
        ask = self.before
        try:
            if look:
                why = ask(text)
                if why:
                    raise Halt(why)
                look()
                self._stop_if()
                self.before = lambda text: ""
            self.leg = name
            self._go(self.p.legs[name][1:], text)
        finally:
            self.before = ask

    def _plan(self, spot: Spot) -> Plan:
        """다시 잰 자리로, 지금까지 온 길에서 이어 가는 길."""
        return plan(spot, self.thing, self.c, self.p)

    def _again(self) -> None:
        """티슈처럼, 가까이 와서 다시 재고 남은 길을 새로 만든다."""
        if not self.aim:
            return
        try:
            spot = self.aim(self.arm.joints())
            p = self._plan(spot)
        except Halt:
            raise
        except RuntimeError as e:              # 못 쟀거나 길이 없다. 아직 아무것도 건드리지 않았으니 온 길로 돌아가면 된다
            raise Miss(str(e)) from e
        moved = math.hypot(spot.x - self.spot.x, spot.y - self.spot.y)
        self.p, self.spot, self.post = p, spot, post_of(spot, self.thing)
        self._event("look", xy=[round(spot.x * 1000, 1), round(spot.y * 1000, 1)], moved=round(moved * 1000, 1))
        self.say(f"가까이에서 다시 잼: ({spot.x * 1000:.0f}, {spot.y * 1000:.0f})mm, 홈에서 잰 자리에서 {moved * 1000:.0f}mm")

    def _in_hand(self) -> None:
        why = self.ahead(self.arm.joints()) if self.ahead else ""
        if why:
            raise Miss(why)

    def _rest(self) -> None:
        end = time.monotonic() + self.c["loop"]["settle_s"]
        while time.monotonic() < end:
            self._stop_if()
            time.sleep(self.c["loop"]["poll_s"])

    def _check_held(self, event: str, why: str) -> None:
        w, (lo, hi) = self.arm.width(), self.thing["hold"]
        self.r.widths.append(w)
        self._event(event, width=round(w * 1000, 1))
        if not lo <= w <= hi:
            raise Miss(f"{why} (그리퍼 폭 {w * 1000:.0f}mm)")

    def _pick(self) -> None:
        name = self.thing["name"]
        if np.abs(np.asarray(self.arm.joints()) - self.c["start_joints"]).max() > self.c["loop"]["start_tol"]:
            raise Halt("홈 자세가 아니에요")
        if self.arm.width() < self.c["gripper"]["open_min"]:
            raise Halt("그리퍼가 열려 있지 않아요")
        self.force0 = np.asarray(self.arm.force(), float)
        self._to("far", f"{name} 쪽으로 가기")
        self._to("front", f"{name} {self.FRONT}", self._again)
        self._to("near", self.NEAR, self._in_hand)
        self._rest()
        why = self.before("그리퍼 닫기")
        if why:
            raise Halt(why)
        self._stop_if()
        self.r.closed_at = self._tip(self.arm.joints())[0].tolist()
        self._event("close")
        self.held, self.load = True, held_by(self.p, self.spot, self.thing, self.c["limits"]["links"])
        self.arm.close_gripper()
        self._check_held("close_done", "빈손이에요")
        self._to("up", "들어 올리기")
        self._rest()
        try:
            self._check_held("lift_done", "올리다가 놓쳤어요")
        except Miss:
            self.lost = True
            raise

    def _back(self, name: str) -> list:
        """그 구간을 시작한 곳까지 온 길을 거꾸로. 가다가 멈췄으면 온 만큼만."""
        leg, now = np.array(self.p.legs[name]), np.asarray(self.arm.joints(), float)
        k = int(np.abs(leg - now).max(1).argmin())
        return list(leg[:k][::-1]) or ([leg[0]] if np.abs(leg[0] - now).max() > self.c["loop"]["start_tol"] else [])

    def _leave(self) -> None:
        if self.lost:                          # 떨어진 물건이 어디 있는지 모른다
            raise Halt(f"놓친 {josa(self.thing['name'], '을를')} 먼저 치워 주세요")
        if self.held:
            if self.leg == "up":
                self._set_down()
            self._stop_if()
            self._event("open")
            self.arm.open_gripper()
            if self.arm.width() < self.c["gripper"]["open_min"]:
                raise Halt("그리퍼가 다 열리지 않았어요")
            self.held = False
            self._rest()
        text = {"near": "물러나기", "front": "올라가기", "far": "홈으로"}
        for name in [n for n in reversed(LEGS[:3]) if self.leg and LEGS.index(n) <= LEGS.index(self.leg)]:
            back = self._back(name)
            if back:
                self._go(back, text[name])
            self.leg = name
        self.leg = ""

    def _set_down(self) -> None:
        back = self._back("up")
        if back:
            try:
                self._go([*back[:-1], self.p.down], "제자리에 내려놓기")
            except Touch:                      # 손에서 조금 미끄러졌으면 바닥이 먼저 닿는다
                self.arm.stop()
                if self._tip(self.arm.joints())[0][2] > self.p.grasp[2] + self.c["side"]["slip"]:
                    raise
        self.leg = "near"
