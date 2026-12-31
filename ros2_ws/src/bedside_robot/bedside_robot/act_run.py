"""학습한 모델로 티슈 한 번 뽑기: 멈춰서 본다 → 모델에 묻는다 → 구간 전체를 검사한다 → 움직인다 → 멈춘다, 를 되풀이한다.

두산 드라이버를 import하지 않는다. 팔(arm)이 가져야 할 것:
  joints() rad 6개, width() m, force() N 3개, start_path(points, seconds), moving(), stop() 멈춤 확인까지, close_gripper()
검사에 걸리면 고쳐서 가지 않고 그 자리에 멈춘다. 스스로 다시 시작하지 않는다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np

from bedside_core.safety import joint_path

from .tissue import NoTissue


class Halt(RuntimeError):
    """그만둔 이유."""


class Touch(Halt):
    """무언가에 닿아 멈춤."""


@dataclass
class Result:
    ok: bool
    reason: str
    closed_at: list = field(default_factory=list)      # 그리퍼를 닫은 손끝 위치 (m)
    segments: int = 0
    peak_n: float = 0.0
    aim: list = field(default_factory=list)            # 깊이로 잰 집을 자리: x, y, z, 각도, 티슈 끝, 갑 윗면
    widths: list = field(default_factory=list)         # 닫은 직후와 올린 뒤의 그리퍼 폭 (m)
    trace: list = field(default_factory=list)          # 구간마다: 걸 시간, 가장 큰 힘 변화(구간 안 / 출발 때 대비)와 손끝 속도, 그 한계


def choose(path: np.ndarray, grip: np.ndarray, now, closed: bool, c: dict) -> tuple:
    """답에서 이번에 지나갈 점들과, 그 끝에서 그리퍼를 닫을지. 닫으라는 때가 있으면 거기까지만 간다."""
    n, shut = min(c["use_steps"], len(path)), False
    if not closed:
        k = np.flatnonzero(grip[:n] < 0.5)
        if len(k):
            n, shut = int(k[0]) + 1, True
    out, last = [], np.asarray(now, float)
    for i in sorted(range(n - 1, -1, -c["every"])):
        if np.abs(path[i] - last).max() > c["same"] or not np.isfinite(path[i]).all():
            out.append(path[i])
            last = path[i]
    return out, shut


ABOVE = 0.36      # 손끝이 이보다 낮으면 갑 위에 선 것으로 보고 다음 글(close)로 묻는다 [m]. 녹화는 34.5cm에 선다


def over(now, g, cfg: dict):
    """티슈 바로 위로 옮기며 그리퍼를 수직으로, 손가락을 티슈에 직각으로 돌리는 점들. 갈 수 없으면 None."""
    return next(overs(now, g, cfg), None)


def too_far(now, g, cfg: dict) -> str:
    """티슈 바로 위로 갈 길이 없을 때 할 말. 로봇 쪽으로 얼마나 당기면 되는지 1cm씩 당겨 보며 찾는다 (움직이지 않는다)."""
    far = float(np.hypot(g.x, g.y))
    for by in np.arange(0.01, 0.21, 0.01):
        k = 1 - by / far
        if over(now, replace(g, x=g.x * k, y=g.y * k), cfg):
            return (f"휴지 끝이 로봇에서 {g.x * 100:.0f}cm 앞에 있어 팔이 위에서 닿지 않아요. 갑을 로봇 쪽으로 {by * 100 + 2:.0f}cm 당기거나, "
                    "휴지가 로봇 반대쪽으로 누웠으면 똑바로 세워 주세요")
    return "갈 수 없는 자리예요"


def toward(now, xy, cfg: dict):
    """홈에서 본 갑 쪽으로 aim.turn_z 높이에서 닿는 데까지, 그리퍼를 수직으로 세우고 가는 점들. 바로 위까지 안 닿으면 그 앞에 선다. 길이 없으면 None."""
    links, h = cfg["limits"]["links"], cfg["aim"]["turn_z"] + 0.005
    p, r = joint_path.frame(now, links)
    t = float(np.arctan2(r[1, 0], r[0, 0]))
    flat = np.array([[np.cos(t), np.sin(t), 0], [np.sin(t), -np.cos(t), 0], [0, 0, -1.0]])
    for part in np.arange(1.0, 0.0, -0.05):
        end = np.array([*(p[:2] + (np.asarray(xy, float) - p[:2]) * part), h])
        n = max(1, int(np.ceil(np.linalg.norm(end - p) / 0.02)))
        q, out = np.asarray(now, float), []
        for i in range(1, n + 1):
            q = joint_path.reach(q, p + (end - p) * i / n, flat, links)
            if q is None:
                break
            out.append(q)
        if q is not None and not joint_path.check(now, out, cfg["limits"]):
            return out
    return None


def overs(now, g, cfg: dict):
    """over의 점들을 되는 것마다 하나씩: 지금 높이부터 aim.hover의 낮은 높이로."""
    links, a = cfg["limits"]["links"], cfg["aim"]
    p, r = joint_path.frame(now, links)
    yaw = float(np.arctan2(r[1, 0], r[0, 0]))                   # 손끝 x축이 손가락이 벌어지는 방향
    near = (g.angle - yaw + np.pi / 2) % np.pi - np.pi / 2       # 손가락은 앞뒤가 같아 180도는 같은 방향
    turns = (near, near - np.sign(near or 1.0) * np.pi)          # 가까운 쪽이 관절 범위 밖이면 반대로
    for h, turn in [(h, t) for t in turns for h in [p[2]] + [h for h in a["hover"] if h < p[2] - 0.005]]:
        n = max(1, int(np.ceil(max(abs(turn) / a["turn_step"], np.linalg.norm([g.x - p[0], g.y - p[1], h - p[2]]) / 0.02))))
        q, out = np.asarray(now, float), []
        for i in range(1, n + 1):
            t = yaw + turn * i / n
            flat = np.array([[np.cos(t), np.sin(t), 0], [np.sin(t), -np.cos(t), 0], [0, 0, -1.0]])      # 수직으로 아래를 봄
            q = joint_path.reach(q, p + (np.array([g.x, g.y, h]) - p) * i / n, flat, links)
            if q is None:
                break
            out.append(q)
        if q is not None and not joint_path.check(now, out, cfg["limits"]):
            yield out


def rise(now, cfg: dict):
    """home.z까지 올라가는 길들. 똑바로 올라가고, 멀어서 팔이 안 닿으면 되도록 높이 올린 뒤 로봇 쪽으로 당기며 올라간다.
    이미 높으면 [], 갈 수 없으면 None. 모두 검사를 통과한 길이다."""
    c, h = cfg["limits"], cfg["home"]
    p = joint_path.pose(now, c["links"])[0]
    if p[2] >= h["z"] - 0.002:
        return []
    top = joint_path.line(now, [p[0], p[1], h["z"]], c["links"])
    if top and not joint_path.check(now, top, c):
        return [top]
    r = min(1.0, h["radius"] / float(np.hypot(p[0], p[1])))
    for z in sorted({min(p[2] + h["up"], h["z"]), *(v for v in np.arange(h["clear_z"], h["z"], 0.02) if v > p[2]), max(p[2], h["clear_z"])}, reverse=True):
        first = joint_path.line(now, [p[0], p[1], z], c["links"]) if z > p[2] else [now]
        pull = first and joint_path.line(first[-1], [p[0] * r, p[1] * r, h["z"]], c["links"])
        if pull and not joint_path.check(now, first, c) and not joint_path.check(first[-1], pull, c):
            return [first, pull] if z > p[2] else [pull]
    return None


def plan(path: np.ndarray, grip: np.ndarray, now, closed: bool, cfg: dict, turn_z: float = 0.0) -> tuple:
    """이번 구간을 어디까지 갈지 정해 choose에 넘긴다. 내려가기 전에는 갑 위에서 꼭 한 번 멈춰서 보게 한다."""
    c, links = cfg["loop"], cfg["limits"]["links"]
    n, turn_z = c["far_steps"] if closed else c["use_steps"], turn_z or c["turn_z"]
    if not closed and joint_path.pose(now, links)[0][2] > max(c["look_z"], turn_z):
        n = c["far_steps"]
        if np.isfinite(path[:n]).all():
            low = [i for i in range(min(n, len(path))) if joint_path.pose(path[i], links)[0][2] < turn_z]
            n = max(low[0], 1) if low else n
    return choose(path, grip, now, closed, {**c, "use_steps": n})


class ActRun:
    def __init__(self, cfg: dict, arm, camera, policy, watch=lambda: "", say=lambda s: None, before=lambda text: "", box=None, aim=None):
        """camera(): (BGR 그림, 찍힌 시각 monotonic). watch(): 밖에서 멈춰야 할 이유 (정지 명령, 사람 감시). 없으면 "".
        before(text): 구간을 움직이기 직전에 부른다. 그만둘 이유를 돌려주면 움직이지 않는다.
        box(관절): 갑을 재서, (x, y)가 갑 윤곽 밖으로 몇 m 나갔는지 답하는 함수. 못 찾으면 None. 멈출지 정하는 데만 쓰고 길을 고치지 않는다.
        aim(관절): 깊이로 잰 집을 자리(tissue.Grasp), 못 재면 NoTissue. 있으면 모델은 갑 위까지만 가고 집기는 여기에 맞춘다."""
        self.c, self.arm, self.camera, self.policy, self.watch, self.say, self.before = cfg, arm, camera, policy, watch, say, before
        self.box, self.outside, self.aim = box, None, aim
        self.seen = None                                       # 홈에서 깊이로 잰 갑 가운데 (x, y). 모델이 갑을 놓치면 한 번 여기로 간다. 쓰고 나면 None
        self.hint = None                                       # 홈에서는 안 보이고 옆을 둘러봐서 찾은 갑 가운데 (x, y). 있으면 모델에 묻기 전에 그쪽으로 먼저 간다
        self.tipper = None                                     # tipper(관절, 갑 가운데): 깊이로 잰 휴지 끝 [x, y, z] 또는 None. 위치를 받는 모델에만 쓴다
        self.nearer = None                                     # nearer(Grasp): 끝 대신 집을 자리들 (tissue.nearer). 없으면 끝만 집는다
        self.far = False                                       # 집을 자리가 없어 그만둔 것. 갑 위 높은 곳에 서 있고 아무것도 건드리지 않았다
        self.pressed = False                                   # 무언가에 닿은 채로 서 있다. 다음 움직임은 힘이 풀리는지 보며 떨어지는 것부터 (_ease)
        self.backup, self.cuts = None, 0                       # backup: 모델이 막히면 이어받아 집을 때 쓸 aim. 있으면 막힌 답은 한 번 막히기 전까지만 가서 다시 묻는다
        self.r, self.unseen = Result(False, ""), ""             # unseen: 티슈를 마지막으로 못 잰 이유

    def _tip(self, q):
        return joint_path.pose(q, self.c["limits"]["links"])

    def _stop_if(self) -> None:
        why = self.watch()
        if why:
            raise Halt(why)
        if time.monotonic() > self.end:
            raise Halt("너무 오래 걸려요")

    def _look(self):
        """멈춘 뒤에 찍힌 사진만 쓴다."""
        c = self.c["loop"]
        since = time.monotonic() + c["settle_s"]
        until = since + c["frame_age_s"]
        while True:
            self._stop_if()
            img, t = self.camera()
            if t >= since:
                return img
            if time.monotonic() > until:
                raise Halt("카메라 사진이 오지 않아요")
            time.sleep(c["poll_s"])

    def _joints_at(self) -> tuple:
        """(잰 시각, 관절값). 시각을 모르는 팔이면 읽는 데 걸린 시간의 가운데."""
        if hasattr(self.arm, "joints_at"):
            return self.arm.joints_at()
        a = time.monotonic()
        q = self.arm.joints()
        return (a + time.monotonic()) / 2, q

    def _ease(self, now, points) -> tuple:
        """닿은 채로 서 있다가 처음 force.free만큼 떨어지는 동안. 눌린 힘에서 시작하므로 '처음과의 차이'로는 떨어지는 것과 더 누르는 것을 가릴 수 없다.
        그래서 닿기 전 힘(force0)과의 차이가 줄어드는지를 본다: 평소 한계를 넘은 채로 지금까지 가장 작았던 값보다 force.ease 넘게 커지면 바로 멈춘다. 남은 길 (지금, 점들)을 돌려준다."""
        q = joint_path.split(now, points, 0.02)
        far = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff([self._tip(x)[0] for x in q], axis=0), axis=1))])
        k = min(int(np.searchsorted(far, self.c["force"]["free"])), len(q) - 1)
        ActRun._move(self, now, list(q[1:k + 1]), easing=True)
        return np.asarray(self.arm.joints(), float), list(q[k + 1:])

    def _move(self, now, points, easing: bool = False) -> None:
        if self.pressed:
            self.pressed = False
            now, points = ActRun._ease(self, now, points)
            if not points:
                return
        c, f, least = self.c, self.c["force"], float("inf")
        points = joint_path.even(now, points, c["limits"], c["speed"])
        why = joint_path.check(now, points, c["limits"])             # 실제로 보내는 점들로 한 번 더 검사
        if why:
            raise Halt(why)
        z0, z1 = self._tip(now)[0][2], min(self._tip(p)[0][2] for p in points)
        limit = f["down"] if z1 < z0 and z1 < c["speed"]["low"]["below"] else f["travel"]
        base = np.asarray(self.arm.force(), float)
        zone = joint_path.speed_for(now, points, c["limits"], c["speed"])
        fastest = zone["tip_max"]
        self.arm.acc = None if getattr(self, "held", False) else zone.get("acc")      # 물건을 들었을 때는 늘 real.yaml의 가속도로
        seconds = joint_path.duration(now, points, c["limits"], c["speed"])
        self._stop_if()
        seg = {"to": [round(float(v), 3) for v in self._tip(points[-1])[0]], "s": round(seconds, 2), "push": 0.0, "total": 0.0, "tip": 0.0, "limit": [limit, f["total"], fastest],
               "path": np.round(np.degrees([now, *points]), 2).tolist(), "speeds": [], "forces": []}         # 멈추면 원인을 찾을 수 있게 남긴다
        self.r.trace.append(seg)
        if hasattr(self.arm, "trace"):
            self.arm.trace.append(seg)                   # 집기·건네기·돌아오기가 저마다 다른 ActRun이라, 한 번의 일을 통째로 남기려면 팔에 모은다
        late = max(seconds * 2, 1.5 * self.arm.takes(now, points) if hasattr(self.arm, "takes") else 0.0) + c["loop"]["start_wait_s"]
        t0 = time.monotonic()
        try:
            self.arm.start_path(points, seconds)
        finally:
            self.arm.acc = None
        started, seen_t, seen_p = False, time.monotonic(), self._tip(now)[0]
        while True:
            moving = self.arm.moving()
            started = started or moving
            if not moving and (started or time.monotonic() - t0 > c["loop"]["start_wait_s"]):
                break
            self._stop_if()
            ft = np.asarray(self.arm.force(), float)
            push, total = float(np.linalg.norm(ft - base)), float(np.linalg.norm(ft - self.force0))
            self.r.peak_n = max(self.r.peak_n, total)
            seg["push"], seg["total"] = round(max(seg["push"], push), 2), round(max(seg["total"], total), 2)
            if not seg["forces"] or time.monotonic() - t0 - seg["forces"][-1][0] >= 0.05 or push > limit or total > f["total"]:
                seg["forces"].append([round(time.monotonic() - t0, 2), round(push, 1), round(total, 1)])      # 언제 힘이 튀었는지 (헛멈춤인지 닿은 것인지 가리려고)
            least = min(least, total)
            free = not easing and f.get("open_above") is not None and seen_p[2] >= f["open_above"]      # 손끝이 이보다 높으면 힘으로 멈추지 않는다 (통합 프로그램만. 2026-12-31 사용자)
            if not np.isfinite(total) or not free and (total > max(min(limit, f["total"]), least + f["ease"]) if easing else push > limit or total > f["total"]):
                raise Touch(f"무언가에 닿은 것 같아요 ({max(push, total):.1f}N)")
            if time.monotonic() - seen_t >= 0.1:         # 예상보다 빠르면 멈춘다
                t, q = self._joints_at()
                if time.monotonic() - t > c["loop"]["joints_late_s"]:
                    raise Halt("관절값이 오지 않아요")
                if t - seen_t < 0.05:                    # 아직 새 값이 아니다
                    continue
                p = self._tip(q)[0]
                v = float(np.linalg.norm(p - seen_p)) / (t - seen_t)
                if not np.isfinite(v):
                    raise Halt("관절값이 숫자가 아니에요")
                seg["tip"] = round(max(seg["tip"], v), 3)
                seg["speeds"].append([round(t - t0, 2), round(v * 1000)])
                if v > fastest:
                    raise Halt(f"예상보다 빨리 움직여요 ({v * 1000:.0f}mm/s, 한계 {fastest * 1000:.0f})")
                seen_t, seen_p = t, p
            if time.monotonic() - t0 > late:
                raise Halt("이동이 끝나지 않아요")
            time.sleep(c["loop"]["poll_s"])
        if not np.abs(np.asarray(self.arm.joints()) - points[-1]).max() <= c["loop"]["start_tol"]:      # NaN도 도착이 아니다
            raise Halt("목표에 도착하지 못하고 멈췄어요")

    def _near_box(self, tip) -> None:
        off = float(self.outside(tip[:2])) if self.outside else float("inf")
        if not off <= self.c["gate"]["out_max"]:
            raise Halt(f"갑 밖으로 {off * 1000:.0f}mm 벗어난 곳으로 가려 해요")

    def _close(self) -> None:
        g = self.c["gripper"]
        p, tilt = self._tip(self.arm.joints())
        if p[2] > g["close_z_max"] or tilt > g["close_tilt"]:
            raise Halt(f"티슈가 있을 자리가 아닌데 닫으려 해요 (높이 {p[2]:.3f}m)")
        if self.box:
            self._near_box(p)
        self._stop_if()
        self.r.closed_at = p.tolist()
        self.arm.close_gripper()
        self.r.widths.append(self.arm.width())
        if self.r.widths[-1] <= g["held_width"]:
            raise Halt("빈손이에요")

    def _go(self, points, text: str) -> None:
        """규칙으로 정한 길. 모델의 길과 똑같이 검사하고 묻고 감시한다."""
        now = np.asarray(self.arm.joints(), float)
        why = "갈 수 없는 자리예요" if not points else joint_path.check(now, points, self.c["limits"])
        why = why or self.before(text)
        if why:
            raise Halt(why)
        self.r.segments += 1
        self._move(now, points)
        tip = self._tip(self.arm.joints())[0] * 1000
        self.say(f"{self.r.segments}: {text} ({tip[0]:.0f}, {tip[1]:.0f}, {tip[2]:.0f})mm")

    def _to_seen(self) -> bool:
        """홈에서 본 갑 쪽으로 가서 다시 볼 수 있게 한다. 본 적이 없거나 이미 썼거나 길이 없으면 False (움직이지 않는다)."""
        spot, self.seen = self.seen, None
        points = None if spot is None else toward(self.arm.joints(), spot, self.c)
        if not points:
            return False
        self._go(points, "모델이 갑에서 벗어나 홈에서 본 자리로")
        self._look()                                           # 멈춘 뒤에 찍은 사진이 올 때까지
        return True

    def _whole(self, above, g) -> bool:
        """그 자리로 내려가서 다시 올라올 길까지 있는지 (계산만)."""
        c = self.c["limits"]
        down = joint_path.line(above[-1], [g.x, g.y, g.z], c["links"]) if above else None
        return bool(down) and not joint_path.check(above[-1], down, c) and rise(down[-1], self.c) is not None

    def _try_aim(self, now) -> bool:
        """잴 수 있는 자세면 티슈를 재서 집는다. 아직 멀어서 못 재면 False."""
        a, links = self.c["aim"], self.c["limits"]["links"]
        p, tilt = self._tip(now)
        ready = a["z"][0] <= p[2] <= a["z"][1] and tilt <= a["tilt"]
        why = "" if ready else "갑 위에 바로 서지 못했어요"
        if ready:
            try:
                g = self.aim(now)
            except NoTissue as e:
                why = str(e)
        if why:
            if p[2] < a["turn_z"] + 0.01:                        # 모델이 데려다줄 수 있는 데까지 다 왔다
                if self._to_seen():
                    return self._try_aim(np.asarray(self.arm.joints(), float))
                self.far = True
                raise Halt(why)
            self.unseen = why
            return False
        shift = float(np.hypot(g.x - p[0], g.y - p[1]))
        if shift > a["shift_max"]:
            if p[2] < a["turn_z"] + 0.01:
                if self._to_seen():
                    return self._try_aim(np.asarray(self.arm.joints(), float))
                self.far = True
                raise Halt(f"티슈가 {shift * 100:.0f}cm나 떨어져 있어요")
            self.unseen = f"티슈가 {shift * 100:.0f}cm 떨어져 있어요"
            return False                                         # 아직 멀다. 모델이 더 데려간다
        self.r.aim = [round(float(v), 4) for v in (g.x, g.y, g.z, g.angle, g.peak, g.top)]
        self.say(f"티슈를 찾음 ({g.x * 1000:.0f}, {g.y * 1000:.0f})mm, 갑 위로 {(g.peak - g.top) * 1000:.0f}mm. 모델이 온 자리에서 {shift * 1000:.0f}mm")
        if self.box:
            self.outside = self.box(now)
            if self.outside is None:
                raise Halt("내려가려는데 갑이 보이지 않아요")
        ok = lambda h: not self.box or self.outside((h.x, h.y)) <= self.c["gate"]["out_max"]      # noqa: E731  _near_box와 같은 기준
        above = over(now, g, self.c)
        if self.nearer and not (self._whole(above, g) and ok(g)):                # 끝이 안 닿거나 갑 밖이면, 로봇이 집을 수 있는 가까운 곳
            for h in self.nearer(g):
                way = over(now, h, self.c) if ok(h) else None
                if self._whole(way, h):
                    g, above = h, way
                    self.r.aim = [round(float(v), 4) for v in (g.x, g.y, g.z, g.angle, g.peak, g.top)]
                    self.say(f"끝은 안 닿아서 가까운 쪽을 집습니다 ({g.x * 1000:.0f}, {g.y * 1000:.0f})mm, 갑 위로 {(g.peak - g.top) * 1000:.0f}mm")
                    break
        self.far = not (above and ok(g))                         # 아직 갑 위 높은 곳이고 아무것도 건드리지 않았다
        if not above:
            raise Halt(too_far(now, g, self.c))
        if self.box:
            self._near_box(np.array([g.x, g.y]))
        self._go(above, "티슈 위로 맞추기")
        self._go(joint_path.line(self.arm.joints(), [g.x, g.y, g.z], links), "내려가기")
        self._close()
        ups = self._ups()                                        # 모델에 맡기지 않는다: 2026-12-24 먼 자리에서 옆으로 흔들며 250mm/s로 튀었다
        if ups is None:
            raise Halt("잡았지만 여기서는 위로 올릴 길이 없어요")
        for path, text in zip(ups, ("뽑아 올리기", "당기며 올리기")):
            self._go(path, text)
        return True

    def _ups(self):
        return rise(self.arm.joints(), self.c)

    def _loop(self) -> None:
        c, lc, closed, still = self.c, self.c["loop"], False, 0
        if not np.abs(np.asarray(self.arm.joints()) - c["start_joints"]).max() <= lc["start_tol"]:
            raise Halt("홈 자세가 아니에요")
        if self.arm.width() < c["gripper"]["open_min"]:
            raise Halt("그리퍼가 열려 있지 않아요")
        self.force0 = np.asarray(self.arm.force(), float)
        if self.aim and hasattr(self.box, "center"):             # 홈에서는 갑 전체가 보인다 (2026-12-29: 모델이 컵 위로 가서 갑을 놓침)
            self.seen = np.array(self.box.center) if self.box(np.asarray(self.arm.joints(), float)) else None
            self.say("홈에서 잰 갑: " + ("못 잼" if self.seen is None else f"({self.seen[0] * 1000:.0f}, {self.seen[1] * 1000:.0f})mm"))
        spot = None                                              # 위치를 받는 모델에 줄 자리: 갑 위에서 휴지 끝을 재기 전에는 갑 가운데
        if getattr(self.policy, "place", False):
            mid = self.hint if self.hint is not None else self.box.center if self.box and self.box(np.asarray(self.arm.joints(), float)) else None
            if mid is None:
                raise Halt("홈에서 갑 자리를 재지 못했어요")
            mid = np.array(mid, float)[:2]
            spot = [*mid, self.policy.tissue_z]
        if self.hint is not None:
            self.seen = self.hint
            self._to_seen()
        while self.r.segments < lc["max_segments"]:
            img = self._look()
            now = np.asarray(self.arm.joints(), float)
            if self.aim and not closed and self._try_aim(now):
                closed = True
                if self._lifted():
                    return
                continue
            policy = self.policy
            if hasattr(policy, "step"):                          # 단계마다 글이 다른 모델 (tools/act/convert.py parts의 휴지)
                step, more = "lift" if closed else "reach" if self._tip(now)[0][2] > ABOVE else "close", {}
                if spot is not None:
                    got = self.tipper(now, mid) if self.tipper and not closed else None      # 갑 위에서는 물을 때마다 휴지 끝을 다시 잰다
                    if got:
                        spot = got
                        self.say(f"휴지 끝 ({got[0] * 1000:.0f}, {got[1] * 1000:.0f})mm")
                    more = {"at": tuple(spot)}
                policy = policy.step(step, **more)
            path, grip = policy.ask(img, now, self.arm.width())
            points, shut = plan(path, grip, now, closed, c, c["aim"]["turn_z"] if self.aim else 0.0)
            self.r.segments += 1
            if points:
                why = joint_path.check(now, points, c["limits"])
                if why and self.backup and not closed and not self.cuts:
                    self.cuts += 1
                    cut = next((points[:n] for n in range(len(points) - 1, 0, -1) if not joint_path.check(now, points[:n], c["limits"])), None)
                    if cut:
                        self.say(f"모델의 답 끝이 막혀 있어 그 앞까지만 가서 다시 봅니다 ({why})")
                        points, shut, why = cut, False, ""
                if why:
                    raise Halt(why)
                goal = self._tip(points[-1])[0]
                if self.seen is not None and not closed and goal[2] < c["aim"]["turn_z"] + 0.01 and np.hypot(*(goal[:2] - self.seen)) > c["aim"]["shift_max"]:
                    if self._to_seen():                          # 모델이 갑이 아닌 곳 위로 내려가려 한다
                        continue
                if self.box and not closed and self.outside is None and goal[2] < c["gate"]["below"]:
                    self.outside = self.box(now)
                    if self.outside is None:
                        raise Halt("내려가려는데 갑이 보이지 않아요")
                    self._near_box(goal)
                goal = goal * 1000
                why = self.before(f"손끝을 ({goal[0]:.0f}, {goal[1]:.0f}, {goal[2]:.0f})mm로" + (" 옮긴 뒤 닫기" if shut else ""))
                if why:
                    raise Halt(why)
                self._move(now, points)
            tip = self._tip(self.arm.joints())[0]
            self.say(f"{self.r.segments}: 손끝 {tip[0] * 1000:.0f}, {tip[1] * 1000:.0f}, {tip[2] * 1000:.0f}mm" + (" → 닫기" if shut else ""))
            if shut:
                self._close()
                closed = True
            still = 0 if points or shut else still + 1
            if still >= lc["stuck"]:
                raise Halt("모델이 움직이지 않으려 해요" + (f" ({self.unseen})" if self.unseen and not closed else ""))
            if closed and self._lifted():
                return
        raise Halt("정한 횟수 안에 끝나지 않았어요")

    def _lifted(self) -> bool:
        if self._tip(self.arm.joints())[0][2] < self.c["done_z"]:
            return False
        self.r.widths.append(self.arm.width())
        if self.r.widths[-1] <= self.c["gripper"]["held_width"]:
            raise Halt("올리다가 놓쳤어요")
        return True

    def run(self) -> Result:
        self.end = time.monotonic() + self.c["loop"]["max_s"]
        try:
            self._loop()
            self.r.ok, self.r.reason = True, "티슈를 뽑았어요"
        except BaseException as e:                       # 무엇이 잘못되든 먼저 멈춘다
            try:
                self.arm.stop()
            except Exception as bad:
                self.r.reason = f"{e} / 정지를 확인하지 못했어요 ({bad}). 비상정지를 누르세요"
                return self.r
            if not isinstance(e, Exception):
                raise
            self.r.reason = str(e) or type(e).__name__
        return self.r
