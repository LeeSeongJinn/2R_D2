"""집은 것(티슈, 물건)을 건네줄 곳(act.yaml give.xyz)으로 가져가 들고 기다린다. 사람이 위로 당기면 열고 홈으로 간다. 길이 m, 각도 rad, 힘 N.

두산 드라이버를 import하지 않는다. 팔은 act_arm.ActArm 또는 act_mock.MockJointArm (open_gripper가 있어야 한다).
이동은 ActRun과 같은 검사(구간 전체 joint_path.check, 힘, 잰 손끝 속도)를 쓴다. 사람 쪽으로 가므로 속도와 힘 한계는
give 값과 act.yaml 값 중 낮은 쪽만 쓴다 (slow_cfg). 검사에 걸리면 고쳐서 가지 않고 그 자리에 멈춘다. 스스로 다시 시작하지 않는다.
실물 미검증.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np

from bedside_core.safety import joint_path

from .act_run import ActRun, Halt, rise

DOWN = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])      # 그리퍼가 수직으로 아래를 봄 (act_run.over의 방향, 돌림 0)


@dataclass
class GiveResult:
    ok: bool
    reason: str
    stage: str = ""            # 어디까지 갔는지: carry(가져가기), wait(기다리기), open(놓기), home(돌아가기)
    released: bool = False     # 그리퍼를 열었는지
    lift_n: float = 0.0        # 기다리는 동안 잰 가장 큰 위로 당김


def slow_cfg(cfg: dict) -> dict:
    """사람 쪽으로 갈 때 쓸 설정. 속도와 힘 한계를 give 값으로 낮춘다 (높이지는 않는다)."""
    g, c = cfg["give"], copy.deepcopy(cfg)
    for k in ("held_speed", "tilt_speed"):                   # 이보다 느린 give의 속도를 쓴다
        c.pop(k, None)
    s, f = c["speed"], c["force"]
    s["joint"] = min(s["joint"], g["joint"])
    for k in (s, s["low"]):                                  # 빈손일 때만 올린 가속도 (side.yaml record.speed)
        k.pop("acc", None)
    for k in (s, s["low"]):
        k["tip"], k["tip_max"] = min(k["tip"], g["tip"]), min(k["tip_max"], g["tip_max"])
    for k in ("down", "travel", "total"):
        f[k] = min(f[k], g["force_n"])
    return c


def reachable(cfg: dict) -> str:
    """잡기 전에 미리 본다: 홈 근처에서 건네줄 곳(아래를 본 자세)에 팔이 닿고 관절·구역 검사를 통과하는지. 괜찮으면 ""."""
    q = joint_path.reach(np.asarray(cfg["start_joints"], float), cfg["give"]["xyz"], DOWN, cfg["limits"]["links"])
    if q is None:
        return "건네줄 곳에 팔이 닿지 않아요 (give.xyz)"
    why = joint_path.check(q, [q], cfg["limits"])
    return f"건네줄 곳이 검사를 통과하지 못해요: {why}" if why else ""


def carry_path(now, cfg: dict, turn: float = 0.0):
    """지금 자세에서 건네줄 곳까지 손끝을 곧게 옮기는 관절 점들 (기울기는 그대로, 손목은 turn만큼 돌린다). 못 가면 이유(str)."""
    pts = joint_path.line(np.asarray(now, float), cfg["give"]["xyz"], cfg["limits"]["links"], turn=turn)
    if not pts:
        return "건네줄 곳까지 곧게 갈 수 없어요"
    return joint_path.check(now, pts, cfg["limits"]) or pts


def home_paths(now, cfg: dict):
    """홈까지 가는 길들 [올라가기..., 홈으로]. tools/act/real_trial.py의 home_paths와 같은 방법. 갈 수 없으면 이유(str)."""
    out = rise(now, cfg)
    if out is None:
        return "여기서는 위로 올라갈 수 없어요"
    end = out[-1][-1] if out else now
    out.append(list(joint_path.split(end, [cfg["start_joints"]], cfg["limits"]["first_jump"] * 0.9)[1:]))
    return out


def wait_lift(arm, cfg: dict, stop_if, base) -> float | None:
    """사람이 위로 lift_n 넘게 당기면 그때의 힘, wait_s 안에 없으면 None. 팔은 움직이지 않는다."""
    g = cfg["give"]
    end, peak = time.monotonic() + g["wait_s"], 0.0
    while time.monotonic() < end:
        stop_if()
        f = np.asarray(arm.force(), float)
        up = float((f[2] - base[2]) * g["up_sign"])
        if not np.isfinite(up):
            raise Halt("힘 센서 값이 이상해요")
        peak = max(peak, up)
        if up >= g["lift_n"]:
            return peak
        time.sleep(cfg["loop"]["poll_s"])
    return None


class Straight:
    """수직으로 잡은 것 (티슈, 충전기): 곧게 옮기고, 놓은 뒤 위로 올라가 홈으로."""
    held = None

    def _clear(self, now, legs, cfg: dict, held=None) -> str:
        """옆의 다른 물건(cfg["others"])이나 금지 구역에 그리퍼·카메라·든 물건이 부딪히는지. 그리퍼 모양을 모르는 설정(티슈)이면 팔 선만 본다."""
        if "body" not in cfg:
            return ""
        from .side_pick import guard
        for leg in legs:
            why = guard(now, leg, cfg, None, held)
            if why:
                return why
            now = leg[-1]
        return ""

    def ready(self, cfg: dict) -> str:
        return reachable(cfg)

    def lifted(self, plan, cfg: dict) -> str:
        """잡으러 가기 전에: 들어 올린 자세(plan.legs["up"]의 끝)에서 건네줄 곳까지, 거기서 홈까지 길이 있는지. 괜찮으면 ""."""
        pts = self.there(plan.legs["up"][-1], cfg)
        back = self.home(pts[-1], cfg) if not isinstance(pts, str) else pts
        return back if isinstance(back, str) else ""

    def there(self, now, cfg: dict):
        """먼저 똑바로 든 다음 (give.over, 높은 것부터) 건네줄 곳으로 (2026-12-31 사용자). 어느 높이로도 안 되면 곧바로."""
        links = cfg["limits"]["links"]
        p = joint_path.frame(np.asarray(now, float), links)[0]
        for z in sorted(cfg["give"].get("over") or (), reverse=True):
            up = joint_path.line(np.asarray(now, float), [p[0], p[1], z], links) if z > p[2] + 0.005 else None
            if up and not (joint_path.check(now, up, cfg["limits"]) or self._clear(now, [up], cfg, self.held)):
                rest = self._across(up[-1], cfg)
                if not isinstance(rest, str):
                    return [*up, *rest]
        return self._across(now, cfg)

    def _across(self, now, cfg: dict):
        """손목이 범위를 벗어나면 옮기면서 조금 돌린다 (give.turns). 아래를 보고 있어 어느 쪽으로 돌아가 있어도 건네는 데는 같다."""
        first = ""
        for turn in cfg["give"]["turns"]:
            pts = carry_path(now, cfg, turn)
            why = pts if isinstance(pts, str) else self._clear(now, [pts], cfg, self.held)
            if not why:
                return pts
            first = first or why
        return first

    def home(self, now, cfg: dict):
        legs = home_paths(now, cfg)
        return legs if isinstance(legs, str) else self._clear(now, legs, cfg) or legs


def give(arm, cfg: dict, watch=lambda: "", say=lambda s: None, waiting=lambda: None, way=None, clear=lambda: "") -> GiveResult:
    """way: 어떤 길로 옮기고 돌아올지. 없으면 Straight, 옆으로 잡은 것은 side_give.Sideways. watch(): 밖에서 멈춰야 할 이유 (정지 명령, 화면 끊김, 사람 감시). waiting(): 들고 기다리기 시작할 때 한 번 (모의에서 당김 흉내).
    clear(): 놓은 뒤 아직 물러나면 안 되는 이유 (손이 가까이 있음). 비켜날 때까지 그 자리에서 기다린다.
    무엇이 잘못되든 먼저 arm.stop()을 부르고 그 자리에 선다."""
    c, r, way = slow_cfg(cfg), GiveResult(False, ""), way or Straight()
    mover = ActRun(c, arm, None, None, watch)          # 이동과 감시(_move, _stop_if)만 빌려 쓴다
    mover.end = time.monotonic() + c["give"]["max_s"]
    try:
        r.stage = "carry"
        why = way.ready(c)
        if why:
            raise Halt(why)
        now = np.asarray(arm.joints(), float)
        pts = way.there(now, c)
        if isinstance(pts, str):
            raise Halt(pts)
        mover._stop_if()
        say("건네줄 곳으로 가요")
        mover.force0 = np.asarray(arm.force(), float)
        mover._move(now, pts)
        r.stage, held = "wait", np.asarray(arm.force(), float)      # 받으라고 알리기 전에 잰다. 알린 뒤에 재면 바로 당긴 힘이 기준에 들어가 당겨도 놓지 않는다
        say("위로 살짝 당기면 놓아요")
        waiting()
        lift = wait_lift(arm, c, mover._stop_if, held)
        if lift is None:
            raise Halt(f"{c['give']['wait_s']:.0f}초 동안 받지 않았어요. 들고 그 자리에 있어요")
        r.lift_n, r.stage = round(lift, 2), "open"
        mover._stop_if()
        arm.open_gripper()
        end = time.monotonic() + c["give"]["after_open_s"]
        while time.monotonic() < end:
            mover._stop_if()
            time.sleep(c["loop"]["poll_s"])
        if arm.width() < c["gripper"]["open_min"]:         # 쥔 채로 물러나면 받던 사람의 손이 끌려간다
            raise Halt("그리퍼가 열리지 않았어요. 그 자리에 있어요")
        r.released = True
        say("놓았어요")
        end, near = time.monotonic() + c["give"]["clear_s"], clear()
        while near:
            mover._stop_if()
            if time.monotonic() > end:
                raise Halt(f"{near}. 물러나지 않고 그 자리에 있어요")
            time.sleep(c["loop"]["poll_s"])
            near = clear()
        r.stage = "home"
        paths = way.home(np.asarray(arm.joints(), float), c)
        if isinstance(paths, str):
            raise Halt(paths)
        tips = [joint_path.pose(q, c["limits"]["links"])[0][2] for p in paths for q in p]
        if tips and min(tips) > c["speed"]["low"]["below"]:            # 이어서 한 번에 간다 (2026-12-31 사용자: 중간에 섰다 가지 않게). 낮은 곳이 있으면 나눠야 거기만 느리다
            paths = [[q for p in paths for q in p]]
        for p in paths:
            now = np.asarray(arm.joints(), float)
            why = joint_path.check(now, p, c["limits"])
            if why:
                raise Halt(why)
            mover.force0 = np.asarray(arm.force(), float)
            mover._move(now, p)
        r.ok, r.reason = True, "건네드렸어요"
    except BaseException as e:                         # 무엇이 잘못되든 먼저 멈춘다
        try:
            arm.stop()
        except Exception as bad:
            r.reason = f"{e} / 정지를 확인하지 못했어요 ({bad}). 비상정지를 누르세요"
            return r
        if not isinstance(e, Exception):
            raise
        try:                                           # 막 여는 중에 멈췄으면, 이미 열렸는지 (받은 것으로 기록해야 한다)
            r.released = r.released or r.stage == "open" and arm.width() >= c["gripper"]["open_min"]
        except Exception:
            r.released = True                          # 모르면 받은 것으로 친다 (마신 양을 적게 세지 않게)
        r.reason = str(e) or type(e).__name__
    return r
