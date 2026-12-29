"""가져다주기: 휴지 뽑기, 컵 건네기, 물 따라서 건네기, 충전기 건네기. 끝나면 홈으로. 다가가기는 배운 모델(SmolVLA)이 하고, 충전기만 잰 자리로 간다 (배운 모델이 없다)."""
from __future__ import annotations

import copy
import json
import time

import numpy as np

import go_home
import pour_trial as pt
import record_pick as rp
import spot as sp
from bedside_robot import give, side_pick, top_pick
from bedside_robot.act_run import ActRun, Halt
from bedside_robot.side_give import Sideways
from bedside_robot.tissue import nearer

from .settings import C
from .table import JOBS, Table

ROOT, rt = rp.ROOT, rp.rt
HAND = C["hand"]


class BoxRun(ActRun):
    """휴지 뽑기. 다른 물건이 함께 있으므로 움직이기 전마다 그것들에 닿는지도 본다."""

    def __init__(self, *a, shape: dict, **kw):
        """shape: side_pick.guard가 쓰는 설정 (그리퍼 모양, 옆 물건들 others)."""
        super().__init__(*a, **kw)
        self.shape = {**shape, "limits": self.c["limits"]}
        self.broke = False                                       # 움직이는 도중에 멈췄다 (힘, 속도, 정지). 스스로 홈으로 가지 않는다
        self.nearer = lambda g: nearer(self.aim.points, g, self.box.center, self.c["tissue"])

    def _move(self, now, points, easing: bool = False) -> None:
        why = side_pick.guard(now, points, self.shape)
        if why:                                                  # 움직이기 전이다. 아직 아무것도 안 쥐었으면 홈으로 돌아가도 된다
            self.far = self.arm.width() >= self.c["gripper"]["open_min"]
            raise Halt(why)
        self.broke = True
        super()._move(now, points, easing)
        self.broke = False

    def _loop(self) -> None:
        try:
            super()._loop()
        except Halt as e:                                        # 가다가 갑을 놓쳤거나 움직이기 전에 거부한 답이다. 부딪힌 것이 아니고 아직 안 쥐었으면 홈으로 돌아가 다시 찾는다
            self.far = self.far or (str(e) != "사람이 그만둠" and not self.broke and not self.pressed and self.arm.width() >= self.c["gripper"]["open_min"])
            raise


def chosen(text: str) -> list:
    """친 글에서 할 일들, 친 차례대로. 하나라도 모르는 말이면 빈 목록 (움직이지 않는다)."""
    words = text.replace(",", " ").split()
    return list(dict.fromkeys(words)) if words and set(words) <= set(JOBS) else []


def twice(todo, st, say) -> tuple:
    """todo() → (결과, 이유). 홈에 돌아온 실패("missed")면 모델 없이 한 번 더."""
    result, why = todo()
    if result == "missed" and st.policy:
        say(f"{why}. 모델 없이 잰 자리로 한 번 더 합니다")
        was, st.policy = st.policy, None
        try:
            result, why = todo()
        finally:
            st.policy = was
    return result, why


def hand_over(st, say, ask) -> tuple:
    """컵이나 충전기를 집어 건네고, 당기면 놓고, 홈으로 (give.py). 건넬 길이 없으면 제자리에 내려놓는다. 결과는 lift와 같다."""
    hand = give.Straight() if st.kind is top_pick else Sideways()

    def ready(spot, plan) -> str:
        hand.held = side_pick.held_by(plan, spot, st.thing, st.links)
        slow = give.slow_cfg(st.cfg)
        why = hand.ready(slow) or hand.lifted(plan, slow)
        return f"집어도 건네줄 수 없는 자리예요: {why}" if why else ""
    try:
        spot, plan = st.measure(ok=ready)
    except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
        return "refused", str(e)
    run = st.runner(spot, plan, watch=st.watch, say=say, before=lambda text: ask(text) if text.endswith("(모델)") else "")
    run.ok, run.avoid = (lambda p: ready(run.fresh, p)), st.avoid
    why = run.pick()
    if why and (not isinstance(run.why, side_pick.Miss) or run.lost):
        return "halted", why
    if not why:
        hand.held = run.load
        way = hand.there(np.asarray(st.arm.joints(), float), give.slow_cfg(st.cfg))
        if not isinstance(way, str):
            g = give.give(st.arm, st.cfg, st.watch, say, way=hand)
            return ("done", g.reason) if g.ok else ("halted", f"{g.reason} (단계: {g.stage}{', 놓음' if g.released else ''})")
        why = way
    back = run.leave()
    return ("halted", f"{why}. 돌아오다가 멈춤: {back}") if back else ("missed", why)


def lift(st, say, ask) -> tuple:
    """컵을 집어 올렸다가 제자리에 놓고 홈으로. ("done" | "refused" 출발 안 함 | "missed" 홈에 돌아옴 | "halted" 그 자리에 섬, 이유)"""
    try:
        spot, plan = st.measure()
    except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
        return "refused", str(e)
    run = st.runner(spot, plan, watch=st.watch, say=say, before=lambda text: ask(text) if text.endswith("(모델)") else "")
    run.avoid = st.avoid
    why = run.pick()
    if why and (not isinstance(run.why, side_pick.Miss) or run.lost):
        return "halted", why
    back = run.leave()
    if back:
        return "halted", f"{why + '. ' if why else ''}돌아오다가 멈춤: {back}"
    return ("missed", why) if why else ("done", "컵을 들었다가 제자리에 놓았어요")


def run_all(jobs, table: Table, todo: dict, say, ask, home) -> dict:
    """jobs를 차례로. todo[이름]() → (결과, 이유), home() → 홈에 못 간 이유. 결과 {이름: (결과, 이유)}. 멈춰 서면 거기서 끝난다."""
    out = {}
    for name in jobs:
        why = home()
        if why:
            out[name] = ("halted", f"홈으로 가지 못함: {why}")
            return out
        table.survey([name], ways=False)                         # 앞의 일로 물건이 움직였을 수 있다
        if ask(f"{name} 시작"):
            out[name] = ("refused", "사람이 그만둠")
            return out
        else:
            say(f"[{name}] {table.told()}")
            out[name] = todo[name]()
            if out[name][0] == "refused" and "바로 옆에 손" in out[name][1]:
                out[name] = ("refused", table.long_paper() or out[name][1])
        say(f"[{name}] {'됨' if out[name][0] in ('done', 'poured') else '안 됨'}: {out[name][1]}")
        if out[name][0] == "halted":
            return out
    return out


class Jobs:
    hands = False                                                 # True면 집은 것을 사람에게 건네고 홈으로 (main에서 켠다)

    """네 가지 일. 팔과 카메라는 밖에서 받는다 (시험에서는 가짜)."""

    def __init__(self, arm, cam, det, act: dict, cfgs: dict, tissue, table: Table, watch, say, ask, grip: float, box, aim):
        """act: 휴지 설정. cfgs: {"cup", "bottle_open", "charger"}. tissue: 휴지 모델. grip: 휴지를 쥐는 힘 [N]. box, aim: real_trial.box_finder, aimer"""
        self.arm, self.cam, self.det, self.act, self.cfgs, self.tissue, self.table = arm, cam, det, act, cfgs, tissue, table
        self.watch, self.say, self.ask, self.grip, self.box, self.aim = watch, say, ask, grip, box, aim

    whole = False                                              # True면 휴지도 잰 자리에 맞추지 않고 모델이 집는다

    def _use(self, cfg: dict, force: float) -> None:
        self.arm.speed = cfg["speed"]
        if hasattr(self.arm, "g"):
            self.arm.g.g["force_n"] = force

    def home(self, cfg: dict | None = None) -> str:
        self._use(self.act, self.grip)
        if self.watch.why:                                        # go_home은 앞의 정지를 지우고 시작하므로 먼저 본다
            return self.watch.why
        if rt.at_home(self.arm, self.act):
            return ""
        cfg = cfg or self.act
        if go_home.blocked(self.arm, cfg) and not go_home.blocked(self.arm, self.cfgs["cup"]):
            cfg = self.cfgs["cup"]                                # 손이 기운 자세는 휴지 기준의 범위 밖이다. 컵 기준으로 똑같이 검사한다
        return rt.go_home(self.arm, cfg, self.watch)

    search = False                                             # True면 못 찾거나 못 잡았을 때 둘러보고 한 번 더 한다 (main에서 켠다)

    def pull(self) -> tuple:
        result, why = self._pull()
        if self.search and result in ("missed", "refused") and why != "사람이 그만둠" and not self.watch():
            self.say(f"{why}. 홈에서 다시 찾아 한 번 더 합니다")
            self.table.survey(["휴지"], ways=False)
            result, why = self._pull()
        return result, why

    def _pull(self) -> tuple:
        c, cup, hint = copy.deepcopy(self.act), self.cfgs["cup"], None
        self._use(c, self.grip)
        if not rt.see_box(self.cam, self.det, c["gate"]):
            if self.search:
                self.say("휴지 갑이 안 보여 좌우를 둘러봅니다")
                try:
                    hint = self.table.seek_box()
                except rp.Stuck as e:
                    return "halted", f"둘러보다가 멈춤: {e}"
            if hint is None:
                return "refused", "카메라에서 휴지 갑을 찾지 못했어요"
            self.say(f"휴지 갑을 찾음: 앞 {hint[0] * 100:.0f} 왼쪽 {hint[1] * 100:.0f}cm")
        shape = {**cup, "limits": c["limits"], "others": self.table.others}
        run = BoxRun(c, self.arm, self.cam, self.tissue, self.watch, self.say, self.ask, self.box, None if self.whole else self.aim, shape=shape)
        run.hint = hint
        r = run.run()
        with open(ROOT / "logs/integrated_tissue.jsonl", "a", encoding="utf-8") as f:      # 빗나갔을 때 닫은 자리를 보려고 (사진은 남기지 않는다)
            f.write(json.dumps({"t": time.strftime("%F %T"), "whole": self.whole, "ok": r.ok, "why": r.reason, "closed_at": r.closed_at, "widths": r.widths, "aim": r.aim,
                                "box": [[round(float(b.x), 3), round(float(b.y), 3)] for b in self.table.boxes]}, ensure_ascii=False, default=str) + "\n")
        if self.search and not r.ok and r.reason in ("빈손이에요", "올리다가 놓쳤어요") and not run.pressed and not self.watch():
            self.say(f"{r.reason}. 그리퍼를 열고 홈으로 갑니다")
            self.arm.open_gripper()
            run.far = self.arm.width() >= c["gripper"]["open_min"]
        if not r.ok and not run.far:
            return "halted", r.reason
        near = {**c, "side": cup["side"], "body": cup["body"], "others": self.table.others}      # 옆 물건을 피해서
        if r.ok and self.hands:                                   # 건네고, 당기면 놓고, 홈으로 (give.py. 2026-12-29 사용자 요청)
            blocked = give.Straight().there(np.asarray(self.arm.joints(), float), give.slow_cfg(near))
            if not isinstance(blocked, str):
                g = give.give(self.arm, near, self.watch, self.say)
                return ("done", g.reason) if g.ok else ("halted", f"{g.reason} (단계: {g.stage}{', 놓음' if g.released else ''})")
            self.say(f"건네줄 곳으로 갈 길이 없어 홈에서 놓습니다 ({blocked})")
        why = self.home(near)
        if not r.ok:
            return ("halted", f"{r.reason}. 홈으로 가지 못함: {why}") if why else ("missed", r.reason)
        if why:
            return "halted", f"휴지를 뽑았지만 홈으로 가지 못함: {why}"
        self.say(f"휴지를 받아 주세요. {HAND["catch_s"]}초 뒤 놓습니다")
        end = time.monotonic() + HAND["catch_s"]
        while time.monotonic() < end:
            why = self.watch()
            if why:
                return "halted", why
            time.sleep(0.02)
        self.arm.open_gripper()
        return "done", "휴지를 뽑아서 놓았어요 (잡혔는지는 눈으로 보세요)"

    def mug(self) -> tuple:
        c, st = self.cfgs["cup"], self.table.cup
        self._use(c, c["things"]["cup"]["force_n"])
        todo = lambda: (hand_over if self.hands else lift)(st, self.say, self.ask)  # noqa: E731
        st.stuck = ""
        got = todo() if self.whole else twice(todo, st, self.say)
        if self.whole and self.search and got[0] == "missed" and not self.watch():
            self.say(f"{got[1]}. 홈에서 다시 찾아 한 번 더 합니다")
            got = todo()
        return ("halted", st.stuck) if st.stuck else got

    def cable(self) -> tuple:
        """충전기를 위에서 집어 건넨다. 모델 없이 잰 자리로."""
        c, st = self.cfgs["charger"], self.table.charger
        if c.get("blocked"):
            return "refused", c["blocked"]
        self._use(c, c["things"]["charger"]["force_n"])
        st.stuck = ""
        got = hand_over(st, self.say, self.ask)
        if self.search and got[0] == "missed" and not self.watch():
            self.say(f"{got[1]}. 홈에서 다시 찾아 한 번 더 합니다")
            got = hand_over(st, self.say, self.ask)
        return ("halted", st.stuck) if st.stuck else got

    def water(self) -> tuple:
        c = self.cfgs["bottle_open"]
        self._use(c, c["side"]["pour"]["force_n"])
        self.table.bottle.stuck = ""
        got = self.table.trial.once() if self.whole else twice(self.table.trial.once, self.table.bottle, self.say)
        pt.note(*got, self.table.trial, c["side"]["pour"]["angle"])
        if self.table.bottle.stuck:
            return "halted", self.table.bottle.stuck
        if not self.hands or got[0] != "poured":
            return got
        why = self.home()                                         # 따른 컵을 이어서 건넨다 (2026-12-29 사용자 요청)
        if why:
            return "halted", f"따랐지만 홈으로 가지 못함: {why}"
        self.say("따랐어요. 이제 컵을 건넵니다")
        self.table.survey(["컵"], ways=False)
        result, why = self.mug()
        return ("poured", "따르고 컵을 건넸어요") if result == "done" else ("halted", why) if result == "halted" else ("poured", f"따랐지만 컵은 건네지 못함: {why}")
