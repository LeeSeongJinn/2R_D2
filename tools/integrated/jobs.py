"""가져다주기: 휴지 뽑기, 컵 건네기, 물 따라서 건네기, 충전기 건네기. 끝나면 홈으로. 다가가기는 배운 모델(SmolVLA)이 하고, 충전기만 잰 자리로 간다 (배운 모델이 없다)."""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import replace

import numpy as np

import go_home
import pour_record
import pour_trial as pt
import record_pick as rp
import spot as sp
from bedside_robot import give, side_pick, top_pick
from bedside_robot.act_run import ActRun, Halt, joint_path
from bedside_robot.laid_give import Laid, cfg_for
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

    def _close(self) -> None:
        """폭이 얇아도 놓지 않는다: 한 겹짜리 휴지는 물려 있어도 빈손과 같은 0.7mm로 재진다 (실물 2026-12-31, 2회. 녹화는 record_tissue.py가 전날부터 이렇게 한다)."""
        try:
            super()._close()
        except Halt as e:
            if str(e) != "빈손이에요":
                raise
            self.say(f"닫은 폭이 {self.r.widths[-1] * 1000:.1f}mm로 얇습니다. 한 겹일 수 있어 그대로 뽑아 올립니다")

    up = False                                                 # 건네러 갈 길이 있는 높이까지 똑바로 뽑아 올리기로 했다

    def _ups(self):
        """똑바로만 뽑아 올린다. 거기서 바로 건네러 갈 길이 없을 때만 전처럼 로봇 쪽으로 당기며 올린다 (2026-12-31 사용자: 뒤로 가지 않게)."""
        now, lim = np.asarray(self.arm.joints(), float), self.c["limits"]
        p = self._tip(now)[0]
        for z in self.c["give"]["laid"]["lift"]:
            way = joint_path.line(now, [p[0], p[1], z], lim["links"]) if z > p[2] + 0.05 else None
            if way and not joint_path.check(now, way, lim) and not side_pick.guard(now, way, self.shape) and not isinstance(Laid().forward(way[-1], give.slow_cfg({**self.c, **self.shape})), str):
                self.up = True
                return [way]
        return super()._ups()

    def _lifted(self) -> bool:
        """올렸으면 뽑은 것으로 치고 건넨다 (2026-12-31 사용자). 정말 빈손이어도 건네러 간다."""
        if not self.up and self._tip(self.arm.joints())[0][2] < self.c["done_z"]:
            return False
        self.r.widths.append(self.arm.width())
        return True

    ABOVE = (0.38, 0.40, 0.36, 0.345)                            # 이어받을 때 갑 위에서 휴지를 재 볼 손끝 높이 [m]. 잴 수 있는 높이는 act.yaml aim.z

    spot = None                                                # 홈에서 카메라로 잰 갑 가운데 (table.box)

    def _mid(self):
        """갑 가운데: 둘러봐서 찾은 것, 깊이로 잰 것, 홈에서 알아본 것 차례로. 없으면 None."""
        return next((v for v in (self.hint, getattr(self.box, "center", None), self.spot) if v is not None), None)

    def _take_over(self) -> None:
        """갑 위에 손을 똑바로 세우고 휴지를 재서 집는다 (모델이 막혔을 때, 2026-12-31 사용자)."""
        self.aim, self.seen, lim, why = self.backup, None, self.c["limits"], "갑 위로 갈 길이 없어요"
        xy = np.asarray(self._mid(), float)[:2]
        for h in self.ABOVE:
            now = np.asarray(self.arm.joints(), float)
            r = joint_path.frame(now, lim["links"])[1]
            t = math.atan2(r[1, 0], r[0, 0])
            q = joint_path.reach(now, [*xy, h], np.array([[math.cos(t), math.sin(t), 0], [math.sin(t), -math.cos(t), 0], [0, 0, -1.0]]), lim["links"])
            way = [] if q is None else list(joint_path.split(now, [q], 0.05)[1:])
            if not way or joint_path.check(now, way, lim) or side_pick.guard(now, way, self.shape):
                continue
            self._go(way, "휴지 갑 위로")
            self._look()                                         # 멈춘 뒤에 찍은 사진이 올 때까지
            if self._try_aim(np.asarray(self.arm.joints(), float)):
                if not self._lifted():
                    raise Halt("잡았지만 다 올리지 못했어요")
                return
            why = self.unseen or "휴지를 재지 못했어요"
        raise Halt(f"코드가 이어받았지만 집지 못했어요: {why}")

    def _loop(self) -> None:
        try:
            try:
                super()._loop()
            except Halt as e:                                    # 움직이기 전에 거부한 답이고 아직 안 쥐었을 때만 이어받는다
                if (not self.backup or self.broke or self.pressed or self.force0 is None or self.r.closed_at or str(e) == "사람이 그만둠" or self.watch()
                        or self.arm.width() < self.c["gripper"]["open_min"] or self._mid() is None):
                    raise
                self.say(f"모델이 막혀 코드가 이어받습니다 ({e})")
                self._take_over()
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


def straight(st, run, spot, came, say) -> str:
    """run을 홈이 아니라 지금 선 자리(방금 놓은 물건 위, came: 홈에서 거기까지 온 길)에서 출발하게 바꾼다. 갈 길이 없으면 이유 (아직 움직이지 않았다)."""
    now = np.asarray(st.arm.joints(), float)
    way, why = pour_record.PourRecording._across(now, came, run.p.legs["far"], st.cfg, side_pick.post_of(spot, st.thing))
    if way is None:
        return why
    run.p, run.c = replace(run.p, legs={**run.p.legs, "far": way}), {**run.c, "start_joints": now}
    if run.aim:
        again = run.aim

        def aim(q):                                               # 홈에서 하던 손 확인을, 내려가기 전 여기서. 홈에서 본 지 1분이 넘었다
            _, d, _ = st._new(time.monotonic() + st.cfg["loop"]["settle_s"])
            view = ~sp.inside(d.shape, st.keep, 0), d, sp.camera_pose(q, st.links, st.hand, st.tcp)
            known = [side_pick.post_of(spot, st.thing), *st.cfg["others"]]
            if st._crowded(spot, [view], known):
                say(f"원인: {st._cause(spot, view, [], known)}")
                raise sp.NotYet(f"{st.thing['name']} 바로 옆에 손이나 다른 물건이 있어요. 비켜 주세요")
            return again(q)
        run.aim = aim
    return ""


def hand_over(st, say, ask, there=None, came=None) -> tuple | None:
    """there, came이 있으면 홈에 들르지 않고 지금 자리에서 곧장 (there: 앞서 홈에서 잰 자리). 그럴 길이 없으면 움직이지 않고 None.
    컵이나 충전기를 집어 건네고, 당기면 놓고, 홈으로 (give.py). 건넬 길이 없으면 제자리에 내려놓는다. 결과는 lift와 같다."""
    hand = Laid() if st.kind is top_pick else Sideways()

    seen = {}

    def ready(spot, plan) -> str:
        seen.update(spot=spot)
        hand.held = side_pick.held_by(plan, spot, st.thing, st.links)
        slow = give.slow_cfg(st.cfg)
        why = hand.ready(slow) or hand.lifted(plan, slow)
        return f"집어도 건네줄 수 없는 자리예요: {why}" if why else ""
    try:
        spot, plan = st.measure(ok=ready, spot=there)
    except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
        with open(ROOT / "logs/integrated/refused.jsonl", "a", encoding="utf-8") as f:      # 그때 책상을 다시 만들어 볼 수 있게 (2026-12-31)
            f.write(json.dumps({"t": time.strftime("%F %T"), "why": str(e), "spot": seen.get("spot"), "others": st.cfg.get("others", [])}, ensure_ascii=False, default=lambda o: getattr(o, "__dict__", str(o))) + "\n")
        if there:
            say(f"곧장 집을 수 없어 홈에 들릅니다: {e}")
            return None
        return "refused", str(e)
    run = st.runner(spot, plan, watch=st.watch, say=say, before=lambda text: ask(text) if text.endswith("(모델)") else "")
    run.ok, run.avoid = (lambda p: ready(run.fresh, p)), st.avoid
    if there:
        why = straight(st, run, spot, came, say)
        if why:
            say(f"곧장 가는 길이 없어 홈에 들릅니다: {why}")
            return None
    why = run.pick()
    if why and (not isinstance(run.why, side_pick.Miss) or run.lost):
        return "halted", why
    if not why:
        hand.held = run.load
        way = hand.there(np.asarray(st.arm.joints(), float), give.slow_cfg(st.cfg))
        if not isinstance(way, str):
            g = give.give(st.arm, cfg_for(st.cfg) if st.kind is top_pick else st.cfg, st.watch, say, way=hand)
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
            far = table.outside(name)
            out[name] = ("refused", far) if far else todo[name]()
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
        if go_home.blocked(self.arm, cfg):                        # 휴지나 충전기를 눕혀 건네다 멈춘 자세 (laid_give.py)
            laid = cfg_for({**self.act, "side": self.cfgs["cup"]["side"], "body": self.cfgs["cup"]["body"]})
            cfg = cfg if go_home.blocked(self.arm, laid) else laid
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
        if "tissue_box" in self.table.away and not self.table.boxes:
            return "refused", "휴지 갑이 책상 밖에 있어요. 책상 위로 옮겨 주세요"
        if self.table.box is None:                                # 방금 table.survey가 홈에서 본 것. 전에는 YOLOE로 또 봐서, 앞 42cm에 잰 갑을 안 보인다고 했다 (실물 2026-12-31 16:04)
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
        run.spot = None if self.table.box is None else (self.table.box.x, self.table.box.y)
        run.hint, run.force0, run.backup = hint, None, self.aim if self.whole else None
        if getattr(self.tissue, "place", False) and getattr(self.tissue, "tip", False):      # 갑 가운데로 배운 모델(spot-smolvla v1)에는 끝을 주지 않는다
            run.tipper = rt.tipper(self.cam, c)
        r = run.run()
        with open(ROOT / "logs/integrated_tissue.jsonl", "a", encoding="utf-8") as f:      # 빗나갔을 때 닫은 자리를 보려고 (사진은 남기지 않는다)
            f.write(json.dumps({"t": time.strftime("%F %T"), "whole": self.whole, "ok": r.ok, "why": r.reason, "closed_at": r.closed_at, "widths": r.widths, "aim": r.aim,
                                "box": [[round(float(b.x), 3), round(float(b.y), 3)] for b in self.table.boxes]}, ensure_ascii=False, default=str) + "\n")
        if not r.ok and not run.far:
            return "halted", r.reason
        near = {**c, "side": cup["side"], "body": cup["body"], "others": self.table.others}      # 옆 물건을 피해서
        if r.ok and self.hands:                                   # 건네고, 당기면 놓고, 홈으로 (give.py. 2026-12-29 사용자 요청)
            blocked = Laid().there(np.asarray(self.arm.joints(), float), give.slow_cfg(near))
            if not isinstance(blocked, str):
                self.arm.trace = []                               # 건네고 돌아오다 멈추면 구간마다의 힘을 남긴다: 닿은 것인지 헛멈춤인지 (실물 2026-12-31, 홈으로 가다 15.0N)
                g = give.give(self.arm, cfg_for(near), self.watch, self.say, way=Laid())
                if not g.ok:
                    with open(ROOT / "logs/give_stops.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"t": time.strftime("%F %T"), "why": g.reason, "stage": g.stage, "released": g.released, "joints": np.asarray(self.arm.joints(), float).round(4).tolist(),
                                            "trace": self.arm.trace}, ensure_ascii=False, default=str) + "\n")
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
        trial, cup = self.table.trial, self.table.cup
        there = self._cup_first() if self.hands else None        # 모델이 다 하는 방식에서도 곧장 간다 (2026-12-30 사용자)

        def set_down(run) -> str:                                 # 병을 제자리에 놓고 그 위에서 멈춘다. 컵으로 곧장 간다 (2026-12-29 사용자: 홈에 왜 들르나)
            run.short = True
            return run.leave()
        trial.after = set_down if there else None
        try:
            got = trial.once() if self.whole else twice(trial.once, self.table.bottle, self.say)
        finally:
            trial.after = None
        pt.note(*got, self.table.trial, c["side"]["pour"]["angle"])
        if self.table.bottle.stuck:
            return "halted", self.table.bottle.stuck
        if not self.hands or got[0] != "poured":
            return got
        if there:
            self.say("따랐어요. 이제 컵을 건넵니다")
            gave = self._cup_straight(there, trial.run)
            if gave and gave[0] == "done":
                return "poured", "따르고 컵을 건넸어요"
            if gave and gave[0] == "halted":
                return gave
            if gave:
                self.say(f"{gave[1]}. 홈에서 다시 찾아 한 번 더 합니다")
        why = self._back_from(trial.run) if there else ""
        why = why or self.home()                                  # 따른 컵을 이어서 건넨다 (2026-12-29 사용자 요청)
        if why:
            return "halted", f"따랐지만 홈으로 가지 못함: {why}"
        if not there:
            self.say("따랐어요. 이제 컵을 건넵니다")
        self.table.survey(["컵"], ways=False)
        self._know_bottle(trial.run.spot)
        result, why = self.mug()
        return ("poured", "따르고 컵을 건넸어요") if result == "done" else ("halted", why) if result == "halted" else ("poured", f"따랐지만 컵은 건네지 못함: {why}")

    def _back_from(self, run) -> str:
        """병을 놓고 물러난 자리에 서 있으면 병까지 온 길을 거꾸로 홈까지. 낮은 자리라 go_home으로는 못 갈 수 있다. 못 간 이유, 없으면 ""."""
        c = self.cfgs["bottle_open"]
        if np.abs(np.asarray(self.arm.joints(), float) - run.p.legs["far"][-1]).max() > c["loop"]["start_tol"]:
            return ""                                             # 다른 자리다 (이미 홈이거나). home()이 검사하고 간다
        self._use(c, c["side"]["pour"]["force_n"])
        run.short = False
        return run.leave()

    def _know_bottle(self, spot):
        """병 자리(spot)를 컵이 피해 갈 것으로 등록한다. 컵을 보는 사진에서 뚜껑 연 병을 놓치면 병을 손으로 세어 출발하지 않았다 (실물 2026-12-29 21:25).
        손을 보는 범위와 점의 수(side.yaml around, around_points)는 그대로다."""
        post, cup = side_pick.post_of(spot, self.table.bottle.thing), self.table.cup
        if all(math.hypot(o.x - post.x, o.y - post.y) > 0.05 for o in cup.fixed):
            cup.fixed = [*cup.fixed, post]

    def _cup_first(self):
        """따르러 가기 전에 홈에서 잰 컵 자리. 못 재면 None (따른 뒤 홈에 들러 다시 본다)."""
        if not self.table.got["bottle"]:                          # 둘러볼 때 병을 놓쳤다. 병부터 잰다
            try:
                self._know_bottle(self.table.bottle.look())
            except (sp.NotYet, RuntimeError):
                pass                                              # 못 재면 컵은 그대로 본다. 병은 따르러 갈 때 다시 재고, 거기서도 안 되면 출발하지 않는다
        try:
            return self.table.cup.look()
        except (sp.NotYet, RuntimeError) as e:
            self.say(f"컵 자리를 미리 재지 못해, 따른 뒤 홈에 들릅니다: {e}")
            return None

    def _cup_straight(self, there, before) -> tuple | None:
        """병을 놓은 자리 위에서 곧장 컵으로 가서 건넨다. 결과는 hand_over와 같다. 곧장 갈 수 없으면 움직이지 않고 None.
        다가가기를 배운 모델은 홈에서 출발하는 것만 배웠으므로 여기서는 잰 자리로 간다."""
        c, st, put = self.cfgs["cup"], self.table.cup, before.spot
        st.cfg["others"] = [*sp.around(st.table, st.label, st.names, st.all_things), *st.fixed, side_pick.post_of(put, self.table.bottle.thing)]      # 방금 놓은 병도 피해서
        self._use(c, c["things"]["cup"]["force_n"])
        st.stuck, was, st.policy = "", st.policy, None
        try:
            return hand_over(st, self.say, self.ask, there, before.p.legs["far"])
        finally:
            st.policy = was
