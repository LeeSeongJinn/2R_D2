"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다 (--mock 제외). 사람이 비상정지 버튼 옆에서 직접 실행한다.

병을 집어 컵에 붓고 제자리에 놓는 시연을, 자리를 바꿔 가며 녹화한다 (SmolVLA 학습용). 카메라 토픽이 켜져 있어야 한다: CAM_FPS=30 tools/robot/camera_topic.sh

    tools/robot/arm_run.sh tools/act/pour_record.py --mock --auto 2     # 안 움직임: 가짜 팔과 만들어 낸 사진. 임시 폴더에 저장
    tools/robot/arm_run.sh tools/act/pour_record.py --slow --auto 1     # ⚠ 움직임: 천천히 한 번. 처음에는 이것부터
    tools/robot/arm_run.sh tools/act/pour_record.py --many --auto 50    # ⚠ 움직임: 빈손일 때 더 빠르게 (data/vla/pour_many에 따로)
    tools/robot/arm_run.sh tools/act/pour_record.py --auto 50           # ⚠ 움직임: 이번에 50회 스스로 (전에 모은 것은 세지 않는다)

한 회: 홈에서 병과 컵을 재기 → 병 집기 → 붓기 → 제자리에 놓기 → 홈 (여기까지 pour에 저장)
→ (--give일 때만) 컵 집기 → 건네는 자리까지 뻗어 잠깐 들고 있기 (give에 따로 저장) → 컵과 병을 새 자리로 옮기기 (저장 안 함).
저장하는 곳: data/vla/pour/<시각>/ (형식은 bedside_vla/record.py). 다시 실행하면 이어서 모은다.
움직이는 동안 멈추기: 비상정지, Ctrl+C, 카메라 창에서 스페이스나 글자 키. 부딪히는 것 말고는 막지 않는다: 모르는 것은 피해 가고, 손이 있어도 멈추지 않는다 (2026-12-30 사용자). 사람 감시가 없으므로 팔이 닿는 곳에 아무도 없을 때만 쓴다.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pour_trial as pt  # noqa: E402

from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot.side_give import Sideways  # noqa: E402

rp, rt, sp, side_pick, ROOT = pt.rp, pt.rt, pt.sp, pt.side_pick, pt.ROOT


def cup_config(mode: str, slow: bool) -> dict:
    """컵을 옮길 때의 설정 (컵 녹화와 같다)."""
    from fetch_server import zones
    files = [rp.load_config(rp.config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")]
    cfg = rp.top_pick.setup(*files, "cup", moves=mode == "real")
    zones(cfg, "mock" if mode == "mock" else "real")
    cfg["speed"] = rt.pick_speed(cfg["speed"], slow)
    cfg["side"]["back"] = cfg["record"]["pour"]["cup_back"]
    cfg["record"]["auto"]["y"] = cfg["record"]["pour"]["cup_y"]
    return cfg


def quick(cfg: dict) -> dict:
    """--many의 속도: 빈손일 때는 컵 녹화와 같게 (record.speed), 물건을 들고 옮길 때는 pour.held, 기울이고 세울 때는 전과 같게. 길은 가장 짧은 것. 멈추는 한계는 그대로다."""
    was, held = cfg["speed"], cfg["record"]["pour"]["held"]
    cfg["tilt_speed"], cfg["held_speed"] = was, {**was, **held, "low": {**was["low"], **held["low"]}}
    rp.quicker(cfg)
    cfg["side"]["shortest"] = cfg["record"]["shortest"]
    return cfg


class PourRecording:
    def __init__(self, st, cup, root: Path, out: Path = pt.OUT, note=pt.note):
        """st, cup: 병과 컵의 Station (같은 팔과 카메라). root: 녹화를 저장할 폴더."""
        self.st, self.cup, self.c, self.note = st, cup, st.c["pour"], note
        st.root = st.rec.root = root
        cup.watch, cup.go = st.watch, True
        old = [json.loads((d / "meta.json").read_text(encoding="utf-8")) for d in rp.usable(root)]
        st.spots, cup.spots = [m["xy"] for m in old], [m["cup_xy"] for m in old]
        self.trial = pt.Trial(st, lambda text: "", say=lambda s: None, out=out)
        self.trial.rec, self.trial.task = st.rec, self.c["task"]
        self.handing, self.given, self.gives = False, 0, root.with_name(root.name.replace("pour", "give"))      # 부은 뒤 컵을 건네는지, 이번에 모은 건네기 수, 저장할 폴더
        self.turn, self.where = 0, ""                          # 다음에 옮길 것, 멈췄을 때 하던 일
        for one in (st, cup):                                  # 병의 폭 기준(44~64mm)은 뚜껑에 맞춘 것이다. 뚜껑 연 투명한 입구는 41~43mm로 재져 출발을 못 했다 (실물 2026-12-28, 사용자: 검사하지 않는다)
            one.pcfg = copy.deepcopy(one.pcfg)                 # 자리는 가까이에서 다시 재고, 잡은 폭(hold)은 그대로 본다
            one.pcfg["sizes"]["bottle"]["standing"].update(length=[0.0, 0.2], width=[0.0, 0.2])
        for one, other in ((st, "cup"), (cup, "bottle")):
            one.goals = self._near(one, one.goals, other)

    def _near(self, st, goals, other: str):
        """옮겨 놓을 자리 가운데 상대(컵 또는 병)와 붓기 좋은 거리인 것만."""
        def pick(spot, rng) -> list:
            at = [f for f in st.table if f.label == other]
            lo, hi = self.c["gap"]
            some = [(g, [math.hypot(g.x - f.x, g.y - f.y) for f in at]) for g in goals(spot, rng)]
            some = [(g, d) for g, d in some if not self.hides(st, g, other)]
            close = [g for g, d in some if all(lo <= v <= hi for v in d)]
            if not (self.away and other == "cup"):
                return close
            far = [g for g, d in some if all(v > hi for v in d)]      # 컵을 집을 길을 비켜 준다. 그다음 컵이 병 가까이로 온다
            return [*far[:8], *close, *far[8:]]
        return pick

    def hides(self, st, goal, other: str) -> bool:
        """그 자리에 놓으면 홈 화면에서 병과 컵이 겹쳐 보이는지. 어느 쪽이 앞이든 가려지면 재지 못하고, 학습 사진에도 안 보인다 (2026-12-28 사용자)."""
        import cv2
        home, table = sp.camera_pose(np.asarray(st.cfg["start_joints"], float), st.links, st.hand, st.tcp), goal.table

        def shape(post):
            u = np.round(sp.pixels(side_pick.body.shell(post, table), st.k, home)).astype(np.int32)
            m = np.zeros((480, 848), np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(u.reshape(-1, 1, 2)), 1)
            return m
        mine = cv2.dilate(shape(side_pick.post_of(goal, st.thing)), np.ones((2 * self.c["apart_px"] + 1,) * 2, np.uint8))
        seen = sp.around([f for f in st.table if f.label == other], st.label, st.names, st.all_things)
        return any((mine & shape(o)).any() for o in seen)

    stuck = False                                              # 지난번에 컵을 옮기지 못했는지
    away = False                                               # 병을 컵에서 멀리(gap 밖) 놓을지

    def use(self, st) -> None:
        """이 물건을 잡을 때의 속도와 쥐는 힘으로 바꾼다."""
        arm = st.arm
        arm.speed = st.cfg["speed"]
        if hasattr(arm, "g"):
            arm.g.g["force_n"] = st.cfg["side"]["pour"]["force_n"] if st is self.st else st.thing["force_n"]
            arm.g.on_width = lambda m: self.st.rec.width(m * 1000)      # 컵 Station을 만들 때 바뀐 것을 되돌린다

    def _clear(self, st) -> str:
        """이 물건을 잴 수 있을 때까지 몇 번 다시 본다. 한 번 보고 포기해, 잠깐 비친 것 때문에 46회 녹화가 1회 뒤에 끝났다 (실물 2026-12-28 11:32).
        검사 기준은 그대로다: 계속 무언가 있으면 옮기지 않는다. 문제면 이유."""
        a, why = self.st.c["auto"], ""
        for i in range(a["looks"]):
            try:
                st.look()
                return ""
            except (sp.NotYet, RuntimeError) as e:
                why = str(e)
            print(f"  {st.thing['name']} 다시 보기 ({i + 1}/{a['looks']}): {why}", flush=True)
            if st._pause():
                break
        return why

    def shift(self, st, rng, then=None) -> tuple:
        """집어서 새 자리에 놓고 홈으로. (로봇이 멈춰 선 이유, 옮기지 못한 이유). 둘 다 ""이면 옮겼다.
        then: 다음에 옮길 것. 있으면 홈에서 미리 재 두고, 놓은 뒤 높은 곳에서 멈춰 self.ahead에 적는다 (_hop이 이어 간다)."""
        self.use(st)
        why = self._clear(st)
        if why:
            return "", why
        try:
            st.measure()                                       # 지금 자리에서 집을 수나 있는지부터. 아니면 놓을 자리를 하나씩 찾느라 1분을 쓴다
            spot, plan, goal = st._next(rng)
        except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
            return "", str(e)
        there = None
        if then:
            try:
                there = then.look()                            # 손이나 모르는 물건이 옆에 있으면 여기서 걸리고, 홈에 들르는 길로 한다
            except (sp.NotYet, RuntimeError):
                pass
        run = st.runner(spot, plan, watch=st.watch, say=lambda s: None, before=lambda text: "")
        run.avoid = st.avoid
        return self._carry(st, run, goal, then if there else None, there)

    def _carry(self, st, run, goal, then=None, there=None) -> tuple:
        """집어서 goal에 놓고 홈으로 (then이 있으면 높은 곳까지만). 결과는 shift와 같다."""
        why = run.pick()
        if why:
            if not isinstance(run.why, side_pick.Miss) or run.lost:
                return why, ""
            return run.leave() or self._rest_home(st, run), why
        was = run.spot
        why = st._elsewhere(run, goal)
        now = run.spot
        stayed = math.hypot(now.x - was.x, now.y - was.y) < 0.03
        run.short = bool(then) and not stayed
        why = why or run.leave() or ("" if run.short else self._rest_home(st, run))
        if why:
            return why, ""
        if run.short:
            self.ahead = (st, run, then, there)
        if stayed:
            return "", "옮길 길이 없어 제자리에 놓았어요"
        print(f"  {st.thing['name']}을 ({now.x * 100:.0f}, {now.y * 100:.0f})cm로 옮겼습니다", flush=True)
        return "", ""

    ahead = None                                               # (놓은 물건, 그 run, 다음 물건, 홈에서 잰 그 자리): 홈에 가지 않고 높은 곳에 서 있을 때

    def _rest_home(self, st, run) -> str:
        """바로 건너온 길은 홈이 아니라 앞 물건 위에서 끝난다. 거기서 홈까지. 이미 홈이면 아무것도 안 한다. 문제면 이유."""
        if rt.at_home(st.arm, st.cfg):
            return ""
        st.cfg["others"] = [*st.cfg.get("others", ()), side_pick.post_of(run.spot, st.thing)]      # 방금 놓은 것도 피해서 (다음에 홈에서 보면 새로 정한다)
        return st.home()

    def _back_home(self) -> str:
        """높은 곳에서 온 길로 홈까지. 문제면 이유."""
        (_, run, _, _), self.ahead = self.ahead, None
        run.short = False
        return run.leave()

    @staticmethod
    def _across(now, came, there, cfg: dict, post) -> tuple:
        """앞 물건 위(now)에서 다음 물건 앞까지 홈에 들르지 않는 길 가운데 가장 짧은 것 (길, ""). 없으면 (None, 이유).
        곧장 가는 길이 막히면 온 길(came: 홈 → now)을 조금 되돌아갔다가 다음 길(there: 홈 → 물건 앞)의 중간으로 옮겨 탄다. 모두 같은 검사를 거친다."""
        came, there, why, ways = [np.asarray(q, float) for q in came], [np.asarray(q, float) for q in there], "", []
        for a in (0.0, 0.2, 0.4, 0.6, 0.8):                    # 되돌아가는 만큼
            for b in (0.0, 0.2, 0.4, 0.6, 0.8):                # 다음 길의 끝에서 이만큼 앞에 탄다
                back = came[::-1][:1 + round(a * (len(came) - 1))]
                on = there[len(there) - 1 - round(b * (len(there) - 1)):]
                way = [now, *back[1:], *joint_path.split(back[-1] if a else now, [on[0]], 0.05)[1:], *on[1:]]
                ways.append((sum(np.abs(y - x).max() for x, y in zip(way, way[1:])), len(ways), way))
        for _, _, way in sorted(ways, key=lambda w: w[:2]):
            bad = joint_path.check(way[0], way[1:], cfg["limits"]) or side_pick.guard(way[0], way[1:], cfg, post)
            if not bad:
                return way, ""
            why = why or bad
        return None, why

    def _hop(self, rng):
        """홈에 들르지 않고 다음 물건을 옮긴다. 결과는 shift와 같다. 바로 갈 길이 없으면 None (아직 움직이지 않았다)."""
        was, before, st, spot = self.ahead
        at, name = before.spot, was.label
        if not any(f.label == name for f in st.table):
            return None
        st.table = [replace(f, x=at.x, y=at.y, yaw=at.yaw) if f.label == name else f for f in st.table]      # 방금 놓은 자리
        others = st.cfg["others"] = [*sp.around(st.table, st.label, st.names, st.all_things), *st.fixed, *st.rough, *st.lumps]
        print(f"  {st.thing['name']}으로 갈 길을 찾습니다. 잠깐 서 있습니다", flush=True)
        try:
            st.measure(spot=spot)                              # 집을 수나 있는지부터. 아니면 놓을 자리마다 되풀이하느라 병 위에 1분 가까이 서 있었다 (실물 2026-12-28 12:53)
            spot, plan, goal = st._next(rng, spot)
        except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
            print(f"  {st.thing['name']}으로 바로 가지 않고 홈에 들릅니다: {e}", flush=True)
            return None
        now = np.asarray(st.arm.joints(), float)
        way, why = self._across(now, before.p.legs["far"], plan.legs["far"], st.cfg, side_pick.post_of(spot, st.thing))
        if way is None:
            print(f"  {st.thing['name']}으로 바로 가는 길이 없어 홈에 들릅니다: {why}", flush=True)
            return None
        self.use(st)
        run = st.runner(spot, replace(plan, legs={**plan.legs, "far": way}), watch=st.watch, say=lambda s: None, before=lambda text: "")
        run.avoid, run.c = st.avoid, {**st.cfg, "start_joints": now}      # 출발하는 곳이 홈이 아니라 여기다
        if run.aim:
            again = run.aim

            def aim(q):                                        # 홈에서 하던 손 확인을, 내려가기 전 여기서
                _, d, _ = st._new(time.monotonic() + st.cfg["loop"]["settle_s"])
                view = ~sp.inside(d.shape, st.keep, 0), d, sp.camera_pose(q, st.links, st.hand, st.tcp)
                known = [side_pick.post_of(spot, st.thing), *others]
                if not st.goes and st._crowded(spot, [view], known):
                    print(f"  원인: {st._cause(spot, view, [], known)}", flush=True)
                    raise sp.NotYet(f"{st.thing['name']} 바로 옆에 손이나 다른 물건이 있어요. 비켜 주세요")
                got = again(q)
                off = math.hypot(got.x - spot.x, got.y - spot.y)
                self.nudge = f"컵이 {off * 1000:.0f}mm 옮겨졌어요" if st is self.cup and off > self.c["nudged"] else ""
                return got
            run.aim = aim
        self.ahead = None
        return self._carry(st, run, goal)

    def _after(self, run) -> str:
        """부은 병을 제자리에 두지 않고 바로 새 자리에 놓는다 (녹화는 끝났다. 2026-12-28 사용자). 멈춘 이유."""
        st, was = self.st, run.spot
        st.rest = st._apart(st.goals(was, self.rng))
        why = st._elsewhere(run, st.rest[0]) if st.rest else ""
        self.bottle_moved = math.hypot(run.spot.x - was.x, run.spot.y - was.y) >= 0.03
        run.short = self.bottle_moved and self.there is not None
        # 내리기 직전에 손을 다시 보는 검사는 두지 않는다: 투명한 병이 화면 절반을 가려 손은 못 알아보고 헛걸려 멈추기만 했다 (저장 사진 23회로 잼, 2026-12-28 사용자 결정)
        why = why or run.leave()
        if not why and self.bottle_moved:
            print(f"  {st.thing['name']}을 ({run.spot.x * 100:.0f}, {run.spot.y * 100:.0f})cm로 옮겼습니다", flush=True)
            if run.short:
                self.ahead = (st, run, self.cup, self.there)
        return why

    there, bottle_moved, nudge, rng = None, False, "", None    # 붓기 전에 홈에서 잰 컵, 병을 옮겼는지, 컵이 밀렸는지, 난수

    def _then_cup(self, rng) -> tuple:
        """병을 새 자리에 둔 다음: 컵을 옮기고 홈으로. (로봇이 멈춰 선 이유, 컵을 못 본 채인지, 이번 녹화가 나쁜 이유, 하나도 못 옮긴 이유)."""
        self.nudge, done = "", self._hop(rng) if self.ahead else None
        if self.ahead:
            halted = self._back_home()
            if halted:
                return halted, False, "", ""
        seen, bad = True, ""
        if done is None:                                       # 홈에 왔다. 컵을 확인하고 전처럼
            seen, bad = self.cup_after(self.trial.cup)
            if not seen:
                return "", True, bad, ""
            done = self.shift(self.cup, rng)
        elif done[1] and not done[0]:                          # 컵을 집으러 갔다가 못 집고 홈에 왔다
            seen, bad = self.cup_after(self.trial.cup)
        halted, why = done
        self.stuck = bool(why)
        if why:
            print(f"  컵을 옮기지 못함: {why}", flush=True)
        return halted, not seen, bad or self.nudge, "" if self.bottle_moved or not why else f"병과 컵 둘 다: {why}"

    def give(self, rng) -> tuple:
        """부은 컵을 집어 건네는 자리까지 뻗고 잠깐 들고 있는다 (여기까지 따로 녹화). 받는 사람은 없다: 그다음 컵을 새 자리에 놓고 홈으로 (저장 안 함).
        (로봇이 멈춰 선 이유, 컵을 새 자리로 옮기지 못한 이유). 2026-12-28 사용자: 둘로 나눠 저장, 사람 없이."""
        st, rec, c, hand = self.cup, self.st.rec, self.cup.c["give"], Sideways()
        slow = rp.slow_cfg(st.cfg)                             # 사람 쪽으로 갈 때의 속도와 힘 한계 (실제로 건넬 때와 같게)
        self.use(st)
        spot = None

        def ready(at, plan) -> str:
            hand.held = side_pick.held_by(plan, at, st.thing, st.links)
            why = hand.lifted(plan, slow)
            return f"집어도 건네줄 수 없는 자리예요: {why}" if why else ""
        try:
            spot = st.look()
            slow["others"] = st.cfg["others"]                  # 방금 다시 잰 병
            st.rest = st.goals(spot, rng)
            spot, plan = st.measure(ok=ready, spot=spot)
        except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
            return "", str(e)
        t0, keep, rec.root = time.monotonic(), rec.root, self.gives
        rec.begin(task=c["task"], said="", object="give", xy=pt._mm(spot), home_xy=pt._mm(spot), top_z=round(spot.top * 1000, 1), turn=round(math.degrees(plan.turn), 1), tilt=round(math.degrees(plan.tilt), 1),
                  give_xyz=[round(v * 1000) for v in st.cfg["side"]["give"]["xyz"]], hold_s=c["hold_s"], force_n=st.thing["force_n"], speed_tip=st.cfg["speed"]["tip"])
        rec.event("open_done", width=round(st.arm.width() * 1000, 1))
        run = st.runner(spot, plan, watch=st.watch, say=lambda s: None, before=lambda text: "", rec=rec)
        run.ok, run.avoid = (lambda p: ready(run.fresh, p)), st.avoid
        way, why, miss = [], "프로그램 오류", False
        try:
            why = run.pick()
            miss = bool(why) and isinstance(run.why, side_pick.Miss) and not run.lost
            if not why:
                lifted, hand.held = np.asarray(st.arm.joints(), float), run.load
                way = hand.there(lifted, slow)
                if isinstance(way, str):
                    why, miss, way = way, True, []
            if not why:
                normal, run.c = run.c, slow
                why = run.then(lambda: self._hold(run, way, c["hold_s"]))
                run.c = normal
                why = why or self._slipped(st)
        finally:
            rec.meta.update(why=why, xy=pt._mm(run.spot), width_mm=round(run.r.widths[-1] * 1000, 1) if run.r.widths else None)
            rec.end("fail" if why else "success")
            rec.root = keep
        bad = why or ", ".join(rp.check_episode(rec.last))
        self.given += not bad
        print(f"  컵 건네기 {'저장함' if not bad else '못 쓰는 녹화: ' + bad} ({time.monotonic() - t0:.0f}초, 사진 {len(rec.frames)}장)", flush=True)
        if why and not miss:
            return why, ""
        if why:
            return run.leave(), why
        was = run.spot
        why = st._elsewhere(run, st.rest[0]) if st.rest else ""
        if not why and run.spot is was:                        # 옮길 곳이 없다. 뻗은 자리에서 온 길로 되돌아가야 제자리에 내려놓을 수 있다
            why = run.then(lambda: run._go([*way[:-1][::-1], lifted], "온 길로 되돌아가기"))
        now = run.spot
        why = why or run.leave()
        if why:
            return why, ""
        if now is was:
            return "", "옮길 길이 없어 제자리에 놓았어요"
        print(f"  컵을 ({now.x * 100:.0f}, {now.y * 100:.0f})cm에 놓았습니다", flush=True)
        return "", ""

    def _hold(self, run, way, seconds: float) -> None:
        run.force0 = np.asarray(run.arm.force(), float)
        run._go(way, "건네주기")
        run._event("give_hold")
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            run._stop_if()
            time.sleep(run.c["loop"]["poll_s"])

    def _slipped(self, st) -> str:
        """건네는 자리에서도 컵을 쥐고 있는지."""
        w = st.arm.width()
        return "" if st.thing["hold"][0] <= w <= st.thing["hold"][1] else f"건네다가 컵을 놓쳤어요 (그리퍼 폭 {w * 1000:.0f}mm)"

    def homeward(self, wait_s: float = 3.0) -> tuple:
        """회와 회 사이에 홈에서 벗어나 있을 때 홈으로. 시킨 적 없이 움직인 것이라 누가 팔을 잡고 있을 수 있다:
        기다리는 동안 팔이 움직이면 가지 않는다. (가다가 멈춰 선 이유, 가지 않은 이유)."""
        st = self.st
        print(f"⚠ 홈에서 벗어나 있습니다. {wait_s:.0f}초 뒤 스스로 홈으로 갑니다. 팔에서 손을 떼고 비켜 주세요", flush=True)
        if st.arm.width() < st.cfg["gripper"]["open_min"]:
            return "", "그리퍼가 닫혀 있어요. 무엇을 쥐고 있는지 확인해 주세요"
        was, end = np.asarray(st.arm.joints(), float), time.monotonic() + wait_s
        while time.monotonic() < end:
            why = st.watch()
            if why:
                return "", why
            if np.abs(np.asarray(st.arm.joints(), float) - was).max() > 0.005:
                return "", "팔이 움직이고 있어요. 누가 잡고 있거나 다른 프로그램이 움직이는지 확인해 주세요"
            time.sleep(0.05)
        return st.home(), ""

    def next_place(self, rng) -> tuple:
        """부은 뒤 할 일: 컵 건네기(컵이 새 자리로 간다) → 병을 새 자리로. 건네지 못했으면 둘 다 그냥 옮긴다. (로봇이 멈춰 선 이유, 둘 다 못 옮긴 이유)."""
        if not self.handing:
            return self.shuffle(rng)
        halted, why = self.give(rng)
        if halted:
            self.where = "컵 건네기"
            return halted, ""
        if why:
            print(f"  컵: {why}", flush=True)
            return ("", "") if self.st.watch() else self.shuffle(rng)
        if self.st.watch():
            return "", ""
        halted, why = self.shift(self.st, rng)
        if halted:
            self.where = f"{self.st.thing['name']} 옮기기"
        elif why:
            print(f"  {self.st.thing['name']}을 옮기지 못함: {why}", flush=True)
        return halted, ""                                      # 컵은 옮겼으므로 이어 간다

    def shuffle(self, rng) -> tuple:
        """병과 컵을 둘 다 새 자리로 옮긴다 (2026-12-28 사용자. 먼저 옮기는 것은 번갈아).
        먼저 것이 길이 막혀 못 옮겼으면 다른 것을 옮긴 뒤 한 번 더 해 본다. 하나라도 옮겼으면 이어 간다.
        (로봇이 멈춰 선 이유, 둘 다 못 옮긴 이유)."""
        # 병은 늘 컵 가까이 놓여서, 구석의 컵은 병을 옮겨도 길이 막혀 세 회 내내 못 옮겼다 (실물 2026-12-28 12:05~12:12).
        # 컵이 막히면 병을 멀리 치우고 컵을 병 가까이로 옮긴다. 안 되던 컵을 먼저 또 해 보느라 시간을 쓰지도 않는다
        first, second = (self.st, self.cup) if self.turn == 0 or self.stuck else (self.cup, self.st)
        self.turn, moved, whys = 1 - self.turn, set(), []
        for i, st in enumerate((first, second, first)):
            if id(st) in moved or (st is first and len(whys) == 2):      # 이미 옮겼거나, 둘 다 안 된 것
                continue
            self.away = self.stuck and st is self.st
            done = self._hop(rng) if self.ahead else None
            if self.ahead:                                     # 바로 갈 길이 없다. 온 길로 홈에 갔다가 전처럼
                done = (halted, "") if (halted := self._back_home()) else None
            halted, why = done or self.shift(st, rng, second if i == 0 and self.c["direct"] else None)
            self.away = False
            if st is self.cup:
                self.stuck = bool(why)
            if halted:
                self.where = f"{st.thing['name']} 옮기기"
                return halted, ""
            if why:
                print(f"  {st.thing['name']}을 옮기지 못함: {why}", flush=True)
                whys.append(f"{st.thing['name']}: {why}")
            else:
                moved.add(id(st))
            if self.st.watch():                                # 그사이 그만두라고 했으면 다음 것을 집으러 가지 않는다
                break
        if self.ahead:
            halted = self._back_home()
            if halted:
                self.where = "홈으로 가기"
                return halted, ""
        return "", "" if moved else " / ".join(whys)

    def cup_after(self, before) -> tuple:
        """부은 뒤 홈에서 다시 본 컵. (컵이 멀쩡히 보이는지, 이번 녹화가 나쁜 이유).
        병은 재지 않는다: 병을 못 쟀다고(폭 43mm, 옆의 가림막) 잘 된 녹화 두 회를 버렸다 (실물 2026-12-28). 병은 다음에 집기 전에 어차피 다시 잰다."""
        st, why = self.st, ""
        pose, since = sp.camera_pose(st.arm.joints(), st.links, st.hand, st.tcp), time.monotonic()
        for _ in range(self.c["again"]):
            img, mm, t = st.cam.read()
            while t <= since:                                  # 홈에 서기 전에 찍힌 사진은 쓰지 않는다
                img, mm, t = st.cam.read()
            since = t
            try:
                mugs = [f for f in st.eyes.find(img) if f.label == "cup"]      # 컵만 본다: 옆의 갑을 못 쟀다고 잘 된 녹화를 버렸다 (실물 2026-12-30 13:38)
                st.table = sp.table_of(mugs, mm * 0.001, st.k, pose, st.label, st.names, st.pcfg)
                now = pt.cup_spot(st)
            except (sp.NotYet, RuntimeError) as e:
                why = str(e)
                continue
            off = math.hypot(now.x - before.x, now.y - before.y)
            return True, f"컵이 {off * 1000:.0f}mm 옮겨졌어요" if off > self.c["nudged"] else ""
        return False, f"부은 뒤 컵을 확인하지 못했어요: {why}"

    def _spoil(self, why: str) -> None:
        """방금 녹화를 실패로 바꿔 적는다. 사진은 남긴다."""
        rec = self.st.rec
        rec.meta.update(result="fail", why=why)
        rec._save(rec.last)

    said = ""                                                  # 마지막으로 알린, 출발하지 않는 이유

    def _freed(self) -> bool:
        """막혔던 것이 풀렸는지. 풀렸으면 알리고 몇 초 기다린다 (그다음 once가 처음부터 다시 잰다). 자리만 바꾸면 되는 것(NoWay)도 팔이 움직이므로 알린다."""
        try:
            self.trial.measure(tries=1)
        except side_pick.NoWay:
            pass
        except sp.NotYet as e:
            if str(e) != self.said:
                self.said = str(e)
                print(f"  아직 못 갑니다: {e}", flush=True)
            return False
        self.said, rest = "", self.st.cfg["go_wait_s"]
        print(f"⚠ 이제 갈 수 있습니다. {rest:g}초 뒤 출발합니다. 책상에서 손을 빼 주세요", flush=True)
        return not self.st._pause(rest)

    def auto(self, count: int, rng=None) -> int:
        """쓸 수 있는 녹화를 이번에 count회 더 모을 때까지 (전에 모은 것은 세지 않는다. 2026-12-28 사용자). 0 끝남, 1 멈춤(홈), 2 로봇이 서 있음."""
        st, a, rng = self.st, self.st.c["auto"], rng or np.random.default_rng()
        blind = missed = nowhere = 0
        wary = False                                           # 막혀 있었다: 사람이 물건을 만지던 중일 수 있어, 풀리면 알리고 몇 초 뒤에 간다
        self.where = ""
        old = len(st.spots)
        total = old + count
        while len(st.spots) < total:
            why = st._pause()
            if why:
                print(f"그만둡니다: {why}")
                break
            self.use(st)
            if not rt.at_home(st.arm, st.cfg):                 # 홈에서 벗어나 있으면 스스로 간다 (2026-12-28 사용자)
                halted, why = self.homeward()
                if halted:
                    self.where = "홈으로 가기"
                    print(f"로봇이 서 있습니다: {halted}. 더 움직이지 말고 알려 주세요", flush=True)
                    return 2
                if why:
                    print(f"멈춥니다: {why}", flush=True)
                    return 1
            if wary and not self._freed():
                continue
            wary = False
            print(f"[{len(st.spots) - old + 1}/{count}]", flush=True)
            t0 = time.monotonic()
            direct = self.c["direct"] and not self.handing
            self.trial.after, self.there, self.rng, self.bottle_moved, self.ahead = self._after if direct else None, None, rng, False, None
            if direct:
                try:
                    self.there = self.cup.look()
                except (sp.NotYet, RuntimeError) as e:
                    print(f"  컵을 미리 재지 못해 병을 옮긴 뒤 홈에 들릅니다: {e}", flush=True)                                       # 붓기 전에 병을 잴 때 다시 본다. 못 재면 거기서 출발하지 않는다
                self.away = self.stuck
            result, why = self.trial.once()
            self.away = False
            if self.note:
                self.note(result, why, self.trial, st.cfg["side"]["pour"]["angle"])
            if result == "halted":
                self.where = "붓기"
                print(f"로봇이 서 있습니다: {why}", flush=True)
                return 2
            if result == "refused":
                no_way = isinstance(self.trial.refusal, side_pick.NoWay)      # 못 잰 것이 아니라, 재고 보니 여기서는 부을 수 없다
                blind, nowhere = blind + (not no_way), nowhere + no_way
                if st.goes and isinstance(self.trial.refusal, sp.NotYet):      # 될 때까지 다시 본다 (2026-12-30 사용자)
                    print(f"  출발하지 않음 (될 때까지 다시 봅니다): {why}", flush=True)
                    blind, wary = 0, True
                    continue
                print(f"  출발하지 않음 ({nowhere if no_way else blind}/{self.c['places'] if no_way else a['looks']}): {why}", flush=True)
                if st.goes and nowhere >= self.c["places"]:
                    print("  자리를 바꿔도 부을 길이 없습니다. 병이나 컵을 옮겨 주세요. 될 때까지 다시 봅니다", flush=True)
                    nowhere, wary = 0, True
                    continue
                if blind >= a["looks"] or nowhere >= self.c["places"]:
                    print(f"멈춥니다. 원인: {why}", flush=True)
                    return 1
                if no_way:                                               # 자리를 바꿔 본다
                    halted, why = self.shuffle(rng)
                    if why and not halted and st.goes:
                        print(f"  자리를 못 바꿨습니다: {why}. 병이나 컵을 조금 옮겨 주세요. 될 때까지 다시 봅니다", flush=True)
                        wary = True
                        continue
                    if halted or why:
                        print(f"로봇이 서 있습니다: {halted}. 더 움직이지 말고 알려 주세요" if halted else f"멈춥니다. 원인: {why}. 병과 컵을 손으로 옮긴 뒤 다시 시작하세요", flush=True)
                        return 2 if halted else 1
                continue
            blind, nowhere, seen, left = 0, 0, True, ""
            if result == "poured" and direct:
                bad = rp.check_episode(st.rec.last)
                halted, unseen, why, left = self._then_cup(rng)
                if why:
                    self._spoil(why)
                if halted:
                    self.where = "컵 옮기기"
                    print(f"로봇이 서 있습니다 ({self.where}): {halted}. 더 움직이지 말고 알려 주세요", flush=True)
                    return 2
                seen, why = not unseen, why or ", ".join(bad)
            elif result == "poured":
                seen, why = self.cup_after(self.trial.cup)
                bad = rp.check_episode(st.rec.last)
                if why:
                    self._spoil(why)
                why = why or ", ".join(bad)
            print(f"  {'저장함' if not why else '못 쓰는 녹화: ' + why} ({time.monotonic() - t0:.0f}초, 사진 {len(st.rec.frames)}장)", flush=True)
            if why:
                missed += 1
                if st.goes:                                  # 끝내지 않고 다음 회로 (2026-12-30 사용자). 못 쓰는 녹화는 세지 않는다
                    wary = not seen
                    if result == "missed" and why.startswith("부을 길이 없어") and rt.at_home(st.arm, st.cfg):      # 같은 자리에서 네 번 되풀이했다 (실물 2026-12-30 15:05). 자리를 바꾼다
                        halted, no = self.shuffle(rng)
                        if halted:
                            print(f"로봇이 서 있습니다 ({self.where}): {halted}. 더 움직이지 말고 알려 주세요", flush=True)
                            return 2
                        if no:
                            print(f"  자리를 못 바꿨습니다: {no}. 병이나 컵을 조금 옮겨 주세요", flush=True)
                            wary = True
                    continue
                if not seen or missed >= a["misses"]:
                    print(f"멈춥니다. 원인: {why} (못 쓰는 녹화 {missed}회 이어짐)", flush=True)
                    return 1
                continue
            missed = 0
            st.spots.append(st.rec.meta["xy"])
            self.cup.spots.append(st.rec.meta["cup_xy"])
            if len(st.spots) >= total and not self.handing:
                break
            why = st.watch()
            if why:
                print(f"그만둡니다: {why}")
                break
            halted, why = ("", left) if direct else self.next_place(rng)
            if halted:
                print(f"로봇이 서 있습니다 ({self.where}): {halted}. 더 움직이지 말고 알려 주세요", flush=True)
                return 2
            if why and st.goes:
                print(f"  새 자리로 못 옮겼습니다: {why}. 병이나 컵을 조금 옮겨 주세요", flush=True)
                wary = True
                continue
            if why:
                print(f"멈춥니다. 원인: {why}. 병과 컵을 손으로 옮긴 뒤 다시 시작하세요", flush=True)
                return 1
        print(f"학습에 쓸 수 있는 붓기 녹화 {len(st.spots)}회 ({st.root})")
        if self.handing:
            print(f"이번에 모은 컵 건네기 {self.given}회 ({self.gives})")
        return 0


def mock(slow: bool, root: Path, bottle=(0.60, 0.0, 0.3), cup=(0.60, 0.20), many: bool = False) -> tuple:
    """가짜 팔의 (PourRecording, 가짜 세상)."""
    one, cfg = pt.config("mock", None, True, slow=slow), cup_config("mock", slow)
    if many:
        one, cfg = quick(one), quick(cfg)
        for c in (one, cfg):
            for k in ("held_speed", "tilt_speed"):
                c[k] = {**c[k], "tip_max": 1e9, "low": {**c[k]["low"], "tip_max": 1e9}}
    st, w = pt.mock_station(one, bottle, cup)
    for v in (cfg["speed"], cfg["speed"]["low"], cfg["give"], st.cfg["give"]):
        v["tip_max"] = 1e9
    for c in (st.cfg, cfg):
        c["loop"].update(settle_s=0.0, poll_s=0.002, start_wait_s=0.01)
        c["record"]["auto"]["wait_s"] = 0.02
    st.rec.stream, st.watch = rp.MockStream(w), Quiet()
    mug = rp.Station(w, st.cam, st.eyes, cfg, "cup", None, ROOT / "logs/mock", "fetch")
    for x in (st, mug):
        x.go_around()
        x.cfg["go_wait_s"] = 0.01
    return PourRecording(st, mug, root, out=root.parent / "shots", note=None), w


class Quiet:
    why = ""

    def __call__(self) -> str:
        return self.why


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auto", type=int, required=True, metavar="N", help="이번에 모을 횟수. 쓸 수 있는 녹화만 센다 (전에 모은 것은 세지 않는다)")
    ap.add_argument("--mock", action="store_true", help="가짜 팔")
    ap.add_argument("--slow", action="store_true", help="천천히 (붓기 시험 때의 속도). 녹화는 따로 data/vla/pour_slow에 둔다")
    ap.add_argument("--many", action="store_true", help="빈손일 때 더 빠르게, 가장 짧은 길로. data/vla/pour_many에 따로")
    ap.add_argument("--give", action="store_true", help="부은 뒤 컵 건네기도 녹화한다 (실물 미확인). 없으면 붓기만")
    a = ap.parse_args()
    if a.many and a.slow:
        ap.error("--many와 --slow는 같이 못 씁니다")
    if a.mock:
        job = mock(a.slow, Path(tempfile.mkdtemp(prefix="pour_record_")) / "pour", many=a.many)[0]
        job.handing = a.give
        return job.auto(a.auto)
    if pt.TAUGHT.exists():
        print("직접교시한 값(pour_taught.yaml)은 녹화에 쓰지 않습니다. 계산한 자세로 붓습니다")
    cfg, cup_cfg = pt.config("real", None, True, slow=a.slow), cup_config("real", a.slow)
    if a.many:
        cfg, cup_cfg = quick(cfg), quick(cup_cfg)
    rt.warn_zones()
    cam = rp.topic_camera()
    if cam is None:
        raise SystemExit("카메라 토픽이 없습니다. 다른 터미널에서 먼저: CAM_FPS=30 tools/robot/camera_topic.sh")
    eyes = stream = None
    try:
        gap = np.median(np.diff([cam.read()[2] for _ in range(9)]))
        if gap > 0.045:
            raise SystemExit("카메라가 느립니다. 30장/초로 다시 켜 주세요: CAM_FPS=30 tools/robot/camera_topic.sh")
        eyes = rp.open_eyes(rp.settings()["eyes"])
        real = rp.load_config(rp.config_path(ROOT, "real.yaml"))
        real["gripper"]["force_n"] = cfg["side"]["pour"]["force_n"]
        arm = rt.connect(cfg, real)
        from bedside_vla.stream import RobotStream
        stream = RobotStream(real["arm"]["id"], cfg["record"]["force_hz"])
        st = rp.Station(arm, cam, eyes, cfg, "bottle_open", stream, ROOT / cfg["record"]["dir"], "fetch")
        cup = rp.Station(arm, cam, eyes, cup_cfg, "cup", None, ROOT / cfg["record"]["dir"], "fetch")
        if a.many:
            rp.right_camera(cam, cfg["record"])
        sys.path.insert(0, str(ROOT / "tools"))
        from integrated.table import desk
        for one in (st, cup):                                  # 부딪히는 것 말고는 막지 않는다. --slow에서도 (2026-12-30 사용자)
            one.go_around(desk())
        job = PourRecording(st, cup, ROOT / cfg["record"]["dir"] / ("pour_slow" if a.slow else "pour_many" if a.many else "pour"))
        print(f"속도 {cfg['speed']['tip'] * 1000:.0f}mm/s, 병 쥐는 힘 {cfg['side']['pour']['force_n']}N, 컵 {cup.thing['force_n']}N. 지금까지 {len(st.spots)}회 ({st.root})", flush=True)
        with st.watch:
            if arm.width() < cfg["gripper"]["open_min"]:
                # 닫혀 있으면 열고 시작한다. 쥔 것이 떨어져도 된다고 함 (2026-12-28 사용자)
                print("⚠ 그리퍼가 닫혀 있습니다. 5초 뒤 엽니다. 쥐고 있는 것은 그 자리에서 떨어집니다. 싫으면 지금 Ctrl+C", flush=True)
                time.sleep(5)
                arm.open_gripper()
                if arm.width() < cfg["gripper"]["open_min"]:
                    print("그리퍼가 열리지 않아 시작하지 않습니다")
                    return 1
            if not rt.at_home(arm, cfg):
                print("⚠ 홈 자세가 아닙니다. 3초 뒤 스스로 홈으로 갑니다. 가는 길의 병과 컵은 아직 모르니, 팔 옆에 있으면 지금 Ctrl+C", flush=True)
                time.sleep(3)                                  # Enter를 묻지 않는다 (2026-12-28 사용자)
                why = st.home()
                if why:
                    print(f"홈으로 못 갔습니다: {why}")
                    return 1
            # 시작할 때 Enter를 묻지 않는다 (2026-12-28 사용자). 붓다가 멈춰 선 뒤 되돌아갈 때만 묻는다: 사람이 세운 로봇이 스스로 다시 움직이면 안 된다
            job.handing = a.give
            if job.handing:
                print("부은 뒤 컵을 건네는 자리(앞 70cm, 오른쪽 25cm)까지 뻗습니다. 받지 마세요. 그쪽도 비워 두세요", flush=True)
            print(f"바로 시작합니다. {a.auto}회 스스로 움직입니다. 비상정지에 손을 두고, 팔이 닿는 곳을 비워 두세요. 말로는 멈추지 않습니다", flush=True)
            code = job.auto(a.auto)
            if code != 2 or job.where != "붓기" or job.trial.run is None or job.trial.run.lost:
                return code
            if rp.wait("병과 컵, 팔 둘레를 확인하세요. 온 길로 되돌아가 병을 제자리에 놓고 홈에 갈까요? (Enter = 예, q = 그대로 둠)") == "":
                why = job.trial.back()
                print(f"되돌아오지 못했습니다: {why}. 더 움직이지 말고 알려 주세요" if why else "홈에 왔습니다")
            return code
    finally:
        for x in (stream, eyes, cam):
            if x is not None:
                x.close()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)          # 로봇 연결의 스레드가 남아 있으면 끝날 때 죽는다 (record_pick.py와 같음)
