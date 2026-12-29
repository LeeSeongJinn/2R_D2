"""휴지, 컵, 뚜껑 연 병을 함께 놓고 고른 것만: 휴지 뽑기 / 컵 들었다 제자리 / 물(병을 집어 컵에 붓고 제자리). 가까이 가는 것은 배운 모델(SmolVLA)이 한다.

    tools/robot/arm_run.sh tools/act/all_vla.py             # ⚠ 움직임: 켜 두고 휴지, 컵, 물 가운데 하나를 치면 그것만 하고 다시 묻는다
    tools/robot/arm_run.sh tools/act/all_vla.py 컵          # ⚠ 움직임: 몇 초 뒤 그것만 하고 끝난다. 여러 개를 쓰면 그 차례로 (휴지 컵 물)
    뒤에 --voice                                            # 전부 말로 (voice_link.py). 마이크가 켜진다. "멈춰"는 언제나 듣지만 비상정지를 대신하지 않는다
    뒤에 --step                                             # 모델이 움직이기 전마다 Enter
    뒤에 --whole                                            # 처음부터 끝까지 모델이: 다가가기, 닫기, 뽑기·들기, 병을 컵 옆으로 옮기기. 잰 자리로 바로잡지 않는다
    뒤에 --check                                            # 안 움직임 (홈에서만): 고른 것(안 고르면 셋 다)을 할 수 있는 자리인지 본다

모델 서버 두 개를 먼저 켠다: 휴지 8790, 컵과 병 8792. 사람이 비상정지 옆에서 직접 실행한다. 병은 빈 병. 사람 감시가 없으니 팔 근처에 아무도 없을 때만.
- 고르지 않은 물건은 보이는 대로 피해 간다. 컵과 물은 갈 길이 없으면 움직이지 않는다. 휴지는 일단 가서 보고, 끝이 안 닿으면 로봇 쪽의 솟은 곳을 집는다. 없으면 홈으로
- 모델이 다른 물건 쪽으로 가면 홈에서 잰 자리로 간다 (휴지 act_run.toward, 컵과 병 vla_side.rescue)
- 빈손이거나 못 쟀으면 홈에 돌아와 모델 없이 한 번 더. 부딪힘이나 정지로 멈추면 그 자리에 서고 다음 물건으로 넘어가지 않는다
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import go_home  # noqa: E402
import pour_trial as pt  # noqa: E402
import record_pick as rp  # noqa: E402
import spot as sp  # noqa: E402
from bedside_core.safety import body  # noqa: E402
from bedside_robot import give, side_pick  # noqa: E402
from bedside_robot.act_run import ActRun, Halt  # noqa: E402
from bedside_robot.side_give import Sideways  # noqa: E402
from bedside_robot.vla_whole import WholeVlaRun  # noqa: E402
from bedside_robot.tissue import nearer  # noqa: E402

ROOT, rt = rp.ROOT, rp.rt
JOBS = ("휴지", "컵", "물")
ROUGH = {"tissue_box": 0.085, "cup": 0.042, "bottle": 0.050}      # 크기를 못 쟀을 때 둥글게 본 반지름 [m]. 갑은 모서리까지
STEEP = [0.5236, 0.4363]      # 평소 자세(side.tilt 20, 15도)로 병에 갈 길이 없을 때 더 숙여 볼 각도 (30, 25도). 2026-12-29 실물 자리에서 휴지를 피하는 길 (계산, 실물 미확인)
WIDE = {"spread": 1.3963, "past": 1.3963}      # 그래도 길이 없으면 들어가는 방향을 양쪽 80도까지 넓혀 다시 찾는다 (2026-12-29 사용자 요청. 계산만, 실물 미확인)
WIDE_DETOURS = 12     # 그때는 방향이 많으니 방향마다 돌아가 볼 길은 줄인다 (평소 side.detours 60. 다 하면 한 번에 17~20초)
CUP_TILT = [0.1745, 0.3491]   # 그때 컵은 손을 10도, 20도 숙인 자세도 (평소는 거의 수평 한 가지)
SKEW = 0.6109                 # 그때 병 옆면과 비뚤어도 되는 각도 (35도, 평소 25도). 닫으면서 병이 돌아 맞춰진다 (임시값, 실물 미확인)
LESS = [2.0071, 1.8326, 1.7453]      # 정한 각도로 못 붓는 자리에서 줄여 볼 각도 (115, 105, 100도). 90도보다 작으면 물이 남으므로 여기까지
TABLE_Z = -0.005      # 탁자 높이 [m]
ERASE, KEEP = 14, 4   # 모델 사진에서 지울 물건과 남길 물건의 둘레를 넓히는 픽셀 (848x480, 임시값)
PAPER_UP = 0.150      # 휴지는 갑 위로 이만큼까지 나와 있어도 휴지로 본다 [m] (2026-12-29 사용자 요청, 실물 9cm). 갑 둘레 paper.reach 밖으로 이어지거나 이보다 높이 이어지면 여전히 손으로 본다
SAY_S = 2.5           # --voice: 무엇을 가져올지 말한 뒤 움직이기까지. 잘못 알아들었으면 이때 "멈춰" (임시값)
THIN = 0.010          # 그리퍼 폭이 이보다 좁으면 컵이나 병을 쥔 것이 아니다 [m]
OPEN = 0.090          # 그리퍼 폭이 이보다 넓으면 아직 쥐지 않은 것 [m]
LOOKS = 4             # 피해 갈 물건을 볼 때 합치는 사진 수 (임시값)
CATCH_S = 4           # 휴지를 놓기 전에 알리고 기다리는 시간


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


class Alone:
    """모델에 주는 사진에서 시키지 않은 물건만 지운다. 모델은 물건을 하나씩 놓고 배워서, 여럿이 보이면 다른 것으로 간다 (2026-12-29: 휴지를 시켰는데 컵 쪽으로).
    지우는 것은 모델이 보는 사진뿐이다. 부딪힘 검사(guard)는 그 물건들을 그대로 피한다."""

    def __init__(self, policy, st, hide, mine):
        """st: 카메라 자세를 아는 Station. hide(), mine(): 지울 것과 남길 것 [body.Post], 홈에서 잰 자리."""
        self.policy, self.st, self.hide, self.mine = policy, st, hide, mine

    def ask(self, img, now, width):
        if width > OPEN:                                          # 쥔 뒤에는 든 물건이 화면에서 움직이므로 지우지 않는다
            img = self.clean(img, now)
        return self.policy.ask(img, now, width)

    def clean(self, img, now):
        pose, size = sp.camera_pose(now, self.st.links, self.st.hand, self.st.tcp), img.shape[:2]
        gone, kept = np.zeros(size, np.uint8), np.zeros(size, np.uint8)
        for o in self.hide():
            gone |= self._where(o, pose, size, ERASE)
        for o in self.mine():                                     # 앞뒤로 겹쳐 보이면 시킨 물건을 남긴다
            kept |= self._where(o, pose, size, KEEP)
        gone[kept > 0] = 0
        if not gone.any():
            return img
        small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)       # 작게 줄여 둘레의 탁자색으로 메운다 (빠르고, 모델도 작은 사진을 본다)
        hole = cv2.dilate((cv2.resize(gone | kept, small.shape[1::-1], interpolation=cv2.INTER_AREA) > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
        fill = cv2.resize(cv2.inpaint(small, hole, 5, cv2.INPAINT_TELEA), img.shape[1::-1])      # kept도 메워 두어야 남길 물건의 색이 번지지 않는다
        return np.where(gone[..., None] > 0, fill, img)

    def _where(self, o, pose, size, more: int):
        """그 물건이 화면에서 차지하는 자리 (H, W) 0/1. more: 둘레로 넓히는 픽셀."""
        out, p = np.zeros(size, np.uint8), body.shell(o, TABLE_Z)
        p = p[(p - pose[:3, 3]) @ pose[:3, 2] > 0.03]             # 카메라 뒤에 있는 점은 화면에 없다
        if len(p) >= 3:
            u = np.clip(sp.pixels(p, self.st.k, pose), -3000, 3000)
            cv2.fillConvexPoly(out, cv2.convexHull(np.round(u).astype(np.int32)), 1)
            out = cv2.dilate(out, np.ones((2 * more + 1, 2 * more + 1), np.uint8)) if more else out
        return out


class Station(rp.Station):
    """거리 표(side.area)만 보고 거절하지 않고 실제로 길을 찾아 본다 (2026-12-29 실물: 컵이 41cm라 막혔지만 길은 있었다)."""

    whole = False                                              # True면 잡아 올릴 때까지 모델이 다 한다 (vla_whole.py)
    search = False                                             # True면 홈에서 안 보일 때 좌우를 둘러보고, 없으면 홈에서 한 번 더 찾는다 (팔이 움직인다)
    noway = False                                              # 방금 measure가 자리는 쟀지만 길을 못 찾았는지. 다시 해도 같다
    only = None                                                # "usual" 평소 자세만, "wide" 넓게만 찾는다. None이면 차례로 다 (table_memory.py)
    stuck = ""                                                 # 둘러보다가 멈춰 선 이유. 있으면 스스로 더 움직이지 않는다
    tell = staticmethod(lambda text: None)

    def find(self) -> sp.Spot:
        why = None
        for last in (False, True):
            for _ in range(3 if self.search else 1):
                try:
                    return self.look()
                except sp.Turned:
                    raise
                except sp.NotYet as e:
                    why = e
            if last or not self.search or not isinstance(why, sp.Unseen) or self.watch():
                raise why
            self.tell(f"{why}. 좌우를 둘러봅니다")
            try:
                return self.glance(self.watch)
            except sp.Turned:
                raise
            except sp.NotYet as e:
                self.tell(f"{e}. 홈에서 다시 찾습니다")

    def glance(self, watch, at=None):
        try:
            return super().glance(watch, at)
        except rp.Stuck as e:
            self.stuck = f"둘러보다가 멈춤: {e}"
            raise

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.usual = {k: self.cfg["side"][k] for k in ("tilt", "skew", "spread", "past", "detours")}

    def runner(self, spot, plan, **kw):
        if not (self.whole and self.policy):
            return super().runner(spot, plan, **kw)
        self.spot = spot
        return WholeVlaRun(self.cfg, self.arm, self.cam, self.policy, plan, spot, self.thing, **kw)

    def measure(self, first=lambda s: "", ok=None, spot=None) -> tuple:
        self.noway = False
        s = spot or self.find()
        why = first(s)
        if why:
            raise side_pick.NoUse(why)
        side, no = self.cfg["side"], None
        side.update(self.usual)
        more = dict(tilt=[*side["tilt"], *STEEP], skew=max(side["skew"], SKEW)) if len(side["tilt"]) > 1 else {}      # 컵은 늘 같은 자세로 잡는다
        wide = {**more, **WIDE, "detours": WIDE_DETOURS, "tilt": more.get("tilt") or [*side["tilt"], *CUP_TILT]}
        # 여유 5mm를 둔 평소 자세 → 여유 없이 더 숙이거나 비뚤게. 옆 물건과의 틈(side.space)과 물건과의 틈(side.gap)은 언제나 지킨다
        for spare, extra in ((side["spare"], {}), (0.0, more), (0.0, wide)) if self.only is None else ((side["spare"], {}),) if self.only == "usual" else ((side["spare"], wide), (0.0, wide)):      # 넓게 찾을 때도 여유 있는 길부터. 빠듯한 길은 가까이에서 다시 재면 막혀 헛걸음한다
            try:
                p = self.kind.plan(s, self.thing, {**self.cfg, "side": {**side, "space": side["space"] + spare, **extra}}, ok=ok and (lambda p: ok(s, p)), avoid=self.avoid)
                side.update(extra)                                # 가까이에서 다시 잴 때도 같은 자세들 가운데서 고른다
                return s, p
            except side_pick.NoWay as e:
                no = no or e
        self.noway = True
        raise no


class Trial(pt.Trial):
    """붓기. 집을 자세를 고를 때 붓는 길까지 되는지 함께 본다. 정한 각도로 부을 수 없는 자리면 되는 데까지 줄여 붓는다."""

    def measure(self, tries: int = 3) -> tuple:
        p = self.st.cfg["side"]["pour"]
        self.full = getattr(self, "full", p["angle"])
        for left in reversed(range(tries)):
            p["angle"] = self.full
            try:
                spot = self.st.find()
                try:
                    self.cup = pt.cup_spot(self.st)
                except sp.NotYet:                                 # 병은 보이는데 컵이 안 보인다. 둘러보면 옆 화면의 컵도 함께 잰다
                    if left or not self.st.search:
                        raise
                    spot = self.st.glance(self.st.watch)
                    self.cup = pt.cup_spot(self.st)
                got = self.st.measure(spot=spot, ok=self._pours)
                if p["angle"] < self.full - 1e-6:
                    self.say(f"이 자리에서는 병을 {math.degrees(self.full):.0f}도가 아니라 {math.degrees(p['angle']):.0f}도까지 기울입니다")
                return got
            except (sp.NotYet, RuntimeError) as e:
                if isinstance(e, (side_pick.NoWay, rp.Stuck)) or not left or self.st.watch():
                    raise
                time.sleep(self.st.cfg["loop"]["settle_s"])

    def once(self) -> tuple:
        """모델이 컵 옆으로 못 옮겨 그만둔 것이면 (움직이기 전에 거부, 부딪힘 아님) 온 길로 돌아가 병을 제자리에 두고 홈으로 온다."""
        result, why = super().once()
        run = self.run
        if result == "halted" and self.model and run and run.held and not run.pressed and str(run.why).startswith("모델이") and not self.st.watch():
            bad = self.back()
            return ("halted", f"{why}. 돌아오다가 멈춤: {bad}") if bad else ("missed", f"{why}. 병은 제자리에 두고 돌아왔어요")
        return result, why

    def _pours(self, spot, plan) -> str:
        p, why = self.st.cfg["side"]["pour"], ""
        for angle in [self.full, *(a for a in LESS if a < self.full - 1e-6)]:
            p["angle"] = angle
            bad = self.ready(spot, plan)
            if not bad:
                return ""
            why = why or bad
        p["angle"] = self.full
        return why


class Table:
    """홈에서 잰 세 물건. 물건 하나를 끝낼 때마다 새로 잰다."""

    def __init__(self, bottle, cup):
        """bottle, cup: record_pick.Station (mode "fetch")."""
        self.bottle, self.cup, self.fixed = bottle, cup, list(bottle.fixed)
        self.trial = Trial(bottle, lambda text: "")

    def survey(self, jobs, ways: bool = True) -> list:
        """보이는 물건들의 자리를 재어 서로 피해 갈 것으로 등록한다. 하려는 일(jobs)을 시작할 수 없는 이유들, 없으면 빈 목록.
        ways=False면 자리만 잰다 (길은 일을 시작할 때 찾는다).
        휴지는 막지 않는다: 가서 보고 집을 자리를 정하고, 없으면 홈으로 돌아온다 (2026-12-29 사용자 요청)."""
        b, c, bad = self.bottle, self.cup, []
        got = self._sense()
        self.box, self.mug, self.at = (next(iter(got[k]), None) for k in ("tissue_box", "cup", "bottle"))
        self.got, self.boxes = got, []
        self.others = [*got["bottle"], *got["cup"]]               # 휴지를 뽑을 때 피해 갈 것
        paper = self.paper() if len(got["tissue_box"]) == 1 else None
        boxes = [body.Post("휴지 갑", o.x, o.y, o.half, o.yaw, o.top + (self.bottle.c["paper"]["up"] if paper is None else 0.0), o.half2, o.round) for o in got["tissue_box"]] + (paper or [])
        self.boxes = boxes
        c.fixed = [*self.fixed, *got["bottle"], *boxes]           # 컵을 집을 때 피해 갈 것
        b.fixed = [*self.fixed, *boxes]                           # 컵은 붓는 코드가 따로 잰다
        for job, name, measure in (("컵", "컵", c.measure), ("물", "물", self.trial.measure)):
            if ways and job in jobs:
                try:
                    measure()
                except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
                    bad.append(("바로 옆에 손" in str(e) and self.long_paper()) or f"{name}: {e}")
        return bad

    def seek_box(self):
        """홈에서 안 보이는 휴지 갑을 1번 관절만 좌우로 돌려 찾는다 (side.glance). 볼 때마다 홈으로 돌아온다. 갑 가운데 (x, y), 없으면 None. 도는 중에 멈췄으면 rp.Stuck."""
        st = self.bottle
        cfg, home = side_pick.turned(st.cfg), np.asarray(st.cfg["start_joints"], float)
        for by in st.cfg["side"]["glance"]:
            if st.watch():
                return None
            way = rp.joint_path.split(home, [home + [by, 0, 0, 0, 0, 0]], 0.05)
            if rp.joint_path.check(way[0], way[1:], cfg["limits"]) or side_pick.guard(way[0], way[1:], cfg):
                continue
            st._turn(cfg, way, way[1:], st.watch)
            time.sleep(st.cfg["loop"]["settle_s"])
            got = self._sense()
            st._turn(cfg, way, way[:-1][::-1], st.watch)
            for k in ("bottle", "cup"):
                self.others += [o for o in got[k] if all(math.hypot(o.x - q.x, o.y - q.y) > 0.05 for q in self.others)]
            if got["tissue_box"]:
                self.box, up = got["tissue_box"][0], st.c["paper"]["up"]
                self.boxes = [body.Post("휴지 갑", o.x, o.y, o.half, o.yaw, o.top + up, o.half2, o.round) for o in got["tissue_box"]]
                return np.array([self.box.x, self.box.y])
        return None

    def _sense(self) -> dict:
        """홈에서 보이는 물건들 {label: [body.Post]}. 사진 몇 장을 합친다: 한 장에서 놓친 물건도 피해 가야 한다 (2026-12-29 실물: 병이 가끔 안 잡힘)."""
        got = {k: [] for k in ROUGH}
        for _ in range(LOOKS):
            for label, posts in self._sense_once().items():
                got[label] += [o for o in posts if all(math.hypot(o.x - k.x, o.y - k.y) > 0.05 for k in got[label])]
        return got

    def _sense_once(self) -> dict:
        """크기까지 못 잰 것(일부가 가림, 화면 끝)도 버리지 않고, 솟은 곳에 자로 잰 폭으로 세워 피해 간다."""
        st, got = self.bottle, {k: [] for k in ROUGH}
        img, d, _ = st._new(time.monotonic())
        pose = sp.camera_pose(st.arm.joints(), st.links, st.hand, st.tcp)
        for f in (f for f in st.eyes.find(img) if f.label in got):
            try:
                posts = sp.around(sp.table_of([f], d, st.k, pose, "", st.names, st.pcfg), "", st.names, st.all_things)
            except sp.NotYet:
                posts = []
            if not posts:
                p = sp._points(d, np.asarray(f.mask).astype(bool), st.k, pose)
                if len(p) < 50:
                    continue
                top, mine = float(np.percentile(p[:, 2], 98)), st.all_things.get(f.label, {})
                x, y = np.median(p[p[:, 2] > top - 0.03][:, :2], axis=0)
                posts = [body.Post(st.names.get(f.label, f.label), float(x), float(y), max(mine.get("widest", 0.0), mine.get("half", 0.0), ROUGH[f.label]), 0.0, top, round=True)]
            got[f.label] += posts
        return got

    def paper(self):
        """갑 위로 나온 휴지가 실제로 있는 자리 [body.Post], 없으면 []. 못 쟀거나 휴지가 아닐 수 있으면(팔이 이어진 손) None: 갑 위 전체를 막힌 것으로 본다.
        전에는 늘 갑만큼 넓은 기둥으로 봐서 병으로 가는 길이 막혔다 (2026-12-29 실물)."""
        most = self.bottle.c["paper"]
        for _ in range(LOOKS):
            p, top = self._above_box(0.06)
            if not top:
                continue
            p = p[p[:, 2] > top + 0.012]
            near = np.hypot(*(p[:, :2] - self.box_at).T) < most["reach"]
            for o in self.others:                                 # 바로 옆에 선 병과 컵은 휴지가 아니다
                near &= body.distance(p, o) > 0.015
            out = p[~near]
            for o in self.others:
                out = out[body.distance(out, o) > 0.015]
            if len(out) > most["spill"]:
                return None
            p = p[near]
            if len(p) < 40:
                return []
            (x, y), (w, h), turn = cv2.minAreaRect((p[:, :2] * 1000).astype(np.float32))
            high = min(float(np.percentile(p[:, 2], 99.5)), top + most["up"])       # 그보다 높은 것은 손일 수 있다. 옆의 손 확인(_crowded)이 본다
            return [body.Post("휴지", x / 1000, y / 1000, max(w / 2000, 0.005), math.radians(turn), high, max(h / 2000, 0.005))]
        return None

    def _above_box(self, more: float = 0.0) -> tuple:
        """(홈에서 본, 휴지 갑 윗면보다 솟은 점들 (N, 3), 윗면 높이). 갑을 못 재면 점이 없고 높이 0. more: 휴지가 닿는 범위보다 이만큼 더 멀리까지."""
        st, most = self.bottle, self.bottle.c["paper"]
        try:
            img, d, _ = st._new(time.monotonic())
            pose = sp.camera_pose(st.arm.joints(), st.links, st.hand, st.tcp)
            box, = sp.table_of([f for f in st.eyes.find(img) if f.label == most["label"]], d, st.k, pose, "", st.names, st.pcfg)
        except (sp.NotYet, RuntimeError, ValueError):
            return np.zeros((0, 3)), 0.0
        p = sp._points(d, d > 0, st.k, pose)
        self.box_at = np.array([box.x, box.y])
        return p[(np.hypot(p[:, 0] - box.x, p[:, 1] - box.y) < most["reach"] + more) & (p[:, 2] > box.top_z + most["down"])], box.top_z

    def long_paper(self) -> str:
        """갑 위로 휴지가 너무 길게 나와 손으로 보였을 것 같으면 그 안내. 막는 판정은 그대로 두고 까닭만 알린다 (2026-12-29 실물: 8.8cm)."""
        most = self.bottle.c["paper"]
        p, top = self._above_box()
        p = p[p[:, 2] > top + most["up"]]
        if len(p) <= most["spill"]:
            return ""
        return (f"휴지 갑 위로 {(np.percentile(p[:, 2], 99) - top) * 100:.0f}cm까지 무언가 솟아 있어 손인지 휴지인지 알 수 없어요. "
                f"손이면 치워 주세요 ({most['up'] * 100:.0f}cm까지는 휴지로 봅니다)")

    def alone(self, policy, job: str):
        """그 일(job)에 쓰는 물건만 남긴 사진을 모델에 주는 policy."""
        mine = {"휴지": lambda: self.boxes, "컵": lambda: self.got["cup"], "물": lambda: [*self.got["bottle"], *self.got["cup"]]}[job]
        hide = {"휴지": lambda: self.others, "컵": lambda: [*self.got["bottle"], *self.boxes], "물": lambda: self.boxes}[job]
        return Alone(policy, self.bottle, hide, mine)

    def told(self) -> str:
        where = lambda o: "안 보임" if o is None else f"앞 {o.x * 100:.0f} 왼쪽 {o.y * 100:.0f}cm"  # noqa: E731
        return f"휴지 갑 {where(self.box)} / 컵 {where(self.mug)} / 병 {where(self.at)}"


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
    """컵을 집어 건네고, 당기면 놓고, 홈으로 (give.py). 건넬 길이 없으면 제자리에 내려놓는다. 결과는 lift와 같다."""
    hand = Sideways()

    def ready(spot, plan) -> str:
        hand.held = side_pick.held_by(plan, spot, st.thing, st.links)
        why = hand.lifted(plan, give.slow_cfg(st.cfg))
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

    """세 가지 일. 팔과 카메라는 밖에서 받는다 (시험에서는 가짜)."""

    def __init__(self, arm, cam, det, act: dict, cfgs: dict, tissue, table: Table, watch, say, ask, grip: float, box, aim):
        """act: 휴지 설정. cfgs: {"cup", "bottle_open"}. tissue: 휴지 모델. grip: 휴지를 쥐는 힘 [N]. box, aim: real_trial.box_finder, aimer"""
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
        with open(ROOT / "logs/all_vla_tissue.jsonl", "a", encoding="utf-8") as f:      # 빗나갔을 때 닫은 자리를 보려고 (사진은 남기지 않는다)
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
        self.say(f"휴지를 받아 주세요. {CATCH_S}초 뒤 놓습니다")
        end = time.monotonic() + CATCH_S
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", nargs="*", help="휴지, 컵, 물 가운데 할 것. 비우면 켜 둔 채 하나씩 묻는다")
    ap.add_argument("--check", action="store_true", help="움직이지 않고 재기만 (홈에서)")
    ap.add_argument("--whole", action="store_true", help="처음부터 끝까지 모델이 (병 기울이기만 코드)")
    ap.add_argument("--step", action="store_true", help="모델이 움직이기 전마다 Enter")
    ap.add_argument("--voice", action="store_true", help="전부 말로: \"컵 갖다줘\", \"아까처럼 해 줘\", \"멈춰\" (글로 쳐도 된다)")
    ap.add_argument("--heard", action="store_true", help="--voice에서 버린 말과 이유, 목소리 점수도 보여 준다 (말이 안 먹힐 때)")
    a = ap.parse_args()
    jobs = chosen(" ".join(a.jobs))
    if a.jobs and not jobs:
        raise SystemExit(f"{', '.join(JOBS)} 가운데에서 골라 주세요")
    from fetch_server import zones
    from bedside_vla.client import PolicyClient, PolicyError
    files = [rp.load_config(rp.config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")]
    act = zones(copy.deepcopy(files[0]), "real")
    act["model"], act["speed"] = rt.pick_model(act, True), rt.pick_speed(act["speed"], True)
    cfgs = {"cup": zones(rp.top_pick.setup(*copy.deepcopy(files), "cup", moves=not a.check), "real")}
    cfgs["cup"]["speed"] = rt.pick_speed(cfgs["cup"]["speed"], True)
    cfgs["bottle_open"] = pt.config("check" if a.check else "real", None, not a.step)
    if a.step:
        act["loop"]["max_s"] = cfgs["cup"]["loop"]["max_s"] = 1800            # 사람이 Enter를 누르기까지 기다리는 시간도 들어간다
    rt.warn_zones()
    voice = None

    def say(text: str) -> None:
        print("  " + text, flush=True)
        if voice:
            voice.aloud(text)

    def tell(text: str) -> None:
        """화면에도 쓰고 소리로도 말한다."""
        print("  " + text, flush=True)
        if voice:
            voice.speak(text)
    ask = (lambda text: "" if rp.wait(f"  다음: {text} (Enter = 예, q = 그만)") == "" else "사람이 그만둠") if a.step else (lambda text: "")
    arm = cam = eyes = tasks = None
    try:
        if a.voice and not (a.check or jobs):
            import voice_link
            print("음성을 켭니다 (마이크가 켜집니다. 들은 말은 저장하지 않습니다)", flush=True)
            voice = voice_link.Voice(ROOT, a.heard)
        try:                                                      # 모델이 없으면 로봇에 연결하기 전에 끝난다
            tissue = PolicyClient(act["model"], act["limits"]["links"])
        except PolicyError as e:
            raise SystemExit(f"휴지 모델 서버(포트 {act['model']['port']}): {e}") from e
        tasks = pt.model(cfgs["bottle_open"])
        tasks.tasks = {**tasks.tasks, "cup": cfgs["cup"]["things"]["cup"]["task"]}
        cam = rt.topic_camera()
        if cam is None:
            raise SystemExit("카메라 토픽이 없습니다. 다른 터미널에서 먼저: CAM_FPS=30 tools/robot/camera_topic.sh")
        eyes, det = rp.open_eyes(rp.settings()["eyes"]), rt.open_detector()
        real = rp.load_config(rp.config_path(ROOT, "real.yaml"))
        grip = real["gripper"]["force_n"]
        arm = rt.connect(act, real)
        make = lambda label, ask_: Station(arm, cam, eyes, cfgs[label], label, None, ROOT / "logs/all_vla", "fetch", tasks.at(ask_))  # noqa: E731
        bottle, cup = make("bottle_open", "grasp"), make("cup", "cup")
        bottle.rescue = cup.rescue = not a.whole
        bottle.whole = cup.whole = a.whole
        for st in (bottle, cup):
            st.c = {**st.c, "paper": {**st.c["paper"], "up": PAPER_UP}}
        watch = bottle.watch
        cup.watch = watch                                         # 정지(Ctrl+C, 창의 키)는 하나로 모은다
        table = Table(bottle, cup)
        table.trial = Trial(bottle, ask, say)
        bottle.policy, cup.policy = table.alone(bottle.policy, "물"), table.alone(cup.policy, "컵")
        tissue = table.alone(tissue, "휴지")
        table.trial.model = tasks if a.whole else None            # 든 병을 컵 옆으로 옮기는 것도 모델이. 기울이기는 언제나 코드 (vla_pour.py)

        do = Jobs(arm, cam, det, act, cfgs, tissue, table, watch, say, ask, grip, rt.box_finder(cam, act), rt.aimer(cam, act))
        do.whole, do.hands, do.search = a.whole, True, True
        if voice:
            voice.watch, watch.ear = watch, voice.why
        for st in (bottle, cup):
            st.search, st.tell = not a.check, say

        if a.check:
            if not rt.at_home(arm, act):
                print("홈 자세가 아니라서 잴 수 없습니다 (움직이지 않았습니다)")
                return 1
            bad = table.survey(jobs or JOBS)
            if table.box:
                print(table.told())
            print("\n".join(["이대로는 할 수 없습니다:", *("  - " + b for b in bad)]) if bad else f"{', '.join(jobs or JOBS)} 할 수 있는 자리입니다. 확인만 했고 움직이지 않았습니다")
            return 1 if bad else 0
        todo = {"휴지": do.pull, "컵": do.mug, "물": do.water}

        def play(names) -> bool:
            """고른 것을 차례로 하고 결과를 말한다. 로봇이 멈춰 섰으면 False."""
            with watch:
                watch.why = voice.why() if voice else ""           # 사람이 방금 새로 시켰다. 그 뒤에 말로 멈추라고 했으면 시작하지 않는다
                if watch.why:
                    say(f"{watch.why}. 시작하지 않았습니다")
                    return True
                if arm.width() < THIN:                            # 빈손이거나 휴지다 (컵과 병은 이보다 두껍다). 떨어뜨려도 되니 열고 시작한다 (2026-12-29 사용자 요청)
                    say("그리퍼가 닫혀 있어 엽니다")
                    do._use(act, grip)
                    arm.open_gripper()
                if arm.width() < act["gripper"]["open_min"]:
                    say("그리퍼가 닫혀 있어 시작하지 않습니다. 쥔 것을 받고: tools/robot/tissue.sh --open (홈에서)")
                    return False
                out = run_all(names, table, todo, say, ask, do.home)
                bad = any(r == "halted" for r, _ in out.values())
                why = "" if bad else do.home()
            if bad or why:
                print(f"{why + '. ' if why else ''}로봇은 그 자리에 서 있습니다. 더 움직이지 말고 알려 주세요", flush=True)
                return False
            play.ok = len(out) == len(names) and all(r in ("done", "poured") for r, _ in out.values())
            if voice:
                voice.speak("다 했어요" if play.ok else "가져오지 못했어요. 화면에 이유가 있어요")
            return True
        play.ok = False
        print("⚠ 고르면 팔이 움직입니다. 비상정지 옆에 서고, 팔 근처를 비우고, 병은 빈 병. 멈추기: 비상정지, Ctrl+C", flush=True)
        if jobs:
            print(f"{act['go_wait_s']}초 뒤 {', '.join(jobs)}만 합니다 (그만두기: Ctrl+C)", flush=True)
            try:
                time.sleep(act["go_wait_s"])
            except KeyboardInterrupt:
                return 0
            return 0 if play(jobs) and play.ok else 1
        import table_memory as tm
        import understand
        from bedside_core.env import load_env
        from bedside_core.memory import tables
        load_env(ROOT / ".env")
        saved = tables.Tables(ROOT / "data")
        now = lambda: saved.clock().replace(tzinfo=None)  # noqa: E731

        def keep(name: str = "") -> None:
            """지금 컵과 병의 자리를 저장한다. 홈에서만 잴 수 있다."""
            why = "" if rt.at_home(arm, act) else do.home()
            goals = {} if why else tm.remember(table, say)
            if goals:
                tell(tables.say_table(saved.save(name, tm.pack(goals)), now()) + "로 기억했어요")
            else:
                tell(f"저장하지 못했어요{': ' + why if why else ''}")

        def back(e: dict) -> bool:
            """저장한 자리로 되돌린다. 로봇이 멈춰 섰으면 False."""
            with watch:
                watch.why = voice.why() if voice else ""
                if watch.why:
                    say(f"{watch.why}. 시작하지 않았습니다")
                    return True
                if arm.width() < THIN:
                    arm.open_gripper()
                if arm.width() < act["gripper"]["open_min"]:
                    say("그리퍼가 무언가를 쥐고 있어 시작하지 않습니다")
                    return True
                why = do.home()
                force = {cup: cfgs["cup"]["things"]["cup"]["force_n"], bottle: cfgs["bottle_open"]["side"]["pour"]["force_n"]}
                if not why and tm.undo(table, tm.unpack(e["objects"]), lambda st: do._use(st.cfg, force[st]), say):
                    return True
            print(f"{why + '. ' if why else ''}로봇은 그 자리에 서 있습니다. 더 움직이지 말고 알려 주세요", flush=True)
            return False

        def sure(text: str) -> bool:
            """LLM이 알아들은 것은 틀릴 수 있어, 움직이기 전에 한 번 묻는다."""
            return voice.sure(text) if voice else rp.wait(f"  {text} (Enter = 네, q = 아니오)") in ("", "네", "응", "예")

        signal.signal(signal.SIGTSTP, lambda *_: setattr(watch, "why", "사람이 멈춤"))      # 그냥 두면 Ctrl+Z에 감시하는 프로그램만 얼고 팔은 계속 간다
        if rt.at_home(arm, act):
            print("지금 자리를 기억합니다 (안 움직임)", flush=True)
            keep()
        if voice:
            print("음성 모델을 기다립니다", flush=True)
            if not voice.ready():
                raise SystemExit("음성이 켜지지 않았습니다. 마이크를 확인하세요. 글로 하려면 --voice를 빼세요")
        again = True                                              # 안내를 다시 적을지. 상관없는 말을 넘긴 뒤에는 조용히 계속 듣는다
        while True:
            try:
                spoken = False
                if voice:
                    voice.forget()                                # 움직이는 동안 들은 말로 또 움직이지 않는다
                    text, spoken = voice.hear("\n말씀하세요: \"휴지 줘 / 컵 갖다줘 / 물 줘 / 저장해 / 아까처럼 해 줘\". 멈추기: \"멈춰\" (글로 쳐도 됩니다, q = 끝)" if again else "")
                    again = True
                else:
                    text = rp.wait("\n무엇을 할까요? 휴지 / 컵 / 물 / 저장 / 되돌리기, 저장과 되돌리기는 편하게 말해도 됩니다 (q = 끝):").strip()      # 움직이는 동안 미리 친 글은 버린다
                if text in ("q", "Q"):
                    return 0
                if not text:
                    continue
                names, want = voice_link.wanted(text) if spoken else chosen(text), None
                if spoken and voice_link.helps(text):             # 목소리를 확인하지 않고 온 말이다
                    tell("여기서는 간호사를 부르지 못해요. 옆 사람을 직접 불러야 해요")
                    continue
                if spoken and not names and not voice_link.about_table(text):
                    again = False                                 # 호출어 없이 들으므로 잡담도 온다. 소리 내어 되묻지 않는다
                    continue
                if not names:
                    want = understand.Want({"저장": "save", "되돌리기": "undo"}.get(text, ""))
                    if not want.kind:                             # LLM은 저장과 되돌리기에만 쓴다 (2026-12-29 사용자 결정)
                        want = understand.ask(text)
                        if spoken and want.kind == "unknown" and not want.why:
                            again = False
                            continue
                        if want.why:
                            say(f"LLM을 부르지 못했어요 ({want.why}). 휴지, 컵, 물, 저장, 되돌리기는 그대로 됩니다")
                            continue
                if spoken:
                    print(f"  들음: {text}", flush=True)
                if names:
                    if spoken and not voice.soon(f"{', '.join(names)} 가져다드릴게요", SAY_S):
                        say(f"{voice.why()}. 시작하지 않았습니다")
                        continue
                    if not play(names):
                        return 1
                elif want.kind == "save":
                    if text != "저장" and not rt.at_home(arm, act) and not sure("홈으로 가서 저장할까요?"):
                        continue
                    keep(want.name)
                elif want.kind == "list":
                    w = replace(want.when, last=False)                # "아까 저장했어?"에도 있는 것을 다 알려 준다
                    got = tables.match(saved.all(), w) if w else sorted(saved.all(), key=tables.time_of, reverse=True)
                    tell(f"네, {len(got)}개 있어요. 가장 최근은 {tables.say_table(got[0], now())}이에요" if got else "그때 저장한 것은 없어요" if w else "아직 저장한 것이 없어요")
                    for line in tm.listing(got, now()):
                        say(line)
                elif want.kind in ("undo", "load"):
                    got = tables.match(saved.all(), want.when or tables.When(last=True))
                    if not got:
                        tell("그때 저장한 것이 없어요" if want.kind == "load" else "저장한 것이 없어요. 먼저 저장해야 해요")
                        continue
                    if len(got) > 1:
                        say(f"맞는 것이 {len(got)}개라 가장 최근 것을 골랐어요")
                    if (spoken or text != "되돌리기") and not sure(f"{tables.say_table(got[0], now())}로 되돌릴까요?"):
                        continue
                    if not back(got[0]):
                        return 1
                    if voice:
                        voice.speak("끝났어요")
                else:
                    say("저장이나 되돌리기로 알아듣지 못했어요. 움직이지 않았습니다" + ("" if spoken else " (휴지, 컵, 물은 그 글자 그대로 쳐 주세요)"))
                    if voice and not spoken:
                        voice.speak("잘 못 알아들었어요")
            except KeyboardInterrupt:
                return 0
    finally:
        for x in (eyes, cam, tasks, voice):
            if x is not None:
                x.close()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)          # 로봇 연결의 스레드가 남아 있으면 끝날 때 죽는다 (record_pick.py와 같음)
