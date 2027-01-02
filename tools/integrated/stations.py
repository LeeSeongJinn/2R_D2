"""물건 하나를 재고, 길을 찾고, 집는 일 (record_pick.Station, pour_trial.Trial을 여러 물건이 함께 있을 때에 맞춤)."""
from __future__ import annotations

import math
import time

import numpy as np
import pour_trial as pt
import record_pick as rp
import spot as sp
from bedside_robot import side_pick, top_pick
from bedside_robot.vla_whole import WholeVlaRun

from .settings import C

PATHS = C["paths"]


class Station(rp.Station):
    """거리 표(side.area)만 보고 거절하지 않고 실제로 길을 찾아 본다 (2026-12-29 실물: 컵이 41cm라 막혔지만 길은 있었다)."""

    whole = False                                              # True면 잡아 올릴 때까지 모델이 다 한다 (vla_whole.py)
    search = False                                             # True면 홈에서 안 보일 때 좌우를 둘러보고, 없으면 홈에서 한 번 더 찾는다 (팔이 움직인다)
    noway = False                                              # 방금 measure가 자리는 쟀지만 길을 못 찾았는지. 다시 해도 같다
    only = None                                                # "usual" 평소 자세만, "wide" 넓게만, "undo" 되돌리기 (memory.py). None이면 차례로 다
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
        self.remembers = True                                   # 한 장에서 놓친 병을 손으로 보지 않는다 (2026-12-30 사용자). 손 확인(22cm)은 그대로
        rp.any_size(self.pcfg)                                  # 깊이로 잰 크기로 거절하지 않는다
        self.usual = {k: self.cfg["side"][k] for k in ("tilt", "skew", "spread", "past", "detours", "space")}

    def _known(self, every, d, pose):
        """과자 윤곽도 아는 것으로 친다 (snacks.py). 전에는 옆에 선 과자를 손으로 세어 출발하지 않았다."""
        return np.any([super()._known(every, d, pose), *getattr(self.eyes, "masks", ())], axis=0)

    def runner(self, spot, plan, **kw):
        if not (self.whole and self.policy):
            return super().runner(spot, plan, **kw)
        self.spot = spot
        return WholeVlaRun(self.cfg, self.arm, self.cam, self.policy, plan, spot, self.thing, **{**kw, **self.looks()})      # looks: 막혀서 코드가 이어받을 때 가까이에서 다시 잰다

    def _around(self, found: list, d, pose) -> None:
        """크기를 못 잰 충전기가 이미 피해 갈 것(self.fixed)으로 아는 자리에 있으면 거절하지 않는다. v4가 고정대의 충전기를 알아본 뒤로 컵을 거절했다 (실물 2026-12-31 16:14)."""
        def known(f) -> bool:
            if f.label != "charger" or self.label == "charger":
                return False
            try:
                sp.table_of([f], d, self.k, pose, "", self.names, self.pcfg)
                return False
            except sp.NotYet:
                p = sp._points(d, np.asarray(f.mask).astype(bool), self.k, pose)
                return len(p) > 0 and any("충전기" in o.name and math.hypot(o.x - np.median(p[:, 0]), o.y - np.median(p[:, 1])) < 0.05 for o in self.fixed)
        super()._around([f for f in found if not known(f)], d, pose)

    def measure(self, first=lambda s: "", ok=None, spot=None) -> tuple:
        self.noway = False
        s = spot or self.find()
        why = first(s)
        if why:
            raise side_pick.NoUse(why)
        side, no = self.cfg["side"], None
        side.update(self.usual)
        side.pop("spaces", None)
        if self.only == "undo":
            return s, self._undo(s, ok)
        more = dict(tilt=[*side["tilt"], *PATHS["steep"]], skew=max(side["skew"], PATHS["skew"])) if len(side["tilt"]) > 1 else {}      # 컵은 늘 같은 자세로 잡는다
        wide = {**more, **PATHS["wide"], "detours": PATHS["wide_detours"], "tilt": more.get("tilt") or [*side["tilt"], *PATHS["cup_tilt"]]}
        # 여유 5mm를 둔 평소 자세 → 여유 없이 더 숙이거나 비뚤게. 옆 물건과의 틈(side.space)과 물건과의 틈(side.gap)은 언제나 지킨다
        looser = ((side["spare"], {}), (0.0, {})) if self.kind is top_pick else None      # 위에서 잡는 것(충전기)은 숙이는 각도와 상관없다
        for spare, extra in looser if looser else ((side["spare"], {}), (0.0, more), (0.0, wide)) if self.only is None else ((side["spare"], {}), (0.0, {})) if self.only == "usual" else ((side["spare"], wide), (side["spare"] / 2, wide), (0.0, wide)):      # 넓게 찾을 때도 여유 있는 길부터. 빠듯한 길은 가까이에서 다시 재면 막혀 헛걸음한다
            if self.only == "wide":
                side.update(extra)                                # 내려놓을 길(ok)도 같은 각도들에서 찾게 먼저 넓힌다
            try:
                p = self.kind.plan(s, self.thing, {**self.cfg, "side": {**side, "space": side["space"] + spare, **extra}}, ok=ok and (lambda p: ok(s, p)), avoid=self.avoid)
                side.update(extra)                                # 가까이에서 다시 잴 때도 같은 자세들 가운데서 고른다
                return s, p
            except side_pick.NoWay as e:
                no = no or e
        self.noway = True
        raise no


    def _undo(self, s, ok):
        """되돌리기에서 집는 길 (config.yaml memory.ways). 옆 물건과의 틈이 넓은 것부터 좁혀 가며, 평소 자세와 넓힌 자세에서 찾는다. 손목, 카메라, 손바닥, 팔뚝은 memory.least만큼 띄운다 (2027-01-02).
        내려놓을 길(ok)도 같은 틈과 자세로 본다. 가까이에서 다시 잰 뒤에는 고른 틈부터 좁혀 가며 다시 찾는다 (side.spaces)."""
        side, m, got = self.cfg["side"], C["memory"], None
        wide, ways = {**m["wide"][self.label], "detours": PATHS["wide_detours"]}, m["ways"]

        def find(space: float, more: bool) -> tuple:
            side.update({**self.usual, **(wide if more else {}), "space": space, "least": m["least"]})
            return self.kind.plan(s, self.thing, self.cfg, ok=ok and (lambda p: ok(s, p)), avoid=self.avoid), space, side["tilt"]
        try:
            for i, way in enumerate(ways):
                if way[1] and not got:                            # 가장 좁은 틈으로도 없으면 그만 찾는다 (틈마다 다 찾으면 안 된다는 말까지 몇 배 걸린다)
                    got = find(*ways[-1])
                try:
                    got = got if i == len(ways) - 1 else find(*way)
                    break
                except side_pick.NoWay:
                    pass
        except side_pick.NoWay:
            self.noway = True
            raise
        p, space, tilts = got
        side.update({**self.usual, **(wide if way[1] else {})}, spaces=sorted({w for w, _ in ways if w <= space}, reverse=True), space=ways[-1][0], known=self.usual["space"], least=m["least"],
                    tilt=[p.tilt, *(t for t in tilts if t != p.tilt)])
        return p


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
        for angle in [self.full, *(a for a in PATHS["less"] if a < self.full - 1e-6)]:
            p["angle"] = angle
            bad = self.ready(spot, plan)
            if not bad:
                return ""
            why = why or bad
        p["angle"] = self.full
        return why
