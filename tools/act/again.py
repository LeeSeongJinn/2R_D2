"""물건으로 가다가 멈춰 선 자리에서, 잡을 물건과 옆 물건의 자리를 다시 잰다. 로봇을 움직이지 않는다.

카메라가 손목에 있어 지금 향한 쪽만 보인다. 그래서
  - 이 화면에 잘 보이는 것만 고친다. 안 보이거나 끝에 걸린 것은 앞서 잰 자리에 그대로 있다고 본다.
  - 옮겨진 물건의 옛 자리가 이 화면에 비어 보이지 않으면, 옛 자리도 함께 피한다.
  - 이름을 모르는 물건(손 포함)은 여기서 자리를 재지 못한다. 사람이 물건을 옮긴 뒤에는 hand()로 따로 본다.
"""
from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

import spot as sp
from bedside_core.korean import josa
from bedside_core.safety import body

SAME = 0.05         # 이름이 같은 것이 이 안에 있으면 같은 물건이다 [m]
SUNK = 0.02         # 옛 자리에서 이만큼 더 깊이 보이면 그 자리는 비었다 [m]


class Again:
    def __init__(self, st, moved=lambda label, old, new: None):
        """st: record_pick.Station. moved(이름표, 옛 자리 (x, y) 또는 None, body.Post): 옮겨졌거나 새로 보인 것마다 부른다."""
        self.st, self.moved = st, moved

    def _view(self, q) -> tuple:
        st, deep, since = self.st, [], time.monotonic() + self.st.cfg["loop"]["settle_s"]
        for _ in range(st.c["depth_frames"]):
            img, d, since = st._new(since)
            deep.append(d)
        d = sp.middle(deep)
        return st.eyes.find(img), d, sp.camera_pose(q, st.links, st.hand, st.tcp)

    def _whole(self, f, d) -> bool:
        return not (np.asarray(f.mask) & ~sp.inside(d.shape, self.st.keep, self.st.c["edge_px"])).any()

    def _empty(self, o, d, pose) -> bool:
        """물건 o가 있던 자리가 이 화면에 다 들어오고, 거기가 비어 보이는지."""
        st = self.st
        p = body.shell(o, o.top - 0.05)
        u = np.round(sp.pixels(p, st.k, pose)).astype(int)
        far = (p - pose[:3, 3]) @ pose[:3, 2]
        if (far < 0.05).any() or not ((u >= 0) & (u < d.shape[::-1])).all() or not sp.inside(d.shape, st.keep, 0)[u[:, 1], u[:, 0]].all():
            return False
        z = d[u[:, 1], u[:, 0]]
        ok = z > 0
        return ok.sum() > 0.5 * len(z) and float((z[ok] > far[ok] + SUNK).mean()) > 0.9

    def others(self, q, others, skip: str = "", view=None) -> tuple:
        """(고친 옆 물건들 [body.Post], 바뀐 것을 알리는 글들). skip: 옆 물건으로 보지 않을 이름표."""
        st, out, told, shift = self.st, list(others), [], self.st.cfg["side"]["shift"]
        seen, d, pose = view or self._view(q)
        named = set(st.names.values())
        stuck = [o for o in out if o.name not in named]                    # 멀티탭처럼 붙어 있는 것. 카메라가 다른 물건으로 알아봐도 고치지 않는다
        for f in seen:
            if f.label == skip or not self._whole(f, d) or sp.standing_at(f.mask, d, st.k, pose, stuck):
                continue
            try:
                posts = sp.around(sp.table_of([f], d, st.k, pose, "", st.names, st.pcfg), "", st.names, st.all_things)
            except sp.NotYet:
                continue
            for p in posts:
                old = min((o for o in out if o.name == p.name), key=lambda o: math.hypot(o.x - p.x, o.y - p.y), default=None)
                gap = math.inf if old is None else math.hypot(old.x - p.x, old.y - p.y)
                if gap <= shift:
                    continue
                if old is not None and (gap <= SAME or self._empty(old, d, pose)):
                    out.remove(old)
                    p = replace(p, top=max(p.top, old.top))                # 갑 위의 휴지처럼 더 높게 잡아 둔 것은 그대로
                    told.append(f"{josa(p.name, '이가')} {gap * 100:.0f}cm 옮겨졌어요")
                    self.moved(f.label, (old.x, old.y), p)
                else:
                    told.append(f"{josa(p.name, '이가')} 새로 보여요")
                    self.moved(f.label, None, p)
                out.append(p)
        return out, told

    def __call__(self, q, others, spot) -> tuple:
        """(잡을 물건의 새 자리, 안 옮겨졌거나 못 쟀으면 None / 고친 옆 물건들 / 알릴 글들)."""
        st, view = self.st, self._view(q)
        others, told = self.others(q, others, st.label, view)
        try:
            new = sp.again([f for f in view[0] if self._whole(f, view[1])], view[1], st.k, view[2], st.label, st.thing, st.pcfg, st.c, spot)
        except sp.NotYet:
            new = None
        gap = 0.0 if new is None else math.hypot(new.x - spot.x, new.y - spot.y)
        if gap <= st.cfg["side"]["shift"]:
            new = None                                                     # 자세가 달라 몇 mm 다르게 재진 것이다. 잡기 직전에 한 번 더 잰다
        else:
            told.append(f"{josa(st.thing['name'], '이가')} {gap * 100:.0f}cm 옮겨졌어요")
            st.spot = new
            self.moved(st.label, (spot.x, spot.y), body.Post(st.thing["name"], new.x, new.y, st.thing.get("widest", st.thing["half"]), new.yaw, new.top,
                                                             st.thing.get("half2", 0.0), st.thing.get("round", False)))
        st.cfg["others"] = others
        return new, others, told

    def hand(self, q, spot, others) -> bool:
        """잡을 물건 옆에 손이나 모르는 것이 있는지. 사람이 물건을 옮긴 뒤 다시 움직이기 전에 본다."""
        st = self.st
        seen, d, pose = self._view(q)
        try:                                                               # 막 옮긴 자리도 본다
            here = [spot, sp.again(seen, d, st.k, pose, st.label, st.thing, st.pcfg, st.c, spot)]
        except sp.NotYet:
            here = [spot]
        view = [(st._known(seen, d, pose), d, pose)]
        return any(st._crowded(at, view, others) for at in here)


__all__ = ["Again"]
