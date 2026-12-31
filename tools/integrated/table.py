"""탁자 보기: 휴지 갑, 컵, 병의 자리를 재고 서로 피해 갈 것으로 등록한다."""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

import record_pick as rp
import spot as sp
from bedside_core.safety import body
from bedside_robot import side_pick

from .hide import Alone
from .settings import C
from .snacks import posts as snack_posts
from .stations import Trial

JOBS = ("휴지", "컵", "물", "충전기")
SEE = C["see"]


def fixtures() -> list:
    """책상에 늘 붙어 있는 것들 (body.Post, config.yaml fixtures)."""
    return [body.Post(o["name"], *o["at"], o["half"][0], o["yaw"], o["top"], o["half"][1]) for o in C["fixtures"] or []]


def desk() -> list:
    """늘 있는 것 전부: 붙어 있는 것과 고정대에 세워 둔 충전기. 녹화할 때 손으로 세지 않고 피해 간다 (record_pick.py --many, record_tissue.py)."""
    o = C.get("cable")
    return [*fixtures(), *Table.stood(None, []), *([body.Post(o["name"], *o["at"], o["half"][0], o["yaw"], o["top"], o["half"][1])] if o else [])]


class Table:
    """홈에서 잰 물건들. 물건 하나를 끝낼 때마다 새로 잰다."""
    snacks = ()                                                # 책상에 선 과자들 [body.Post] (_sense가 채운다)
    learned = {}                                               # 모델이 배운 물건 자리 (config.yaml model.learned). 모델이 다 할 때만 run.py가 넣는다
    away = frozenset()                                         # 책상 밖에 보인 것들의 이름 (_sense가 채운다)


    def __init__(self, bottle, cup, charger=None):
        """bottle, cup, charger: record_pick.Station (mode "fetch")."""
        self.charger = charger
        self.bottle, self.cup, self.fixed = bottle, cup, list(bottle.fixed)
        self.trial = Trial(bottle, lambda text: "")

    def survey(self, jobs, ways: bool = True) -> list:
        """보이는 물건들의 자리를 재어 서로 피해 갈 것으로 등록한다. 하려는 일(jobs)을 시작할 수 없는 이유들, 없으면 빈 목록.
        ways=False면 자리만 잰다 (길은 일을 시작할 때 찾는다).
        휴지는 막지 않는다: 가서 보고 집을 자리를 정하고, 없으면 홈으로 돌아온다 (2026-12-29 사용자 요청)."""
        b, c, bad = self.bottle, self.cup, []
        got = self._sense()
        self.box, self.mug, self.at, self.plug = (next(iter(got[k]), None) for k in ("tissue_box", "cup", "bottle", "charger"))
        self.got, self.boxes = got, []
        stood = self.stood(got["charger"])
        snacks = self.snacks                                      # 선 과자만. 접시는 넣지 않는다 (2026-12-31 사용자)
        self.others = [*got["bottle"], *got["cup"], *got["charger"], *stood, *snacks, *self.fixed]  # 휴지를 뽑을 때 피해 갈 것
        paper = self.paper() if len(got["tissue_box"]) == 1 else None
        boxes = [body.Post("휴지 갑", o.x, o.y, o.half, o.yaw, o.top + (self.bottle.c["paper"]["up"] if paper is None else 0.0), o.half2, o.round) for o in got["tissue_box"]] + (paper or [])
        self.boxes = boxes
        c.fixed = [*self.fixed, *got["bottle"], *got["charger"], *stood, *snacks, *boxes]           # 컵을 집을 때 피해 갈 것
        b.fixed = [*self.fixed, *got["charger"], *stood, *snacks, *boxes]          # 컵은 붓는 코드가 따로 잰다
        todo = [("컵", "컵", c.measure), ("물", "물", self.trial.measure)]
        if self.charger:
            self.charger.fixed = [*self.fixed, *got["bottle"], *got["cup"], *snacks, *boxes]
            todo.append(("충전기", "충전기", self.charger.measure))
        for job, name, measure in todo:
            if ways and job in jobs:
                try:
                    measure()
                except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
                    bad.append(("바로 옆에 손" in str(e) and self.long_paper()) or f"{name}: {e}")
        return bad

    def stood(self, seen: list) -> list:
        """고정대에 세워 둔 충전기 [body.Post] (config.yaml stood). 카메라가 알아봤으면(seen) 잰 것을 쓰고 [].
        못 알아보면 고정대 위로 솟은 것을 손으로 보고 막혔다 (2026-12-30 실물: 점 896개, 1339개).
        충전기를 집을 때는 피할 것에 넣지 않는다: 집을 물건이다."""
        o = C.get("stood")
        if not o or any(math.hypot(o["at"][0] - s.x, o["at"][1] - s.y) < 0.05 for s in seen):
            return []
        return [body.Post(o["name"], *o["at"], o["half"][0], o["yaw"], o["top"], o["half"][1])]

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
            for k in ("bottle", "cup", "charger"):
                self.others += [o for o in got[k] if all(math.hypot(o.x - q.x, o.y - q.y) > 0.05 for q in self.others)]
            if got["tissue_box"]:
                self.box, up = got["tissue_box"][0], st.c["paper"]["up"]
                self.boxes = [body.Post("휴지 갑", o.x, o.y, o.half, o.yaw, o.top + up, o.half2, o.round) for o in got["tissue_box"]]
                return np.array([self.box.x, self.box.y])
        return None

    def _sense(self) -> dict:
        """홈에서 보이는 물건들 {label: [body.Post]}. 사진 몇 장을 합친다: 한 장에서 놓친 물건도 피해 가야 한다 (2026-12-29 실물: 병이 가끔 안 잡힘)."""
        got, self.away, self.snacks = {k: [] for k in SEE["rough"]}, set(), []       # away: 책상 밖에 보인 것들의 이름
        for _ in range(SEE["looks"]):
            for label, posts in self._sense_once().items():
                got[label] += [o for o in posts if all(math.hypot(o.x - k.x, o.y - k.y) > 0.05 for k in got[label])]
        return got

    def _sense_once(self) -> dict:
        """크기까지 못 잰 것(일부가 가림, 화면 끝)도 버리지 않고, 솟은 곳에 자로 잰 폭으로 세워 피해 간다."""
        st, got = self.bottle, {k: [] for k in SEE["rough"]}
        img, d, _ = st._new(time.monotonic())
        pose = sp.camera_pose(st.arm.joints(), st.links, st.hand, st.tcp)
        found = st.eyes.find(img)
        self.snacks += [o for o in snack_posts(getattr(st.eyes, "masks", ()), d, st.k, pose) if all(math.hypot(o.x - q.x, o.y - q.y) > 0.05 for q in self.snacks)]
        near = sp.on_desk(found, d, st.k, pose, st.pcfg)
        self.away |= {f.label for f in found if not any(f is n for n in near)}
        for f in (f for f in near if f.label in got and not sp.standing_at(f.mask, d, st.k, pose, self.fixed)):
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
                posts = [body.Post(st.names.get(f.label, f.label), float(x), float(y), max(mine.get("widest", 0.0), mine.get("half", 0.0), SEE["rough"][f.label]), 0.0, top, round=True)]
            here = [o for o in posts if o.top > SEE["table_z"] + 0.005]      # 책상보다 낮은 것은 책상 끝 너머의 것이다 (실물 2026-12-30: 앞 98cm의 휴지 갑, 높이가 음수라 계산이 깨졌다)
            if len(here) < len(posts):
                self.away.add(f.label)
            got[f.label] += here
        return got

    def paper(self):
        """갑 위로 나온 휴지가 실제로 있는 자리 [body.Post], 없으면 []. 못 쟀거나 휴지가 아닐 수 있으면(팔이 이어진 손) None: 갑 위 전체를 막힌 것으로 본다.
        전에는 늘 갑만큼 넓은 기둥으로 봐서 병으로 가는 길이 막혔다 (2026-12-29 실물)."""
        most = self.bottle.c["paper"]
        for _ in range(SEE["looks"]):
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
        """모델에 사진을 주는 policy. 카메라 사진 그대로 준다. config.yaml see.hide를 켜면 그 일(job)에 쓰는 물건만 남기고 지운다 (물건 하나씩 놓고 배운 v1용)."""
        if not SEE["hide"]:
            return policy
        mine = {"휴지": lambda: self.boxes, "컵": lambda: self.got["cup"], "물": lambda: [*self.got["bottle"], *self.got["cup"]]}[job]
        hide = {"휴지": lambda: [o for o in self.others if o not in self.fixed], "컵": lambda: [*self.got["bottle"], *self.got["charger"], *self.boxes], "물": lambda: [*self.boxes, *self.got["charger"]]}[job]
        return Alone(policy, self.bottle, hide, mine)

    def outside(self, job: str) -> str:
        """시킬 물건이 모델이 배운 자리 밖이면 어디로 옮길지. 안이거나 안 보이면 ""."""
        o, name = {"휴지": (self.box, "휴지 갑"), "컵": (self.mug, "컵"), "물": (self.at, "병")}.get(job, (None, ""))
        if o is None or job not in self.learned:
            return ""
        (near, far), (right, left) = self.learned[job]
        cm, out = lambda v: math.ceil(v * 100 + 1), []  # noqa: E731
        if o.x > far:
            out.append(f"로봇 쪽으로 {cm(o.x - far)}cm")
        elif o.x < near:
            out.append(f"로봇에서 멀리 {cm(near - o.x)}cm")
        if o.y > left:
            out.append(f"로봇이 볼 때 오른쪽으로 {cm(o.y - left)}cm")
        elif o.y < right:
            out.append(f"로봇이 볼 때 왼쪽으로 {cm(right - o.y)}cm")
        return f"{name} 자리를 모델이 배우지 않았어요. {', '.join(out)} 옮겨 주세요" if out else ""

    def told(self) -> str:
        where = lambda o: "안 보임" if o is None else f"앞 {o.x * 100:.0f} 왼쪽 {o.y * 100:.0f}cm"  # noqa: E731
        return f"휴지 갑 {where(self.box)} / 컵 {where(self.mug)} / 병 {where(self.at)} / 충전기 {where(self.plug)}"
