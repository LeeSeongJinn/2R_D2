"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다 (--check 제외). 사람이 비상정지 버튼 옆에서 직접 실행한다.

휴지 뽑기 시범을 녹화한다 (2026-12-30 사용자: 컵, 병, 휴지를 모두 다시 녹화). 카메라 토픽이 켜져 있어야 한다: CAM_FPS=30 tools/robot/camera_topic.sh

  tools/robot/arm_run.sh tools/act/record_tissue.py --check   안 움직임: 갑과 옆 물건을 재고, 갑 위로 갈 길이 있는지 본다
  tools/robot/arm_run.sh tools/act/record_tissue.py --test    한 번, 천천히, 묻지 않고 몇 초 뒤. 처음에는 이것부터 (학습에는 안 쓴다)
  tools/robot/arm_run.sh tools/act/record_tissue.py           녹화: 갑을 놓고 Enter → 뽑아 올린다 (여기까지 저장) → 홈에서 휴지를 놓는다

모델 없이 간다: 홈에서 깊이로 갑을 재고, 갑 위까지 손끝이 곧장 가고, 거기서 휴지를 재어 뽑는다. 다른 물건이 길에 있으면 출발하지 않는다.
저장하는 곳은 data/vla/tissue_many/<시각>/. 놓을 자리는 프로그램이 알려 준다. 멈추기: 비상정지, Ctrl+C, 카메라 창에서 스페이스나 글자 키.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import integrated  # noqa: E402,F401  (tools/act를 찾게)
import record_pick as rp  # noqa: E402
import spot as sp  # noqa: E402
from bedside_core.safety import body, joint_path  # noqa: E402
from bedside_robot import act_run, side_pick, top_pick  # noqa: E402
from bedside_robot.act_run import Halt  # noqa: E402
from bedside_vla.record import check_episode, usable  # noqa: E402
from integrated.jobs import BoxRun  # noqa: E402
from integrated.settings import C  # noqa: E402
from integrated.table import desk  # noqa: E402

ROOT, rt, HAND = rp.ROOT, rp.rt, C["hand"]
EMPTY = ("빈손이에요", "올리다가 놓쳤어요")


class NoModel:
    """갑 위까지 갈 길이 없을 때만 불린다."""

    def ask(self, *_):
        raise Halt("휴지 갑 위로 곧장 갈 길이 없어요. 갑을 조금 옮겨 주세요")


class Pull(BoxRun):
    """그리퍼를 닫은 때를 녹화에 남기는 휴지 뽑기."""
    rec = way = None                                              # way: 갑 위까지 가는 점들
    unsure = False
    below, hangs, least = None, 0.0, 0.0                          # below(관절): 손끝 아래가 가려진 비율. least: 이만큼이면 휴지가 매달린 것
    up = None                                                     # 낮은 곳에서 올라갈 때의 가속도. 내려갈 때는 힘 한계가 8N이라 올리지 않는다

    def _move(self, now, points, easing: bool = False) -> None:
        """조금이라도 낮으면 구간 전체가 느려진다. 그래서 speed.low.below를 지나는 길은 그 바로 위에서 둘로 나눠 간다. 낮은 쪽의 속도와 힘 한계는 그대로다."""
        k = 0 if easing or not self.up else self._cut(now, points)
        if k and not side_pick.guard(now, points, self.shape):      # 길 전체가 되는 것을 먼저 본다. 안 되면 나누지 않고 아래에서 거절한다
            self._part(now, points[:k])
            now, points = np.asarray(self.arm.joints(), float), points[k:]
        self._part(now, points, easing)

    def _cut(self, now, points) -> int:
        """앞에서 몇 점까지를 따로 갈지. 나눌 것이 없으면 0."""
        edge = self.c["speed"]["low"]["below"] + 0.005
        high = [self._tip(q)[0][2] > edge for q in (now, *points)]
        if high[0] == high[-1]:
            return 0
        k = high.index(not high[0])                                 # 처음으로 높낮이가 바뀐 점
        k = k - 1 if high[0] else k                                 # 두 점 모두 높은 쪽에서 나눈다
        return k if 0 < k < len(points) and all(high[k:] if high[-1] else high[:k + 1]) else 0

    def _part(self, now, points, easing: bool = False) -> None:
        was = self.c
        if self.up and self._tip(points[-1])[0][2] > self._tip(now)[0][2]:
            self.c = {**was, "speed": {**was["speed"], "low": {**was["speed"]["low"], "acc": self.up}}}
        try:
            super()._move(now, points, easing)
        finally:
            self.c = was

    def _to_seen(self) -> bool:
        way, self.way = self.way, None
        if not way:
            return False
        self._go(way, "휴지 갑 위로 가기")
        self._look()                                              # 멈춘 뒤에 찍은 사진이 올 때까지
        return True

    def _close(self) -> None:
        self.rec.event("close")
        try:
            super()._close()
        except Halt as e:                                         # 한 겹짜리 휴지는 물려 있어도 빈손과 같은 0.7mm로 재진다 (실물 2026-12-30, 2회). 올려 보고 정한다
            if str(e) != EMPTY[0]:
                raise
            self.say("닫은 폭이 얇습니다. 올려 보고 휴지가 있는지 봅니다")
        self.rec.event("close_done", width=round(self.r.widths[-1] * 1000, 1))

    def _lifted(self) -> bool:
        """올렸으면 뽑은 것으로 친다. 폭도 얇고 손끝 아래도 덜 가려졌으면 unsure로 적어, 학습 전에 사진으로 확인한다.
        폭이나 깊이로 놓쳤다고 한 4회가 모두 실제로는 물고 있었다 (실물 2026-12-30 16:17~16:31)."""
        q = np.asarray(self.arm.joints(), float)
        if self._tip(q)[0][2] < self.c["done_z"]:
            return False
        self.r.widths.append(self.arm.width())
        self.hangs = self.below(q)
        self.say(f"손끝 아래가 가려진 비율 {self.hangs * 100:.0f}%, 닫은 폭 {self.r.widths[-1] * 1000:.1f}mm")
        self.unsure = self.r.widths[-1] <= self.c["gripper"]["held_width"] and self.hangs < self.least
        if self.unsure:
            self.say("휴지를 물었는지 확실하지 않습니다. 못 뽑았으면 다음 Enter 대신 '실패'를 치세요")
        return True


PAPER = 0.17      # 갑 가운데에서 이 안에 있는 밝고 색이 옅은 조각은 휴지나 갑의 모서리다 [m] (임시값)
PALE = (60, 110, -5)     # 조각의 가운데 화소가 채도 이하, 밝기 이상, 빨강-파랑 이하이면 휴지. 오늘 기록: 휴지 21~32, 161~188, -12~-22 / 사람 손 29~42, 151~165, +17~+25
SPECK = 40               # 점이 이보다 적은 조각은 깊이 얼룩이다. 사람 손은 조각마다 700점 넘게 보였다 (임시값)
WAIT = 15                # 갑 옆의 손이 빠지기를 기다리며 다시 보는 횟수 (임시값)
SHORT = 0.10      # 먼 갑 앞에 이만큼까지 덜 가서 선다 [m]. 잰 휴지까지 aim.shift_max(15cm)를 넘지 않게 (임시값)


def not_paper(lumps: list, xy, img, depth_m, k, pose, reach: float = PAPER) -> list:
    """모르는 조각들에서 뽑을 휴지를 뺀 것. 갑 가운데(xy)에서 reach 안이고, 그 조각이 휴지처럼 밝고 옅고 푸르스름하면 휴지다.
    사람 손은 붉고 옷은 짙거나 어두워 남는다. 이어진 덩어리로 보면 잔 얼룩이 휴지와 사람을 한 덩어리로 이었다 (실물 2026-12-30 17:05)."""
    near = [o for o in lumps if np.hypot(o.x - xy[0], o.y - xy[1]) < reach]
    if not near:
        return lumps
    d = np.asarray(depth_m)
    v, u = np.nonzero(d > 0)
    p = sp._points(d, np.ones(d.shape, bool), k, pose)
    bgr = cv2.resize(img, (d.shape[1], d.shape[0]))
    hsv, warm = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), bgr[..., 2].astype(int) - bgr[..., 0]
    out = []
    for o in lumps:
        if any(o is n for n in near):
            at = (np.abs(p[:, 0] - o.x) < 0.02) & (np.abs(p[:, 1] - o.y) < 0.02) & (p[:, 2] > rp.TABLE_Z + 0.03)
            c = hsv[v[at], u[at]]
            if at.sum() < SPECK or (np.median(c[:, 1]) < PALE[0] and np.median(c[:, 2]) > PALE[1] and np.median(warm[v[at], u[at]]) < PALE[2]):
                continue
        out.append(o)
    return out


class Station(rp.Station):
    """휴지 갑을 놓고 뽑기를 되풀이하며 녹화한다. 옆 물건을 재는 것은 record_pick과 같다."""

    def __init__(self, arm, cam, eyes, act: dict, cup: dict, stream, root: Path, mode: str, box, aim, fixed=()):
        """act: 휴지 설정 (act.yaml). cup: 컵 설정, 그리퍼 모양과 옆 물건을 피하는 기준을 쓴다. box, aim: real_trial.box_finder, aimer"""
        thing = {**cup["things"]["cup"], "label": "tissue_box", "name": "휴지 갑", "task": act["smolvla"]["task"]}
        super().__init__(arm, cam, eyes, {**cup, "things": {"tissue": thing}}, "tissue", stream, root, mode, None, True)
        self.act, self.box, self.aim, self.fixed, self.why = act, box, aim, [*self.fixed, *fixed], ""

    def shape(self) -> dict:
        return {**self.cfg, "limits": self.act["limits"], "others": self.cfg.get("others", [])}

    def find(self) -> np.ndarray:
        """홈에서 잰 갑 가운데 (x, y). 옆 물건도 함께 잰다. 못 재면 NotYet."""
        q = np.asarray(self.arm.joints(), float)
        if not rt.at_home(self.arm, self.act):
            raise sp.NotYet("홈 자세가 아니에요")
        self.box.near = None                                     # 홈에서는 새로 찾는다
        img, d, _ = self._new(time.monotonic())
        pose, self.table, self.views = sp.camera_pose(q, self.links, self.hand, self.tcp), [], []
        every = self.eyes.find(img)
        self._around([f for f in every if not sp.standing_at(f.mask, d, self.k, pose, self.fixed)], d, pose)
        if self.box(q) is None:
            raise sp.NotYet("휴지 갑이 안 보여요")
        x, y = (float(v) for v in self.box.center)
        top, size = sum(self.act["gate"]["top"]) / 2, self.act["gate"]["size"]
        self.views = [(self._known(every, d, pose), d, pose)]
        # 갑 옆에 모르는 것이 있어도 막지 않고 피해 간다 (2026-12-30 사용자). 갑과 그 위의 휴지는 뺀다
        near = side_pick.Spot(x, y, top, 0.0, top + self.c["paper"]["up"], rp.TABLE_Z)
        self.lumps = sp.lumps(self.views[0][0], d, self.k, pose, near, {"half": size * 0.7, "round": True}, self.c, self.cfg["others"])
        self.lumps = not_paper(self.lumps, (x, y), img, d, self.k, pose)
        self.cfg["others"] = [*self.cfg["others"], *self.lumps]
        return np.array([x, y])

    def above(self, xy) -> list:
        """홈에서 갑 위(aim.turn_z 바로 위)에 손을 수직으로 세운 자세까지, 관절마다 곧장. 닿지 않거나 범위 밖이면 [].
        멀어서 그 높이로는 닿지 않으면 로봇 쪽으로 SHORT까지 덜 가서 선다. 거기서 재고 낮게 뻗어 집는다 (2026-12-30 사용자: 먼 자리도 되게)."""
        c, home, xy = self.act, np.asarray(self.act["start_joints"], float), np.asarray(xy, float)
        r = joint_path.frame(home, c["limits"]["links"])[1]
        for back in np.arange(0.0, SHORT + 1e-6, 0.02):
            x, y = xy * (1 - back / np.hypot(*xy))
            q = top_pick._above(home, NS(x=float(x), y=float(y)), c["aim"]["turn_z"] + 0.005, math.atan2(r[1, 0], r[0, 0]), c["limits"]["links"], c["aim"]["turn_step"])
            way = [] if q is None else list(joint_path.split(home, [q], 0.05)[1:])
            if way and not joint_path.check(home, way, c["limits"]):
                return way
        return []

    def path_to(self, xy) -> list:
        """갑 위까지 관절이 가장 덜 돌게 곧장 가는 점들. 갈 수 없으면 NoWay."""
        home, way = np.asarray(self.act["start_joints"], float), self.above(xy)
        if not way:
            raise side_pick.NoWay("휴지 갑 위로 곧장 갈 길이 없어요. 갑을 조금 옮겨 주세요")
        why = side_pick.guard(home, way, self.shape())
        if why:
            raise side_pick.NoWay(f"{why}. 조금 떨어뜨려 주세요")
        return way

    def reaches(self, xy) -> bool:
        """그 자리의 갑을 홈에서 통째로 볼 수 있고, 위로 가서 내려갔다가 다시 올라올 수 있는지 (보통 크기의 갑과 휴지로 셈)."""
        c, half, top = self.act, self.act["gate"]["size"] / 2, sum(self.act["gate"]["top"]) / 2
        home, links = np.asarray(c["start_joints"], float), c["limits"]["links"]
        corners = [[xy[0] + a * half * 1.4, xy[1] + b * half * 1.4, z] for a in (-1, 1) for b in (-1, 1) for z in (0.0, top)]
        u = sp.pixels(np.array(corners), self.k, sp.camera_pose(home, self.links, self.hand, self.tcp))
        w, h = self.c["image"]
        if not ((u > 5) & (u < [w - 5, h - 5])).all():
            return False
        cfg = {**self.shape(), "others": self.fixed}
        way = self.above(xy)
        if not way or side_pick.guard(home, way, cfg):
            return False
        above = act_run.over(way[-1], NS(x=float(xy[0]), y=float(xy[1]), angle=0.0), c)
        down = above and joint_path.line(above[-1], [*xy, top + c["tissue"]["tip_clear"][0]], links)
        return bool(down) and not joint_path.check(above[-1], down, c["limits"]) and not side_pick.guard(above[-1], down, cfg) and act_run.rise(down[-1], c) is not None

    def place(self, rng) -> tuple:
        some = self.far_apart(rng, self.c["many"]["box"], self.act["gate"]["size"] * 0.7, lambda xy: True)
        return next((xy for xy in some if self.reaches(xy)), some[0])

    def asks(self, rng) -> str:
        x, y = self.place(rng)
        return (f"[{len(self.spots)}/{self.c['many']['box']['want']}]\n  휴지 갑을 앞 {x * 100:.0f} {'왼쪽' if y > 0 else '오른쪽'} {abs(y) * 100:.0f}cm쯤에 놓고, "
                "휴지를 세워 주세요. 다른 물건도 1~3개 놓되 갑 바로 옆은 비워 두세요")

    def once(self, xy, way) -> str:
        """한 번 뽑아 홈에서 놓는다. 로봇이 멈춰 선 채로 끝났으면 이유."""
        c, test = copy.deepcopy(self.act), self.mode == "test"
        self.arm.speed, self.watch.why = c["speed"], ""
        self.rec.begin(task=self.thing["task"], said="", object=self.root.name, thing=self.label, xy=np.round(xy * 1000, 1).tolist(), speed_tip=c["speed"]["tip"],
                       others=[[o.name, round(o.x * 1000), round(o.y * 1000)] for o in self.cfg["others"]])
        self.rec.event("open_done", width=round(self.arm.width() * 1000, 1))
        run = Pull(c, self.arm, self.cam, NoModel(), self.watch, lambda s: print("  " + s, flush=True), lambda text: "", self.box, self.aim, shape=self.shape())
        self.aim.near = self.box.near = xy
        run.up = None if test else self.c["many"]["box_fast"]["up"]
        run.below, run.least = self.below, self.c["many"]["hang"]["least"]
        run.rec, run.hint, run.way = self.rec, xy, way            # hint가 있으면 모델에 묻기 전에 way로 간다
        r = run.run()
        self.rec.meta.update(hangs=round(run.hangs, 2), unsure=run.unsure, why=r.reason if not r.ok else "", aim=r.aim, width_mm=round(r.widths[-1] * 1000, 1) if r.widths else None)
        self.rec.end("test" if test and r.ok else "success" if r.ok else "fail")
        bad = check_episode(self.rec.last)
        self.why = "" if r.ok else r.reason
        print(f"  {'뽑았습니다' if r.ok else '못 뽑음: ' + r.reason} (사진 {len(self.rec.frames)}장{', 저장 문제: ' + ', '.join(bad) if bad else ''})", flush=True)
        self.note(r, bad)
        if r.ok and not test and not bad:
            self.spots.append(self.rec.meta["xy"])
        if r.reason in EMPTY and not run.pressed and not self.watch():      # 쥔 것이 없다. 열고 돌아간다
            self.arm.open_gripper()
            run.far = self.arm.width() >= c["gripper"]["open_min"]
        if not r.ok and not run.far:
            return r.reason
        why = rt.go_home(self.arm, {**c, "side": self.cfg["side"], "body": self.cfg["body"], "others": self.cfg["others"]}, self.watch)
        if why:
            return f"홈으로 가지 못함: {why}"
        return self.let_go() if r.ok else ""

    def below(self, q) -> float:
        """멈춰 선 손끝 바로 아래 화면에서, 가까운 것에 가렸거나 깊이가 빈 자리의 비율. 휴지는 카메라에 너무 가까워 깊이가 거의 비어 나온다."""
        h, d = self.c["many"]["hang"], self._new(time.monotonic() + self.cfg["loop"]["settle_s"])[1]
        p, r = joint_path.frame(q, self.links)
        pose, ends = sp.camera_pose(q, self.links, self.hand, self.tcp), np.array([p + r[:, 2] * v for v in h["down"]])
        u = sp.pixels(ends, self.k, pose)
        far = float((np.linalg.inv(pose) @ np.r_[ends[-1], 1.0])[2])
        x0, y0 = np.maximum(u.min(0) - h["pad"], 0).astype(int)
        x1, y1 = int(u[:, 0].max() + h["pad"][0]), int(u[:, 1].max())
        part = d[y0:y1, x0:x1]
        return float((part < far).mean()) if part.size else 0.0             # 빈 깊이는 0이라 함께 세어진다

    def let_go(self) -> str:
        wait = HAND["catch_s"] if self.mode == "test" else self.c["many"]["box_fast"]["catch_s"]
        print(f"  휴지를 받아 주세요. {wait:g}초 뒤 놓습니다", flush=True)
        time.sleep(wait)
        self.arm.open_gripper()
        return ""

    def note(self, r, bad: list) -> None:
        if self.mode == "mock":
            return
        rp.LOG.parent.mkdir(exist_ok=True)
        with rp.LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "thing": "tissue", "mode": self.mode, "ok": r.ok, "reason": r.reason, "episode": str(self.rec.last), "bad": bad,
                                "closed_at": r.closed_at, "aim": r.aim, "peak_n": r.peak_n, "widths": r.widths, "trace": r.trace}, ensure_ascii=False, default=float) + "\n")

    def look_once(self) -> tuple:
        xy = self.find()
        return xy, self.path_to(xy)

    def loop(self, rng=None) -> int:
        test = self.mode == "test"
        rng, want = rng or np.random.default_rng(), self.c["many"]["box"]["want"]
        if self.arm.width() < self.act["gripper"]["open_min"]:
            print("그리퍼가 닫혀 있어 시작하지 않습니다")
            return 1
        if not test:
            print("⚠ 비상정지 옆에서 하세요. 물건은 팔이 홈에 있을 때만 만집니다. 맞은편에 앉아 있으면 얼굴이 찍힙니다", flush=True)
        while len(self.spots) < want or self.mode == "test":
            said = "" if test else rp.wait(f"{self.asks(rng)}\n  손을 뗀 뒤 Enter (q = 끝, 실패 = 방금 녹화를 뺌)", self.show)
            if said == "q":
                break
            if said:
                print("  방금 것을 뺐습니다" if said == "실패" and self.rec.mark("fail") else "  Enter, q, 실패 중에 하나를 눌러 주세요")
                self.spots = self._old_spots()
                continue
            try:
                xy, way = self.look_once()
                for i in range(WAIT):                        # Enter를 누르고 손을 빼는 사이면 기다렸다가 바로 출발한다. 끝까지 있어도 길이 비면 간다
                    if not any(np.hypot(o.x - xy[0], o.y - xy[1]) < PAPER for o in self.lumps):
                        break
                    if not i:
                        print("  갑 옆에 손 같은 것이 보입니다. 비키면 바로 출발합니다", flush=True)
                    time.sleep(0.3)
                    xy, way = self.look_once()
            except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
                print(f"  출발하지 않음: {e}")
                if test:
                    return 1
                continue
            near = ", ".join(o.name for o in self.cfg["others"] if o not in self.lumps)
            print(f"  휴지 갑: 앞으로 {xy[0] * 100:.0f}, 왼쪽으로 {xy[1] * 100:.0f}cm. 옆 물건: {near or '없음'}{f', 모르는 것 {len(self.lumps)}곳은 피해 감' if self.lumps else ''}", flush=True)
            why = self.once(xy, way)
            if why:
                print(f"로봇이 서 있습니다: {why}. 더 움직이지 말고 알려 주세요")
                return 1
            if self.mode == "test":
                return 1 if self.why else 0
        print(f"학습에 쓸 수 있는 녹화 {len(usable(self.root))}회 ({self.root})")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    mode = "check" if a.check else "test" if a.test else "record"
    if mode == "record" and not rp.tested("tissue"):
        raise SystemExit("먼저 --test로 한 번 성공해야 합니다: tools/robot/arm_run.sh tools/act/record_tissue.py --test")
    from fetch_server import zones
    files = [rp.load_config(rp.config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")]
    act = zones(copy.deepcopy(files[0]), "real")
    act["speed"] = rt.pick_speed(act["speed"], a.test)
    cup = zones(rp.top_pick.setup(*copy.deepcopy(files), "cup", moves=not a.check), "real")
    if mode == "record":                                          # 컵, 병 녹화와 같은 속도로 (2026-12-30 사용자: 휴지도 빠르게). 멈추는 한계와 힘 한계는 그대로
        rp.quicker(fast := {**cup, "speed": act["speed"]})
        box = cup["record"]["many"]["box_fast"]
        act["speed"] = {**fast["speed"], "acc": box["acc"], "few": box["few"], "low": {**fast["speed"]["low"], "acc": box["low"], "few": None}}
    rt.warn_zones()
    cam = rp.topic_camera()
    if cam is None:
        raise SystemExit("카메라 토픽이 없습니다. 다른 터미널에서 먼저: CAM_FPS=30 tools/robot/camera_topic.sh")
    eyes = stream = None
    try:
        gap = np.median(np.diff([cam.read()[2] for _ in range(9)]))
        if gap > 0.045 and mode != "check":
            raise SystemExit("카메라가 느립니다. 30장/초로 다시 켜 주세요: CAM_FPS=30 tools/robot/camera_topic.sh")
        rp.right_camera(cam, cup["record"])
        eyes = rp.open_eyes(rp.settings()["eyes"])
        real = rp.load_config(rp.config_path(ROOT, "real.yaml"))
        arm = rt.connect(act, real)
        if mode != "check":
            from bedside_vla.stream import RobotStream
            stream = RobotStream(real["arm"]["id"], cup["record"]["force_hz"])
        st = Station(arm, cam, eyes, act, cup, stream, ROOT / cup["record"]["dir"], mode, rt.box_finder(cam, act), rt.aimer(cam, act), desk())
        if mode == "check":
            try:
                xy, _ = st.look_once()
            except (sp.NotYet, side_pick.NoWay) as e:
                print(f"출발하지 않음: {e}")
                return 1
            print(f"휴지 갑: 앞으로 {xy[0] * 100:.0f}, 왼쪽으로 {xy[1] * 100:.0f}cm. 갈 수 있습니다. 확인만 했고 움직이지 않았습니다")
            return 0
        if a.test or not rt.at_home(arm, act):
            print(f"⚠ {st.cfg['go_wait_s']:g}초 뒤 팔이 움직입니다 (그만두기: Ctrl+C). 비상정지 옆에 서고, 팔 근처를 비우세요", flush=True)
            try:
                time.sleep(st.cfg["go_wait_s"])
            except KeyboardInterrupt:
                return 0
        with st.watch:
            if not rt.start_at_home(arm, act, st.watch, True):
                return 1
            return st.loop()
    finally:
        for x in (stream, eyes, cam):
            if x is not None:
                x.close()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)          # 로봇 연결의 스레드가 남아 있으면 끝날 때 "terminate called"로 죽는다 (record_pick.py와 같다)
