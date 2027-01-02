"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다 (--check, --mock 제외). 사람이 비상정지 버튼 옆에서 직접 실행한다.

물건을 잡아 올리는 시연을 녹화한다. --thing bottle(기본)·cup은 옆에서, charger는 위에서 잡는다. 카메라 토픽이 켜져 있어야 한다: CAM_FPS=30 tools/robot/camera_topic.sh

  python tools/act/record_pick.py --check    로봇을 움직이지 않는다: 병 찾기, 자리 재기, 길 검사
  python tools/act/record_pick.py --mock     가짜 팔과 진짜 카메라로 녹화까지 (임시 폴더에 저장)
  python tools/act/record_pick.py --test     실제로 한 번, 천천히, 구간마다 Enter. 처음에는 이것부터 (학습에는 안 쓴다)
  python tools/act/record_pick.py --test --go      위와 같되 묻지 않는다: 알리고 몇 초 뒤 집어 올렸다가 제자리에 놓고 홈으로. 멈추면 그 자리에 서 있는다
  python tools/act/record_pick.py --test --near    위와 같되 힘 한계는 사람에게 건넬 때의 것(내려갈 때 8N)으로. 병을 건네기 전에 헛멈춤이 없는지 본다
  python tools/act/record_pick.py --vla      모델(SmolVLA)이 가까이까지 데려가고 재어서 잡는다. 천천히, 구간마다 Enter. 모델 서버(8790)를 먼저 켠다 (학습에는 안 쓴다)
  python tools/act/record_pick.py            녹화: 병을 놓고 Enter → 잡아 올린다(여기까지 저장) → 제자리에 내려놓고 홈으로

  python tools/act/record_pick.py --thing cup --auto 50    모두 50회가 될 때까지 스스로: 잡아 올리고(저장) → 다른 빈 자리에 내려놓고 → 홈 → 다시. 문제가 생기면 멈춰서 묻는다

  python tools/act/record_pick.py --thing cup --many        여러 물건을 놓고 말한 것만 집는 녹화. 배치는 프로그램이 알려 준다 (길 안 막힘 / 막힘 / 도중에 옮김).
                                                            도중에 옮길 때는 팔이 멈춰 기다린다. 그동안은 녹화하지 않는다. data/vla/<물건>_many에 저장
                                                            처음에는 --many --test로 한 번, 천천히, 묻지 않고 몇 초 뒤 (학습에는 안 쓴다).
  python tools/act/record_pick.py --thing cup --many --auto 40      위와 같되 잡은 물건은 스스로 다른 빈 자리로 옮기며 모두 40회까지. 다른 물건은 피해 가고 건드리지 않는다.
                                                            컵과 병은 물건 가까이에서 일부러 2~5cm 벗어났다가 돌아와 집는다 (2026-12-31, stray.py). data/vla/<물건>_back에 따로 저장하고 횟수도 따로 센다
                                                            처음에는 --many --test로 한 번. 이것도 벗어났다가 돌아온다. 물건 하나만 있어도 된다
                                                            놓을 자리는 길이 있는 곳으로 권한다. 멀티탭·고정대는 그대로 두고 한다. 휴지는 record_tissue.py

녹화할 때는 되는 길 가운데 가장 짧은 길로 간다 (side.yaml record.shortest). 병은 똑바로 잡는 길들 가운데서.

자리는 매번 카메라로 새로 잰다: 홈에서 한 번, 가까이 가서 한 번 더 (티슈와 같은 방법). 저장하는 곳은 data/vla/<물건>/<시각>/ (형식은 bedside_vla/record.py).
움직이는 동안 멈추기: 비상정지, Ctrl+C, 카메라 창에서 스페이스나 글자 키 (Enter는 무시).
시험 전용이다: 사람 감시가 없으므로 팔이 지나가는 곳에 아무도 없을 때만 쓴다.
"""
import argparse
import itertools
import json
import math
import os
import select
import sys
import tempfile
import threading
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("tools/act", "tools/probe", "ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot", "ros2_ws/src/bedside_vla", "ros2_ws/src/bedside_perception"):
    sys.path.insert(0, str(ROOT / _p))
import real_trial as rt  # noqa: E402
import spot as sp  # noqa: E402
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.korean import josa  # noqa: E402
from bedside_core.safety import body, joint_path  # noqa: E402
from bedside_robot import plug, put_back, side_pick, top_pick  # noqa: E402
from bedside_robot.act_run import Halt, Touch  # noqa: E402
from bedside_robot.give import slow_cfg  # noqa: E402
from bedside_robot.vla_side import VlaSideRun  # noqa: E402
from bedside_vla.client import PolicyClient, model_for  # noqa: E402
from bedside_vla.record import Recorder, check_episode, usable  # noqa: E402
from cam import topic_camera  # noqa: E402
from eyes import open_eyes, settings  # noqa: E402

LOG = ROOT / "logs/pick_trials.jsonl"
MANY = {"free": ("길 안 막힘", "다른 물건을 1~3개 놓되 로봇에서 가는 길은 비워 두세요."),
        "blocked": ("길 막힘", "다른 물건으로 로봇에서 가는 길을 막아 주세요 (바로 앞이나 옆)."),
        "moved": ("도중에 옮김", "다른 물건도 1~3개 놓으세요. 가다가 팔이 멈추면 그때 옮깁니다.")}
TABLE_Z = -0.005                                           # 놓을 자리를 권할 때만 쓰는 테이블 높이. 집을 때는 카메라로 잰다
TEXT = {"far": "멀리서 오기", "front": "앞에 서기", "near": "다가가기", "up": "올리기"}


def wait(prompt: str, show=lambda: None) -> str:
    """터미널에 친 글을 기다린다. 그동안 show()로 화면을 새로 그린다. 움직이는 동안 미리 눌린 Enter는 버린다 (다음 회가 저절로 시작되지 않게)."""
    if sys.stdin.isatty():
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    print(prompt, end=" ", flush=True)
    while not select.select([sys.stdin], [], [], 0.03)[0]:
        show()
    line = sys.stdin.readline()
    return line.strip() if line else "q"


def quicker(cfg: dict) -> None:
    """녹화할 때의 속도 (record.speed). 멈추는 한계(tip_max)와 힘 한계는 바꾸지 않는다."""
    fast, was = cfg["record"]["speed"], cfg["speed"]
    cfg["speed"] = {**was, **fast, "low": {**was["low"], **fast["low"]}}
    cfg["side"]["high_first"] = cfg["record"]["high_first"]


def right_camera(cam, c: dict) -> None:
    """배울 때와 같은 크기의 사진이 아니면 끝낸다."""
    h, w = cam.read()[0].shape[:2]
    if [w, h] != list(c["image"]):
        raise SystemExit(f"카메라 사진이 {w}x{h}입니다. {c['image'][0]}x{c['image'][1]}이어야 녹화합니다. 카메라를 USB3 자리(5000Mbps)에 꽂고 카메라를 다시 켜 주세요")


def tcp_of(q_deg, links) -> list:
    """관절각(도) → 손끝 [mm 3개, ZYZ 도 3개]. 두산 fkin과 같은 모양."""
    p, r = joint_path.frame(np.radians(q_deg), links)
    return [*(p * 1000).tolist(), math.degrees(math.atan2(r[1, 2], r[0, 2])), math.degrees(math.acos(max(-1.0, min(1.0, r[2, 2])))), math.degrees(math.atan2(r[2, 1], -r[2, 0]))]


def eye_of(links):
    """관절각 → 손목 카메라의 자세 (4x4, 로봇 기준 m)를 주는 함수."""
    vis = ROOT / "vision/config"
    hand = np.load((vis.parent / load_config(vis / "config.yaml")["capture"]["hand_eye_file"]).resolve())
    tcp = load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"]
    return lambda q: sp.camera_pose(q, links, hand, tcp)


class MockStream:
    """가짜 팔의 관절을 100Hz로 받아 적는다."""

    def __init__(self, arm):
        self.arm, self.rows, self.on = arm, [], True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while self.on:
            self.rows.append((time.monotonic(), np.degrees(self.arm.joints()).tolist()))
            time.sleep(0.01)

    def between(self, t0: float, t1: float) -> tuple:
        time.sleep(0.05)
        rows = [r for r in list(self.rows) if t0 - 0.2 <= r[0] <= t1 + 0.2]
        return rows, [(t, {"force": [0.0] * 6, "joint_torque": [0.0] * 6, "ext_torque": [0.0] * 6}) for t, _ in rows[::3]]

    def close(self) -> None:
        self.on = False


class Stuck(RuntimeError):
    """돌아보다가 멈춰 그 자리에 서 있다. came: 온 길 (side_pick.retrace)."""

    def __init__(self, why: str, came: tuple):
        super().__init__(why)
        self.came = came


def any_size(pcfg: dict) -> None:
    """컵과 병은 알아보기만 하면 된다. 깊이로 잰 크기로 거절하지 않고, 컵이 누웠는지도 가리지 않는다 (늘 세워 둔다).
    2026-12-29·12-30 사용자 결정: 투명한 병이 156mm로, 번들거리는 컵이 49mm로 재져 멀쩡한데 멈췄다. 높이는 자로 잰 값을 쓴다."""
    pcfg["sizes"]["cup"].pop("lying", None)
    for size in (pcfg["sizes"]["cup"], pcfg["sizes"]["bottle"]["standing"]):
        size.update({k: [0.0, math.inf] for k in ("length", "width", "height")})


class Station:
    """한 물건을 되풀이해 잡으며 녹화한다."""

    def __init__(self, arm, cam, eyes, cfg: dict, label: str, stream, root: Path, mode: str, policy=None, many: bool = False, back: bool = False):
        """many: 여러 물건을 놓고 하는 녹화 (--many). label: side.yaml·top.yaml things의 이름. policy: PolicyClient가 있으면 물건 가까이까지는 모델이 데려간다 (vla_side.py)."""
        self.back = back                                   # 일부러 벗어났다가 돌아와 잡는다 (stray.py). data/vla/<물건>_back에 따로
        self.policy, self.kind = policy, top_pick if top_pick.from_top(cfg["things"][label]) else side_pick
        self.arm, self.cam, self.eyes, self.cfg, self.key, self.thing, self.mode = arm, cam, eyes, cfg, label, cfg["things"][label], mode
        self.label = self.thing.get("label", label)        # 카메라가 부르는 이름. 누운 병(bottle_lying)도 bottle로 보인다
        self.links, self.c, self.root = cfg["limits"]["links"], cfg["record"], root / (label + ("_back" if back else "_many" * many))
        vis, pick = ROOT / "vision/config", settings()
        self.hand = np.load((vis.parent / load_config(vis / "config.yaml")["capture"]["hand_eye_file"]).resolve())
        self.tcp = load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"]
        self.names, self.keep = pick["names"], pick["eyes"]["keep_px"]
        self.pcfg = load_config(ROOT / "ros2_ws/src/bedside_perception/config/perception.yaml")["objects"]
        self.k = cam.depth()[1]
        self.all_things = {**load_config(config_path(ROOT, "side.yaml"))["things"], **load_config(config_path(ROOT, "top.yaml"))["things"]}
        self.fixed = plug.fixed(self.all_things["adapter"])        # 자리를 아는 것 (body.Post): 멀티탭과 어댑터. 찾은 것에서 빼고, 피해 갈 것에 넣는다
        self.rec = Recorder(self.root, cam.read, self.c["fps"], stream=stream, fk=lambda q: tcp_of(q, self.links), info={
            "camera_K": [[self.k[0], 0.0, self.k[2]], [0.0, self.k[1], self.k[3]], [0.0, 0.0, 1.0]], "depth_unit_mm": 1, "camera_clock": "capture"})
        if hasattr(arm, "g"):
            arm.g.on_width = lambda m: self.rec.width(m * 1000)
        self.watch, self.spots = rt.Watch(cam), self._old_spots()
        self.rest = []                                     # 옮겨 놓을 수 있는 다른 자리들 (--auto)
        self.go = False                                    # 묻지 않고 한 번만 (--go). 명령을 친 것이 확인이다
        self.came = None                                   # 멈췄을 때 온 길 (side_pick.retrace)
        self.avoid = side_pick.Avoid()                           # 전에 못 집었거나 부딪힌 관절 자세들. 다음에는 다른 자세로 간다
        self.table, self.views = [], []                          # 이번에 잰 테이블의 물건들 (objects.Found)과, 본 화면마다 (찾은 것들, 깊이, 카메라 자세)
        self.rough = []                                          # 알아봤지만 크기를 못 잰 옆 물건의 겉면들 (--many)
        self.lumps = []                                          # 무엇인지 모르지만 솟아 있어 피해 갈 것들 (--many)
        self.low = self.unseen = np.empty((0, 2))                              # 접시처럼 낮은 것이 덮은 책상 자리의 점들. 그 위에는 내려놓지 않는다 (go_around)
        self.sure = []                                           # 확실히 알아본 옆 물건들 (찾은 것, 그때의 깊이, 카메라 자세). _still
        self.remembers = self.goes = False                       # 이번 사진에서만 놓친 옆 물건을 기억으로 채운다 (_still) / 부딪히는 것 말고는 막지 않는다 (go_around)
        self.many, self.looks_again, self.wish = many, many, ""   # wish: 이번에 녹화하려는 배치 (MANY)
        if many:
            self.go_around()
        self.alone = mode != "fetch" and not many          # 녹화는 물건 하나만 두고 한다. 가져다줄 때는 다른 물건을 재서 피해 간다

    def go_around(self, desk=()) -> None:
        """녹화에서만: 모르는 것이나 크기를 못 잰 것이 옆에 있어도 막지 않고 피해 간다 (2026-12-30 사용자). 손도 막지 않는다.
        desk: 자리를 아는 붙박이 (integrated.table.desk). 옆 물건과의 틈은 가는 동안의 검사도 같은 값을 쓴다."""
        self.goes = self.remembers = True
        any_size(self.pcfg)
        self.cfg = {**self.cfg, "go_wait_s": self.c["auto"]["go_s"], "side": {**self.cfg["side"], "space": self.c["many"]["space"]}}
        self.fixed = [*self.fixed, *desk]

    def _old_spots(self) -> list:
        return [json.loads((d / "meta.json").read_text(encoding="utf-8"))["xy"] for d in usable(self.root)]

    def measure(self, first=lambda s: "", ok=None, spot=None) -> tuple:
        """홈에서 새 사진 몇 장으로 잰 (자리, 길). 출발하면 안 되면 NotYet이나 NoWay.
        first(자리): 길을 찾기 전에 볼 것, 안 되면 이유. ok(자리, 길): 집은 다음 할 일까지 되는지. 안 되면 다른 관절 자세를 찾는다. spot: 이미 잰 자리 (glance)."""
        s = spot or self.look()
        hint = "" if self.goes else sp.move_hint(s.x, s.y, self.cfg["side"]["area"])      # 녹화에서는 거리 표로 거절하지 않고 길을 찾아 본다 (2026-12-30 사용자)
        if hint:
            raise sp.NotYet(f"{josa(self.thing['name'], '을를')} {hint} 옮겨 주세요")
        why = first(s)
        if why:
            raise side_pick.NoUse(why)
        side, good = self.cfg["side"], ok and (lambda p: ok(s, p))
        try:                                                 # 홈에서 잰 자리는 몇 mm 틀린다. 넉넉한 길이 있으면 그 길로
            return s, self.kind.plan(s, self.thing, {**self.cfg, "side": {**side, "space": side["space"] + side["spare"]}}, ok=good, avoid=self.avoid)
        except side_pick.NoUse:
            raise
        except side_pick.NoWay:                              # 없으면 부딪히지 않는 틈(space)만 지켜도 간다 (2026-12-30 사용자). 가까이에서 다시 재어 막히면 돌아온다
            return s, self.kind.plan(s, self.thing, self.cfg, ok=good, avoid=self.avoid)

    def look(self, moves: bool = True) -> sp.Spot:
        """홈에서 새 사진 몇 장으로 잰 자리. 옆 물건(cfg["others"])과 저장할 테이블(scene)도 함께 정한다.
        moves: 이 자리로 팔이 갈 것인가. 자리를 저장만 할 때(False)는 옆에 손이나 모르는 것이 있어도 잰다 (2026-12-29 사용자)."""
        if not rt.at_home(self.arm, self.cfg):
            raise sp.NotYet("홈 자세가 아니에요")
        self.table, self.views = [], []
        return self._look(moves)

    def _look(self, moves: bool = True) -> sp.Spot:
        """지금 선 자세에서 잰 자리. 앞서 다른 자세로 본 옆 물건들(self.table)에 더한다."""
        pose, since, out, deep = sp.camera_pose(self.arm.joints(), self.links, self.hand, self.tcp), time.monotonic(), [], []
        s = None
        while s is None:
            img, mm, t = self.cam.read()
            if t > since:
                since, deep = t, [*deep[1 - self.c["depth_frames"]:], mm]
                if len(deep) < self.c["depth_frames"]:
                    continue
                every, d = self.eyes.find(img), mm * 0.001
                if self.remembers:
                    every = self._still(every, d, pose)
                found = [f for f in every if not sp.standing_at(f.mask, d, self.k, pose, self.fixed)]
                if self.goes:                                # 둘로 보이면 멈추지 않고 가장 확실한 것을 잡는다. 나머지는 모르는 물건으로 피해 간다
                    mine = sorted((f for f in found if f.label == self.label), key=lambda f: -f.conf)
                    found = [f for f in found if f.label != self.label or f is mine[0]]
                    every = [f for f in every if not any(f is x for x in mine[1:])]
                out.append(sp.look(found, sp.middle(deep) * 0.001, self.k, pose, self.label, self.thing, self.names, self.keep, self.pcfg, {**self.c, "loose": self.goes}, alone=self.alone))
                if len(out) < self.c["frames"]:
                    continue
                try:                                    # 한 장이 튀어도 이어서 잰다: 마지막 frames장이 서로 맞으면 된다
                    s = sp.steady(out[-self.c["frames"]:], self.c["same"], self.thing.get("fold", 2 if self.kind is top_pick else 4))
                except sp.NotYet:
                    if len(out) >= self.c["most_frames"]:
                        if not self.goes:
                            raise
                        s = sp.steady(sp.typical(out, len(out) // 3), math.inf, self.thing.get("fold", 2 if self.kind is top_pick else 4))      # 앞에 가서 다시 잰다
        if self.c["size_from_depth"] and self.kind is side_pick:       # 잰 높이로 길을 고른다
            self.thing = sp.sized(self.cfg["things"][self.key], s)
        before, now = self.views, (self._known(every, d, pose) if not self.alone else next(f.mask for f in found if f.label == self.label), d, pose)
        self.views = [*before, now]
        if moves and not self.goes and (self._crowded(s, [now]) or self._crowded(s, before, [side_pick.post_of(s, self.thing)])):       # 앞의 화면에서는 이 물건이 끝에 걸려 못 알아봤을 수 있다
            print(f"  원인: {self._cause(s, now, before)}", flush=True)
            raise sp.NotYet(f"{self.thing['name']} 바로 옆에 손이나 다른 물건이 있어요. 비켜 주세요")
        self._around([] if self.alone else found, d, pose)
        if self.goes:                                          # 막지 않고 피해 간다 (2026-12-30 사용자: 녹화할 때 사람 손이 올 일이 없다)
            self.low, self.unseen = sp.covered(img, now[0], self.k, pose, s.table, self.c)
            self.lumps = sp.lumps(now[0], d, self.k, pose, s, self.thing, self.c, self.cfg["others"])
            self.cfg["others"] = [*self.cfg["others"], *self.lumps]
            if self.lumps:
                print("  모르는 물건을 피해 갑니다: " + f"앞 {np.mean([o.x for o in self.lumps]) * 100:.0f} 왼쪽 {np.mean([o.y for o in self.lumps]) * 100:.0f}cm쯤, 높이 {max(o.top for o in self.lumps) * 100:.0f}cm까지", flush=True)
        return s

    def _around(self, found: list, d, pose) -> None:
        """찾은 것들을 재어 피해 갈 것(cfg["others"])과 저장할 테이블(scene)에 더한다. 앞서 잰 물건이 이 화면에서는 끝에 걸려 있으면 다시 재지 않는다."""
        seen = [f.label for f in self.table]
        if self.goes:
            found = self._sized(found, d, pose)
        now = sp.table_of([f for f in found if f.label not in seen or not (np.asarray(f.mask) & ~sp.inside(d.shape, self.keep, self.c["edge_px"])).any()],
                          d, self.k, pose, self.label, self.names, self.pcfg) if found else []
        self.table += [f for f in now if not any(o.label == f.label and np.hypot(o.x - f.x, o.y - f.y) < 0.05 for o in self.table)]
        self.scene, self.cfg["others"] = sp.scene_of(self.table, self.names), [*sp.around(self.table, self.label, self.names, self.all_things), *self.fixed, *self.rough]

    def _sized(self, found: list, d, pose) -> list:
        """크기를 잴 수 있는 것만 남긴다. 알아봤지만 크기가 이상하거나 화면 끝에 걸린 것은 보이는 겉면 그대로를 피해 간다 (self.rough).
        2026-12-30 사용자: 갑이 65mm로 재졌다며 멈췄다. 알아보기만 하면 된다. 잘못 잰 작은 크기로 피하면 부딪히므로 그 크기는 쓰지 않는다."""
        self.rough, good = [], []
        for f in found:
            try:
                sp.table_of([f], d, self.k, pose, self.label, self.names, self.pcfg)
                good.append(f)
            except sp.NotYet:
                if f.label == self.label:
                    continue                                 # 잡을 물건은 look()이 따로 쟀다
                some = sp.surface(f, d, self.k, pose, TABLE_Z, self.c["lumps"]["block"], self.names.get(f.label, f.label))
                if not some:
                    raise
                self.rough += some
        return good

    def beside(self, at) -> bool:
        """그 자리(Spot) 옆에 손이나 모르는 물건이 있는지. 본 화면 가운데 하나라도 그러면. --many는 모르는 것도 cfg["others"]에 있어 길 검사가 본다."""
        if self.goes:
            return False
        return self._crowded(at, self.views)

    def _still(self, every: list, d, pose) -> list:
        """찾은 것들에, 조금 전 알아본 옆 물건이 그 자리에 그대로 있는데 이번 사진에서만 놓친 것을 더한 것. 잡을 물건은 더하지 않는다.
        뚜껑 연 병을 30장 가운데 9장에서만 알아봐, 놓치면 손으로 보고 출발하지 않았다 (실물 2026-12-30). 손을 가리는 기준은 그대로다:
        깊이가 그때와 다른 픽셀은 빼므로, 물건을 가린 손은 여전히 모르는 것으로 센다."""
        c, kept = self.c["still"], []
        now = [f for f in every if f.label != self.label]
        for f, d0, pose0 in self.sure:
            m = np.asarray(f.mask).astype(bool)
            if np.abs(pose0 - pose).max() > c["pose"] or any((m & np.asarray(g.mask).astype(bool)).sum() > 0.3 * m.sum() for g in every):
                continue                                         # 카메라가 다른 데 있거나, 이번에도 무엇인지 알아봤다
            same = m & (d0 > 0) & (d > 0) & (np.abs(d - d0) < c["depth"])
            if same.sum() >= c["share"] * (m & (d0 > 0)).sum() > 0:
                kept.append((replace(f, mask=same | m & (d <= 0)), f, d0, pose0))
        self.sure = [*((f, d, pose) for f in now), *((f, d0, pose0) for _, f, d0, pose0 in kept)]
        return [*every, *(g for g, *_ in kept)]

    def _known(self, every: list, d, pose) -> np.ndarray:
        """무엇인지 아는 픽셀: 찾은 물건들과, 티슈 갑 위로 나온 휴지."""
        return np.any([sp.paper(every, d, self.k, pose, self.names, self.pcfg, self.c), *[np.asarray(f.mask).astype(bool) for f in every]], axis=0)

    def _cause(self, at, now, before, also=()) -> str:
        """옆에 무엇이 있다고 본 까닭을 숫자로. 판정은 _crowded가 하고 여기서는 알리기만 한다. also: 판정할 때 뺀 것 (body.Post)."""
        post, got = side_pick.post_of(at, self.thing), []
        for name, views, known in (("지금 화면", [now], also), ("앞서 본 화면", before, [post, *also])):
            for m, d, pose in views:
                p = sp.beside_points(m, d, self.k, pose, at, self.thing, self.c, [*self.fixed, *known])
                if len(p) > self.c["around_points"]:
                    x, y, z = np.median(p, 0) * 100
                    off = np.median(side_pick.body.distance(p, post)) * 100
                    got.append(f"{name}에 솟은 점 {len(p)}개 (기준 {self.c['around_points']}개), 앞 {x:.0f} 왼쪽 {y:.0f}cm, 탁자 위 {z - at.table * 100:.0f}cm, "
                               f"{self.thing['name']} 겉면에서 {off:.1f}cm")
        return " / ".join(got)

    def _crowded(self, at, views: list, known=()) -> bool:
        return any(sp.beside(m, d, self.k, pose, at, self.thing, self.c, [*self.fixed, *known]) > self.c["around_points"] for m, d, pose in views)

    def sees(self, at) -> bool:
        """그 자리(Spot)에 이 물건이 있다면 통째로 보였을 화면을 이미 봤는지."""
        pts = side_pick.body.shell(side_pick.post_of(at, self.thing), at.table)
        for _, d, pose in self.views:
            u = np.round(sp.pixels(pts, self.k, pose)).astype(int)
            on = ((u >= 0) & (u < d.shape[::-1])).all(1)
            if on.all() and sp.inside(d.shape, self.keep, self.c["edge_px"])[u[:, 1], u[:, 0]].all():
                return True
        return False

    def glance(self, watch, at=None):
        """홈에서 안 보이는 물건을, 홈 자세에서 1번 관절만 돌려(side.glance) 찾아 잰 자리. 볼 때마다 홈으로 돌아온다. 손은 탁자에서 49cm 위라 물건에 닿지 않는다.
        at(Spot)이 있으면 물건 대신 그 자리 둘레를 본다. 못 찾으면 NotYet, 도는 중에 멈췄으면 Stuck."""
        def other():
            img, d, _ = self._new(time.monotonic() + self.cfg["loop"]["settle_s"])
            pose, every = sp.camera_pose(self.arm.joints(), self.links, self.hand, self.tcp), self.eyes.find(img)
            self.views.append((self._known(every, d, pose), d, pose))
            self._around([f for f in every if f.label != self.label and not sp.standing_at(f.mask, d, self.k, pose, self.fixed)], d, pose)
        sides, why = self.cfg["side"]["glance"], None
        if at is None:
            self.table, self.views = [], []
            other()                                      # 돌기 전에, 홈에서 보이는 옆 물건부터 잰다
        else:
            sides = [g for g in sides if (g > 0) == (at.y > 0)]
        for by in sides:
            cfg, home = side_pick.turned(self.cfg), np.asarray(self.cfg["start_joints"], float)
            way = joint_path.split(home, [home + [by, 0, 0, 0, 0, 0]], 0.05)
            bad = joint_path.check(way[0], way[1:], cfg["limits"]) or side_pick.guard(way[0], way[1:], cfg)
            if bad:
                why = why or sp.NotYet(f"옆을 돌아볼 수 없어요: {bad}")
                continue
            self._turn(cfg, way, way[1:], watch)
            got = None
            try:
                got = other() if at is not None else self._look()
            except sp.Turned as e:                       # 찾았다. 홈으로 돌아가서 그 자세에 맞는 방법으로 바꾼다
                self._turn(cfg, way, way[:-1][::-1], watch)
                raise e
            except sp.NotYet as e:
                why = e if why is None or not isinstance(e, sp.Unseen) or "안 보여요" in str(why) else why
            except RuntimeError as e:                    # 카메라가 끊겼다. 더 움직이지 않는다
                self.arm.stop()
                raise Stuck(str(e), (way, np.asarray(self.arm.force(), float), False)) from e
            self._turn(cfg, way, way[:-1][::-1], watch)
            if got or at is not None and self.sees(at):
                return got
        raise why or sp.NotYet("원래 자리가 카메라에 안 보여요")

    def _turn(self, cfg: dict, way, points, watch) -> None:
        run = rt.ActRun(cfg, self.arm, None, None, watch)
        run.end, run.force0 = time.monotonic() + cfg["loop"]["max_s"], np.asarray(self.arm.force(), float)
        try:
            run._move(self.arm.joints(), list(points))
        except Exception as e:                           # 무엇이 잘못되든 그 자리에 세운다
            self.arm.stop()
            raise Stuck(str(e), (way, run.force0, isinstance(e, Touch))) from e

    def tall(self, x: float, y: float, r: float = 0.015):
        """홈에서 본 그 자리의 높이 (m). 거기가 안 보이면 None."""
        _, d, _ = self._new(time.monotonic())
        return sp.tall(d, self.k, sp.camera_pose(self.arm.joints(), self.links, self.hand, self.tcp), x, y, r)

    def _new(self, since: float) -> tuple:
        """since 뒤에 찍힌 (사진, 깊이 m, 찍힌 시각). 녹화가 쓰는 read()의 차례는 건드리지 않는다."""
        end = time.monotonic() + 2.0
        while time.monotonic() < end:
            img, mm, t = self.cam.peek()
            if t > since:
                return img, mm * 0.001, t
            time.sleep(0.005)
        raise RuntimeError("카메라 사진이 오지 않아요")

    def again(self, q) -> sp.Spot:
        """가까이 와서 멈춰 선 자리에서 새 사진 몇 장으로 다시 잰 자리. 한두 장에서 놓치거나 튀어도 most_frames장까지 이어서 본다."""
        pose, since, out, there = sp.camera_pose(q, self.links, self.hand, self.tcp), time.monotonic() + self.cfg["loop"]["settle_s"], [], 0
        deep: list = []
        self.shaped = False
        if "shape" in self.thing:
            got = self._by_shape(pose, since)
            if got:
                self.spot, self.shaped = got, True
                return got
            since = time.monotonic()
        for left in reversed(range(self.c["most_frames"])):
            img, d, since = self._new(since)
            try:
                near = self.thing.get("near_r")          # 인식기가 가까이에서 못 알아보는 물건은 깊이로만 찾는다
                if near:                                                         # 투명한 입구는 한 장마다 깊이가 비거나 튄다. 홈에서처럼 여러 장의 가운데 값으로
                    deep = [*deep[1 - self.c["depth_frames"]:], d]
                    d = sp.middle(deep)
                found = sp.upright(d, self.k, pose, self.spot, near, self.label) if near else self.eyes.find(img, whole=True)
                if near:
                    self.near_shot = img, d                                     # 못 쟀을 때 볼 사진 (pour_trial.py가 남긴다)
                    there += sp.still_there(d, self.k, pose, self.spot)
                out.append(sp.again(found, d, self.k, pose, self.label, self.thing, self.pcfg, self.c, self.spot))
                if len(out) >= self.c["frames"]:
                    self.spot = sp.steady(out[-self.c["frames"]:], self.c["same"], self.thing.get("fold", 2 if self.kind is top_pick else 4))
                    return self.spot
            except sp.NotYet:
                # 입구가 투명해 테두리를 못 재는 병은, 그 자리에 그대로 서 있으면 홈에서 잰 자리로 잡는다. 저장 사진 46장에서 집은 자리와 중앙값 3.7mm, 최대 9.2mm.
                # 손가락과 병 사이는 한쪽 19mm쯤이고, 병이 손가락 사이로 들어오는지는 다가가기 직전에 ahead()가 따로 본다
                if self.c["most_frames"] - left >= 10 and there >= self.c["frames"]:
                    print("  가까이에서 테두리를 못 재어, 홈에서 잰 자리로 잡습니다", flush=True)
                    return self.spot
                if not left:
                    raise
        raise sp.NotYet(f"{josa(self.thing['name'], '이가')} 잘 안 보여요")

    def _by_shape(self, pose, since: float):
        """색 사진의 윤곽으로 다시 잰 자리 (투명한 병). 못 재면 None이고, 그러면 깊이로 잰다."""
        import shape
        out, s, th = [], self.spot, self.thing
        for _ in range(self.c["frames"]):
            img, d, since = self._new(since)
            self.near_shot = img, d
            if not out:                                  # 방향부터: 홈에서 깊이로 잰 것은 투명한 병에서 자주 틀린다
                yaw = shape.turned(img, self.k, pose, s.x, s.y, s.table, s.top, th["half"], th["shape"])
                if yaw is None:
                    return None
                s = replace(s, yaw=yaw)
            got = shape.find(img, self.k, pose, s.x, s.y, s.yaw, s.table, s.top, th["half"], th["shape"])
            if got is None or got[2] < th["shape"]["overlap"] or np.hypot(got[0] - s.x, got[1] - s.y) > th["shape"]["far"]:
                return None
            out.append(side_pick.Spot(got[0], got[1], s.z, s.yaw, s.top, s.table))
            since = time.monotonic()
        try:
            return sp.steady(out, self.c["same"])
        except sp.NotYet:
            return None

    def ahead(self, q) -> str:
        """앞에 선 자리에서, 물건이 벌린 손가락 사이로 들어올 자리에 있는지 깊이로 본다. 아니면 그 이유."""
        img, d, _ = self._new(time.monotonic() + self.cfg["loop"]["settle_s"])
        p, r = joint_path.frame(q, self.links)
        n, a, b = sp.ahead(d, self.k, sp.camera_pose(q, self.links, self.hand, self.tcp), p, r, self.spot.table, self.thing, self.cfg.get("others", ()), self.cfg["side"].get("known", self.cfg["side"]["space"]),
                           max(map(abs, self.c["between"])) + 0.005 if self.goes else 0.0)
        lo, hi = self.c["between"]
        whole = n >= self.c["ahead_points"] and b - a > 1.5 * self.thing.get("half", 0.0)        # 깊이로 병 폭이 거의 다 보이면 깊이를 믿는다
        shaped, wide = getattr(self, "shaped", False), 0.0
        if shaped:                                       # 이 방향에서 보여야 할 폭 (모서리가 8mm 둥근 네모). 비뚤게 다가가면 앞 모서리가 뒤 모서리를 가려, 26mm 벗어난 병이 통과했다 (가짜 팔 2026-12-28)
            a0 = self.spot.yaw - math.atan2(r[1, 0], r[0, 0])
            wide = 2 * ((self.thing["half"] - 0.008) * (abs(math.cos(a0)) + abs(math.sin(a0))) + 0.008)
            whole = whole and b - a > wide - 0.008
        if shaped and not whole:
            # 투명한 병은 깊이가 한쪽만 보여 가운데를 틀리게 본다 (실물 2026-12-27 17:48, 17mm). 벗어난 병을 가운데라고 볼 수도 있다. 방금 색으로 자리를 잰 병만, 여기서도 색으로 다시 본다. 기준(between)은 같다
            import shape
            self.front_shot, s, th = (img, d), self.spot, self.thing
            pose, seen = sp.camera_pose(q, self.links, self.hand, self.tcp), []
            for side in (0.0, 0.02, -0.02):              # 한 곳에서만 출발하면 벗어난 만큼을 다 못 따라갈 때가 있다
                seen.append(shape.find(img, self.k, pose, s.x + side * r[0, 0], s.y + side * r[1, 0], s.yaw, s.table, s.top, th["half"], {**th["shape"], "away": 0.0}))
            got = max((g for g in seen if g), key=lambda g: g[2], default=None)
            if got is None or got[2] < th["shape"]["overlap"]:
                return f"손 앞에 {josa(th['name'], '이가')} 잘 안 보여요"
            off = float((np.array([got[0], got[1], p[2]]) - p) @ r[:, 0])
            a, b, n = off - wide / 2, off + wide / 2, self.c["ahead_points"]
        if n < self.c["ahead_points"]:
            return f"손 앞에 {josa(self.thing['name'], '이가')} 안 보여요"
        return "" if lo <= a and b <= hi else f"{josa(self.thing['name'], '이가')} 손 가운데에서 {abs(a + b) / 2 * 1000:.0f}mm 벗어나 있어요"

    def show(self) -> None:
        """기다리는 동안의 화면: 놓아도 되는 곳(초록 선)과 이미 녹화한 자리(노란 점)."""
        import cv2
        img = self.cam()[0].copy()
        if rt.at_home(self.arm, self.cfg):
            t = sp.camera_pose(np.array(self.cfg["start_joints"]), self.links, self.hand, self.tcp)
            cv2.polylines(img, [np.int32(sp.pixels(sp.outline(self.cfg["side"]["area"], -0.005), self.k, t))], True, (0, 220, 0), 2)
            for x, y in self.spots:
                cv2.circle(img, np.int32(sp.pixels([x / 1000, y / 1000, -0.005], self.k, t)[0]).tolist(), 5, (0, 255, 255), -1)
        cv2.putText(img, f"{self.label} {len(self.spots)}/{self.c['target']}   place inside the green line, then Enter in the terminal", (12, 28), 0, 0.55, (0, 0, 0), 4)
        cv2.putText(img, f"{self.label} {len(self.spots)}/{self.c['target']}   place inside the green line, then Enter in the terminal", (12, 28), 0, 0.55, (255, 255, 255), 1)
        cv2.imshow("ACT trial", img)
        cv2.waitKey(1)

    def home(self) -> str:
        """홈이 아니면 홈으로. 문제면 이유."""
        if rt.at_home(self.arm, self.cfg):
            return ""
        cfg = side_pick.widen(self.cfg, self.arm.joints())
        legs = side_pick.way_home(self.arm.joints(), cfg)
        if isinstance(legs, str):
            return legs
        for leg in legs:
            why = rt.go(self.arm, cfg, leg, self.watch)
            if why:
                return why
        return ""

    looks_again = False                                    # True면 가는 길에 멈출 때마다 잡을 물건과 옆 물건을 다시 잰다 (again.py)
    moved = staticmethod(lambda label, old, new: None)     # 그때 옮겨진 것마다 부른다 (again.Again)

    def equip(self, run):
        """run에 이 Station의 설정을 붙인다."""
        run.rescue = getattr(self, "rescue", False)                    # tools/integrated만 켠다
        if self.looks_again and self.mode != "mock":
            from again import Again
            run.anew, run.hops = Again(self, self.moved), self.cfg["side"]["hops"]
            if self.many:                                              # 시범은 전처럼 쉬지 않고 간다. 물건을 옮길 때만 멈춘다
                run.hops, run.pause = (self.c["many"]["hops"], self._let_move) if self.wish == "moved" else (1, None)
        return run

    def looks(self) -> dict:
        """가까이에서 다시 보는 방법들 (SideRun의 aim, ahead)."""
        eyes = self.mode != "mock"                                     # 가짜 팔은 카메라를 옮기지 않아 가까이에서 다시 볼 수 없다
        return dict(aim=self.again if eyes else None, ahead=self.ahead if eyes and self.kind is side_pick and not self.cfg["side"].get("above") else None)      # 위에서 내려가는 것은 다시 잰 자리로 충분하다

    def runner(self, spot, plan, **kw):
        """이 물건을 이 길로 잡을 SideRun(옆) 또는 TopRun(위). policy가 있으면 가까이까지는 모델이 간다."""
        self.spot = spot
        kw.update(self.looks())
        kinds = (top_pick.TopRun, top_pick.VlaTopRun) if self.kind is top_pick else (side_pick.SideRun, VlaSideRun)
        if self.policy:
            return self.equip(kinds[1](self.cfg, self.arm, self.cam, self.policy, plan, spot, self.thing, **kw))
        if self.back:
            from stray import BackRun
            run = BackRun(self.cfg, self.arm, plan, spot, self.thing, **kw)
            run.turn = len(self.spots)
            return self.equip(run)
        return self.equip(kinds[0](self.cfg, self.arm, plan, spot, self.thing, **kw))

    def said_as(self) -> str:
        """녹화에 적을 할 일 글."""
        return self.c["many"]["task"].get(self.label, self.thing["task"]) if self.many else self.thing["task"]

    def once(self, spot, plan, goal=None) -> str:
        """한 번 잡아 올리고 제자리(goal이 있으면 그 자리)에 내려놓고 홈으로. 로봇이 멈춰 선 채로 끝났으면 이유."""
        test, name = self.mode in ("test", "vla"), self.thing["name"]
        before = (lambda text: "" if wait(f"  다음: {text} (Enter = 예, q = 그만)") == "" else "사람이 그만둠") if test and not self.go else (lambda text: "")
        say = (lambda s: None) if self.go else (lambda s: print("  " + s, flush=True))
        self.watch.why = ""
        self.rec.begin(task=self.said_as(), said="", object=self.label, xy=[round(spot.x * 1000, 1), round(spot.y * 1000, 1)], top_z=round(spot.top * 1000, 1),
                       angle=round(math.degrees(spot.yaw), 1), turn=round(math.degrees(plan.turn), 1), speed_tip=self.cfg["speed"]["tip"])
        if self.many:
            self.rec.meta.update(object=self.root.name, thing=self.label, arranged=self.wish, others=[[o.name, round(o.x * 1000), round(o.y * 1000)] for o in self.cfg["others"]])
        self.rec.event("open_done", width=round(self.arm.width() * 1000, 1))
        run = self.runner(spot, plan, watch=self.watch, say=say, before=before, rec=self.rec)
        t0, why = time.monotonic(), run.pick()
        ok, home_xy, spot, plan = not why, self.rec.meta["xy"], run.spot, run.p
        self.rec.meta.update(width_mm=round(run.r.widths[-1] * 1000, 1) if run.r.widths else None, why=why, home_xy=home_xy, xy=[round(spot.x * 1000, 1), round(spot.y * 1000, 1)],
                             top_z=round(spot.top * 1000, 1), angle=round(math.degrees(spot.yaw), 1), turn=round(math.degrees(plan.turn), 1), tilt=round(math.degrees(plan.tilt), 1))
        if self.wish == "moved" and not run.shifted:
            self.rec.meta["arranged"] = self.arranged_as          # 옮기지 않고 Enter를 눌렀다
        self.rec.end("test" if test and ok else "success" if ok else "fail")
        bad = check_episode(self.rec.last)
        took = time.monotonic() - t0
        legs = [*["far"] * (len(run.r.trace) - 3), *side_pick.LEGS[1:]] if ok and (self.policy or len(run.r.trace) > 4) else side_pick.LEGS      # 높은 곳을 따로 갔거나 모델은 여러 번 나눠 간다
        force = ", ".join(f"{TEXT[n]} {s['push']:.0f}/{s['limit'][0]:.0f}N" for n, s in zip(legs, run.r.trace))
        if self.go:
            print(f"{josa(name, '을를')} 잡아 올렸습니다. 제자리에 놓습니다" if ok else "멈춤: " + why, flush=True)
        else:
            print(f"  {'잡아 올림' if ok else '멈춤: ' + why} ({took:.0f}초, 사진 {len(self.rec.frames)}장{', 저장 문제: ' + ', '.join(bad) if bad else ''})\n  힘(최대/한계): {force or '없음'}", flush=True)
        self._log(run, spot, plan, ok, why, bad)
        self.last = (ok and not bad, why, isinstance(run.why, side_pick.Miss))
        if ok and not test and not bad:
            self.spots.append(self.rec.meta["xy"])
        if why and not isinstance(run.why, side_pick.Miss) and isinstance(run.why, Touch):
            self.avoid.bump(run.gone(), self.arm.joints(), self.cfg)              # 다음 번에는 부딪힌 자리를 덜 지나는 길로 간다
        if why and not isinstance(run.why, side_pick.Miss) and (self.go or wait("  로봇이 서 있습니다. 온 길로 돌아 홈에 갈까요? (Enter = 예, q = 그대로 둠)") != ""):      # --go도 멈춘 뒤 스스로 움직이지 않는다
            return why
        if why:                                          # 잘 집었으면 지우지 않는다. 그 끝에 누른 정지를 놓치지 않게
            self.watch.why = ""
        back = (self._elsewhere(run, goal) if ok and goal else "") or run.leave()
        self._note("돌아오기", back)
        if back and run.lost:
            if self.go or wait(f"  {josa(name, '을를')} 떨어뜨렸어요. 치우고 물러난 뒤 Enter (홈으로 갑니다, q = 그대로 둠)") != "":
                return back
            back = self.home()
            if not back:
                self.arm.open_gripper()
        return back

    def _let_move(self, run) -> None:
        """팔이 멈춘 동안 사람이 잡을 물건을 옮긴다. 녹화는 쉬고, 손을 뺀 것을 카메라로 확인한 뒤에만 이어 간다."""
        run.pause, t0 = None, time.monotonic()                   # 한 번만
        a, b = (round(v * 100) for v in self.c["many"]["push"])
        self.rec.pause()
        text = f"  ⚠ 팔이 멈췄습니다. {josa(self.thing['name'], '을를')} {a}~{b}cm 옮기고, 손과 몸을 팔에서 뺀 뒤 Enter (q = 그만)"
        while True:
            if wait(text) != "":
                raise side_pick.Miss("사람이 그만둠")
            why = run.watch()
            if why:
                raise Halt(why)
            if not run.anew.hand(self.arm.joints(), run.spot, run.c.get("others", ())):
                break
            text = f"  {self.thing['name']} 옆에 손이나 모르는 물건이 보입니다. 치우고 Enter (q = 그만)"
        self.rec.resume()
        run.end += time.monotonic() - t0

    def _elsewhere(self, run, goal) -> str:
        """든 채로 goal로 옮기고, 거기서 내려놓도록 run을 바꾼다. 길이 없으면 그대로 둔다(제자리에 놓는다). 옮기다 멈췄으면 이유."""
        now, slow = self.arm.joints(), slow_cfg(self.cfg)
        # 가까이에서 다시 재면 잡는 방향이 바뀌어, 출발 전에 된다던 자리에 안 닿을 수 있다. 그러면 다른 자리를 찾는다 (실물 병 2026-12-27: 7번 이어서 제자리에 놓음)
        end, path, bad = time.monotonic() + self.c["auto"]["seek_s"], None, []
        again = self._placed_again(slow)
        # 높이는 집은 높이를 쓴다. 홈에서 잰 높이는 4~8mm 낮아서, 그대로 내려놓다가 병으로 책상을 눌러 로봇이 충돌로 멈췄다 (실물 2026-12-27 15:55, 7060)
        up = {k: getattr(run.spot, k) + self.c["auto"]["drop"] for k in ("z", "top", "table")}
        for g in (replace(o, **up) for o in (goal, *self.rest)):
            if any(math.hypot(g.x - b.x, g.y - b.y) < 0.03 for b in bad) or (bad and self.beside(g)):
                continue
            if bad and time.monotonic() < end and not again(g):
                bad.append(g)
                continue
            try:
                path, plan = put_back.plan(now, run.p.tilt, g, self.thing, slow, run.load)
                goal = g
                break
            except side_pick.NoWay as e:
                bad.append(g)
                why = str(e)
            if time.monotonic() > end:
                break
        if path is None:
            print(f"  옮길 길이 없어 제자리에 놓습니다 ({len(bad)}곳): {why}", flush=True)
            self._note("옮기기", why)
            return ""
        if bad:
            print(f"  그 자리에는 안 닿아 ({goal.x * 100:.0f}, {goal.y * 100:.0f})cm로 옮깁니다", flush=True)

        def carry() -> None:
            run.force0 = np.asarray(self.arm.force(), float)
            run._go(path, "다음 자리로 옮기기")
        keep, run.c = run.c, slow
        why = run.then(carry)
        run.c = keep
        if not why:
            run.p, run.spot, run.post = plan, goal, side_pick.post_of(goal, self.thing)
        return why

    def goals(self, spot, rng) -> list:
        """물건을 옮겨 놓을 빈 자리들. 이미 녹화한 자리와 지금 자리에서 먼 것부터."""
        a, area = self.c["auto"], self.cfg["side"]["area"]
        been = np.array([*[[x / 1000, y / 1000] for x, y in self.spots], [spot.x, spot.y]])
        some = [xy for xy in rng.uniform([a["x"][0], a["y"][0]], [a["x"][1], a["y"][1]], (a["pick"], 2)) if not sp.move_hint(*xy, area)]
        some.sort(key=lambda xy: -np.linalg.norm(been - xy, axis=1).min())
        out = [replace(spot, x=float(x), y=float(y), yaw=0.0 if self.thing.get("round") else spot.yaw) for x, y in some]
        out = [g for g in out if self.sees(g) and not self._on(g, self.low) and not put_back.blocked(g, self.thing, self.cfg)]
        return sorted(out, key=lambda g: self._on(g, self.unseen))      # 바닥이 다 보인 자리부터. 물건에 가린 데는 접시가 있어도 모른다

    def _on(self, at, low) -> bool:
        """그 자리에 놓으면 그 점들에 걸치는지. low: 접시처럼 낮은 것이 덮은 자리. 접시 위에 놓은 컵이 넘어졌다 (실물 2026-12-30)."""
        r = self.thing.get("widest", self.thing["half"]) * (1.0 if self.thing.get("round") else math.sqrt(2)) + self.c["bare"]["room"]
        return bool(len(low)) and float(np.hypot(low[:, 0] - at.x, low[:, 1] - at.y).min()) < r

    def _apart(self, goals) -> list:
        """먼 것부터인 자리들에서 서로 auto.apart보다 떨어진 것 auto.tries곳. 그냥 앞에서부터 고르면 한 구석에 몰려,
        거기가 막히면 빈 곳이 많아도 갈 데가 없다고 했다 (실물 2026-12-30 11:42, 멀티탭 옆)."""
        a, out = self.c["auto"], []
        for g in goals:
            if len(out) < a["tries"] and all(math.hypot(g.x - o.x, g.y - o.y) >= a["apart"] for o in out) and not self.beside(g):
                out.append(g)
        return out

    def _placed_again(self, slow: dict):
        """goal에 놓은 물건을 다음에 홈에서 다시 집으러 갈 길이 있는지 보는 함수. 같은 자리는 한 번만 센다. 이미 그 물건을 재어 둔 옆 물건들로 본다."""
        side, known = slow["side"], {}
        cfg = {**slow, "side": {**side, "space": side["space"] + side["spare"] + self.c["auto"]["room"], "shortest": False}}      # 있는지만 본다

        def there(goal) -> bool:
            at = goal.x, goal.y
            if at not in known:
                try:
                    known[at] = bool(self.kind.plan(goal, self.thing, cfg))
                except side_pick.NoWay:
                    known[at] = False
            return known[at]
        return there

    def _next(self, rng, spot=None) -> tuple:
        """(지금 자리, 집는 길, 내려놓을 자리). 못 정하면 NotYet이나 NoWay. spot: 이미 잰 자리."""
        spot, slow, why = spot or self.look(), slow_cfg(self.cfg), None
        at, first = self.measure(spot=spot)                  # 집으러 갈 길부터 없으면 옮길 자리마다 다시 찾지 않고 바로 알린다
        load = side_pick.held_by(first, at, self.thing, self.links)
        self.rest = self.goals(spot, rng)
        some = self._apart(self.rest)
        # 내려놓은 뒤 다시 집을 수 있어야 한다: 집을 때는 space에 spare를 더해 본다. 15mm만 보고 병 옆에 놓았다가 20mm가 안 돼 스스로 막혔다 (실물 2026-12-30 11:58)
        there = self._placed_again(slow)                       # 다시 집기 넉넉한 자리부터. 그런 데가 없으면 나머지도 써 본다
        order = lambda: itertools.chain((g for g in some if there(g)), (g for g in some if not there(g)))  # noqa: E731
        for goal in order():                                   # 가장 좋은 길로 집어 옮길 수 있는 자리부터. 자리마다 집는 길을 다시 찾으면 30초쯤 걸렸다
            try:
                put_back.plan(first.legs["up"][-1], first.tilt, goal, self.thing, slow, load)
                return at, first, goal
            except side_pick.NoWay as e:
                why = e
        for goal in order():
            def ready(at, plan) -> str:
                try:
                    put_back.plan(plan.legs["up"][-1], plan.tilt, goal, self.thing, slow, side_pick.held_by(plan, at, self.thing, self.links))
                except side_pick.NoWay as e:
                    return str(e)
                return ""
            try:
                return (*self.measure(ok=ready, spot=spot), goal)
            except side_pick.NoWay as e:
                why = e
        raise sp.NotYet(f"{self.thing['name']}을 옮겨 놓을 자리를 못 찾았어요 ({len(some)}곳을 봄. 마지막: {why})" if why else "옮겨 놓을 빈 자리가 없어요")

    def _pause(self, rest=None) -> str:
        """다음 출발 전에 쉰다. 그사이 그만두라고 했으면 이유."""
        end = time.monotonic() + (self.c["auto"]["wait_s"] if rest is None else rest)      # 돌아오는 끝에 누른 것도 남아 있게 why를 지우지 않는다
        while time.monotonic() < end:
            why = self.watch()
            if why:
                return why
            time.sleep(0.02)
        return ""

    def auto(self, total: int, rng=None) -> int:
        """녹화가 모두 total회가 될 때까지 스스로 자리를 바꿔 가며 되풀이한다. 멈췄거나 이어서 못 집으면 끝낸다.
        --many에서는 출발할 수 없으면 될 때까지 다시 본다 (2026-12-30 사용자: 그사이 물건을 바꾼다). 사람이 만지던 중이므로, 풀리면 알리고 몇 초 뒤 한 번 더 보고 간다."""
        a, name, rng = self.c["auto"], self.thing["name"], rng or np.random.default_rng()
        blind = missed = 0
        rest, last = None, ""
        if self.arm.width() < self.cfg["gripper"]["open_min"]:
            print("그리퍼가 닫혀 있어 시작하지 않습니다")
            return 1
        while len(self.spots) < total:
            why, rest = self._pause(rest), None
            if why:
                print(f"그만둡니다: {why}")
                break
            try:
                spot, plan, goal = self._next(rng)
                if self.many:                            # 다른 물건은 사람이 놓은 그대로다. 실제 배치대로 적는다
                    self.wish = self.arranged_as = self.arranged_now(spot) or "free"      # 다른 물건이 없어도 간다 (2026-12-30 사용자). 놓인 물건은 meta others에 남는다
            except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
                blind += 1
                again = self.many and isinstance(e, (sp.NotYet, side_pick.NoWay))      # 카메라가 끊긴 것 같은 고장은 되풀이하지 않는다
                print(f"  출발하지 않음 ({blind}{'번째, 될 때까지 다시 봅니다' if again else '/%d' % a['looks']}): {e}", flush=True)
                if str(e) != last:
                    self._note("출발", str(e))
                last = str(e)
                if blind >= a["looks"] and not again:
                    return 1
                continue
            why = self.watch()                           # 재고 길을 찾는 몇 초 동안 누른 것
            if why:
                print(f"그만둡니다: {why}")
                break
            if blind and self.many:
                blind, rest = 0, self.cfg["go_wait_s"]
                print(f"⚠ 이제 갈 수 있습니다. {rest:g}초 뒤 한 번 더 보고 출발합니다. 책상에서 손을 빼 주세요", flush=True)
                continue
            blind, last = 0, ""
            print(f"[{len(self.spots) + 1}/{total}] {name} ({spot.x * 100:.0f}, {spot.y * 100:.0f})cm → 다음 자리 ({goal.x * 100:.0f}, {goal.y * 100:.0f})cm", flush=True)
            why = self.once(spot, plan, goal)
            if why:
                print(f"로봇이 서 있습니다: {why}. 더 움직이지 말고 알려 주세요")
                return 1
            good, reason, miss = self.last
            missed = 0 if good else missed + 1
            if reason and not miss or missed >= a["misses"] and not self.goes:      # 녹화에서는 못 집어도 이어 간다 (2026-12-30 사용자)
                print(f"멈춥니다: {reason or '저장에 문제가 있어요'}. 원인을 보고 다시 시작하세요")
                return 1
        print(f"학습에 쓸 수 있는 녹화 {len(self._old_spots())}회 ({self.root})" + (": " + ", ".join(f"{MANY[k][0]} {n}" for k, n in self.counts().items()) if self.many else ""))
        return 0

    def _note(self, step: str, why: str) -> None:
        """집기 말고 다른 데서 멈춘 이유. 화면에만 나와서 나중에 알 수 없었다 (2026-12-26 14:36 돌아오다 섬, 14:45 출발하지 않음)."""
        if self.mode != "mock":
            LOG.parent.mkdir(exist_ok=True)
            with LOG.with_name("pick_after.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "thing": self.key, "step": step, "ok": not why, "reason": why}, ensure_ascii=False) + "\n")

    def _log(self, run, spot, plan, ok: bool, why: str, bad: list) -> None:
        if self.mode == "mock":
            return
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "thing": self.key, "mode": self.mode, "ok": ok, "reason": why, "episode": str(self.rec.last), "bad": bad,
                                "spot": [round(float(v), 4) for v in (spot.x, spot.y, spot.z, spot.yaw, spot.top)], "home_xy": self.rec.meta["home_xy"], "turn": round(plan.turn, 4), "tilt": round(plan.tilt, 4), "tip": self.cfg["speed"]["tip"],
                                "peak_n": run.r.peak_n, "widths": run.r.widths, "trace": run.r.trace}, ensure_ascii=False) + "\n")

    def arranged_now(self, spot) -> str:
        """지금 배치가 어떤 것인지: 다른 물건이 없으면 "", 다른 물건 때문에 곧장 가는 길이 막히면 "blocked", 아니면 "free"."""
        if not self.lumps and not self.rough and not any(f.label != self.label for f in self.table):
            return ""
        try:
            alone = self.kind.plan(spot, self.thing, {**self.cfg, "others": []})
        except side_pick.NoWay:
            return "free"
        return "blocked" if side_pick._why_not(alone, side_pick.post_of(spot, self.thing), self.cfg) else "free"

    def counts(self) -> dict:
        got = [json.loads((d / "meta.json").read_text(encoding="utf-8")).get("arranged") for d in usable(self.root)]
        return {k: got.count(k) for k in MANY}

    def place(self, rng) -> tuple:
        """다음에 놓을 곳 (x, y): 전에 놓은 자리에서 먼 곳부터 보아, 책상에 붙어 있는 것과 떨어져 있고 길이 있는 첫 곳. 늘 같은 자리면 물건이 아니라 자리를 외운다."""
        m, th, area = self.c["many"], self.thing, self.cfg["side"]["area"]
        side = {k: v for k, v in self.cfg["side"].items() if k != "shortest"}            # 길이 있는지만 본다
        some = self.far_apart(rng, m, th.get("widest", th["half"]), lambda xy: not sp.move_hint(*xy, area))
        for x, y in some[:m["looks"]]:
            z = side_pick.grip_z(TABLE_Z, TABLE_Z + th["height"], th)
            try:
                self.kind.plan(side_pick.Spot(float(x), float(y), z, 0.0, TABLE_Z + th["height"], TABLE_Z), th, {**self.cfg, "side": side, "others": self.fixed})
                return x, y
            except side_pick.NoWay:
                pass
        return some[0]

    def far_apart(self, rng, where: dict, half: float, ok) -> list:
        """where의 x, y 안에서 전에 놓은 자리와 먼 것부터. half: 물건 가운데에서 겉면까지."""
        been = np.array(self.spots or [[0, 0]]) / 1000
        some = rng.uniform([where["x"][0], where["y"][0]], [where["x"][1], where["y"][1]], (300, 2))
        clear = half + self.c["many"]["apart"]
        some = [xy for xy in some if ok(xy) and all(body.distance(np.array([[*xy, 0.02]]), o)[0] > clear for o in self.fixed)]
        return sorted(some, key=lambda xy: -np.linalg.norm(been - xy, axis=1).min())

    def asks(self, rng) -> str:
        """다음에 놓을 배치를 고르고, 사람에게 할 말을 준다. 가장 덜 모은 것부터."""
        have, want = self.counts(), self.c["many"]["want"]
        self.wish = max(MANY, key=lambda k: (want[k] - have[k]) / want[k])
        x, y = self.place(rng)
        side, name = "왼쪽" if y > 0 else "오른쪽", self.thing["name"]
        return (f"[{', '.join(f'{MANY[k][0]} {have[k]}/{want[k]}' for k in MANY)}]\n  {josa(name, '을를')} 앞 {x * 100:.0f} {side} {abs(y) * 100:.0f}cm쯤에 놓고, {MANY[self.wish][1]}")

    def many_loop(self, rng=None) -> int:
        """여러 물건을 놓고 말한 것만 집는 녹화. 배치가 바랐던 것과 다르면 실제 배치로 적는다."""
        name, rng = self.thing["name"], rng or np.random.default_rng()
        if self.arm.width() < self.cfg["gripper"]["open_min"]:
            print("그리퍼가 닫혀 있어 시작하지 않습니다")
            return 1
        if not self.go:
            print("⚠ 비상정지 옆에서 하세요. 물건은 팔이 멈춰 있을 때만 만집니다. 맞은편에 앉아 있으면 얼굴이 찍힙니다", flush=True)
        while True:
            said = "" if self.go else wait(f"{self.asks(rng)}\n  손을 뗀 뒤 Enter (q = 끝, 실패 = 방금 녹화를 뺌)")
            if said == "q":
                break
            if said:
                print("  방금 것을 뺐습니다" if said == "실패" and self.rec.mark("fail") else "  Enter, q, 실패 중에 하나를 눌러 주세요")
                self.spots = self._old_spots()
                continue
            try:
                spot, plan = self.measure()
            except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
                print(f"  출발하지 않음: {e}")
                self._note("출발", str(e))
                if self.go:
                    return 1
                continue
            real = self.arranged_as = self.arranged_now(spot) or ("free" if self.back else "")      # 돌아오기 녹화는 물건 하나만 있어도 한다
            if not real:
                print(f"  {name}만 보입니다. 다른 물건도 하나 이상 놓아 주세요")
                if self.go:
                    return 1
                continue
            if self.go:
                self.wish = real
            if self.wish != "moved" and real != self.wish:
                print(f"  이 배치는 '{MANY[real][0]}'입니다. 그렇게 적고 녹화합니다")
                self.wish = real
            print(f"  {name}: 앞으로 {spot.x * 100:.0f}, 왼쪽으로 {spot.y * 100:.0f}cm. 다른 물건: {', '.join(o.name for o in self.cfg['others'])}", flush=True)
            why = self.once(spot, plan)
            if why:
                print(f"로봇이 서 있습니다: {why}. 더 움직이지 말고 알려 주세요")
                return 1
            if self.mode == "test":
                return 0 if self.last[0] else 1
        print(f"모은 것: {', '.join(f'{MANY[k][0]} {n}' for k, n in self.counts().items())} ({self.root})")
        return 0

    def loop(self) -> int:
        name = self.thing["name"]
        if self.arm.width() < self.cfg["gripper"]["open_min"]:
            if not self.go and wait("그리퍼가 닫혀 있습니다. 벌어질 자리에 손이 없습니까? 열까요? (Enter = 예, q = 아니오)") != "":
                return 0
            self.arm.open_gripper()
        if not self.go and wait(f"비상정지 옆에 있고, 테이블에 {name}만 있고, 로봇 앞과 오른쪽 50cm 안에 사람과 물건이 없습니까? 맞은편에 앉아 있으면 얼굴이 찍히니 비켜 주세요 (Enter = 예, q = 아니오)") != "":
            return 0
        while True:
            said = "" if self.go else wait(f"[{len(self.spots)}/{self.c['target']}] {josa(name, '을를')} 초록 선 안에 놓고 손을 뗀 뒤 Enter. 그 뒤로는 건드리지 마세요 (q = 끝, 실패 = 방금 것 빼기)", self.show)
            if said == "q":
                break
            if said:
                if said == "실패" and self.rec.mark("fail"):
                    self.spots = self._old_spots()
                    print("  방금 것을 뺐습니다")
                else:
                    print("  Enter, q, 실패 중에 하나를 눌러 주세요")
                continue
            try:
                spot, plan = self.measure()
            except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
                print(f"  출발하지 않음: {e}")
                self._note("출발", str(e))
                if self.go:
                    return 1
                continue
            print(f"  {name}: 앞으로 {spot.x * 100:.1f}cm, 왼쪽으로 {spot.y * 100:.1f}cm. 잡을 높이 {(spot.z - spot.table) * 100:.1f}cm (테이블에서)", flush=True)
            why = self.once(spot, plan)
            if why:
                print(f"로봇이 서 있습니다: {why}. 더 움직이지 말고 알려 주세요")
                return 1
            if self.mode != "record":
                return 0
        why = self.home()
        print("홈에서 끝냅니다" if not why else f"홈으로 못 갔습니다: {why}")
        print(f"학습에 쓸 수 있는 녹화 {len(self._old_spots())}회 ({self.root})")
        return 0


def check(st: Station, dr) -> int:
    """움직이지 않고 볼 수 있는 것 전부."""
    try:
        s, p = st.measure()
    except (sp.NotYet, side_pick.NoWay) as e:
        print(f"출발하지 않음: {e}")
        return 1
    c, links, post = st.cfg, st.links, side_pick.post_of(s, st.thing)
    face = (s.yaw - math.atan2(s.y, s.x) - p.turn + math.pi / 4) % (math.pi / 2) - math.pi / 4
    print(f"{st.thing['name']}: 앞으로 {s.x * 1000:.0f}, 왼쪽으로 {s.y * 1000:.0f}mm, 테이블 {s.table * 1000:.0f}mm, 잡을 높이 {s.z * 1000:.0f}mm, 돌아간 각도 {math.degrees(s.yaw):.0f}도")
    print(f"들어가는 방향 {math.degrees(p.turn):.0f}도, 손 기울기 {math.degrees(p.tilt):.0f}도, 옆면과 {math.degrees(face):+.0f}도 비뚤어짐")
    total = 0.0
    for n in side_pick.LEGS:
        leg = p.legs[n]
        pts = joint_path.even(leg[0], leg[1:], c["limits"], c["speed"])
        sec = joint_path.duration(leg[0], pts, c["limits"], c["speed"])
        room = body.room(leg[0], leg[1:], links, c["body"], None if n == "up" else post)
        total += sec
        print(f"  {TEXT[n]:6s} {sec:4.1f}초, 가장 낮은 곳 {min(v[0] for v in room.values()) * 1000:.0f}mm" + ("" if n == "up" else f", 물건과 틈 {min(v[1] for v in room.values()) * 1000:.0f}mm"))
    q = np.array([q for n in side_pick.LEGS for q in p.legs[n]])
    print(f"  합계 {total:.1f}초, 관절 {np.degrees(q.min(0)).round().astype(int).tolist()} ~ {np.degrees(q.max(0)).round().astype(int).tolist()}도")
    if dr is not None:                                   # 처음 가는 자세라, 우리 계산과 두산 제어기의 계산이 같은지 본다
        for n, a in (("홈", np.array(c["start_joints"])), ("앞에 선 자리", p.legs["near"][0]), ("잡는 자리", p.legs["up"][0]), ("올린 자리", p.legs["up"][-1])):
            d, m = np.array([float(v) for v in dr.fkin(dr.posj(*np.degrees(a).tolist()), 0)]), np.array(tcp_of(np.degrees(a), links))
            z = [np.array([math.cos(math.radians(v[3])) * math.sin(math.radians(v[4])), math.sin(math.radians(v[3])) * math.sin(math.radians(v[4])), math.cos(math.radians(v[4]))]) for v in (d, m)]
            print(f"  {n}: 두산 계산과 차이 {np.linalg.norm(d[:3] - m[:3]):.2f}mm, {math.degrees(math.acos(min(1.0, float(z[0] @ z[1])))):.2f}도")
    return 0


def tested(label: str) -> bool:
    """--test로 끝까지 성공한 기록이 있는지."""
    if not LOG.exists():
        return False
    return any(r["thing"] == label and r["mode"] == "test" and r["ok"] for r in map(json.loads, LOG.read_text(encoding="utf-8").splitlines()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--check", "--mock", "--test", "--vla"):
        ap.add_argument(k, action="store_true")
    ap.add_argument("--go", action="store_true", help="묻지 않고 한 번만 (--test, --mock과 함께)")
    ap.add_argument("--auto", type=int, default=0, metavar="N", help="녹화가 모두 N회가 될 때까지 물건을 다른 자리로 옮겨 놓으며 스스로 되풀이한다")
    ap.add_argument("--many", action="store_true", help="여러 물건을 놓고 말한 것만 집는 녹화. 배치는 프로그램이 알려 준다")
    ap.add_argument("--near", action="store_true", help="힘 한계를 fetch_server.py(사람에게 건네기)와 같게 낮춘다")
    ap.add_argument("--thing", default="bottle")
    a = ap.parse_args()
    mode = "check" if a.check else "mock" if a.mock else "test" if a.test else "vla" if a.vla else "record"
    if a.go and mode not in ("test", "mock"):
        raise SystemExit("--go는 --test나 --mock과 함께 씁니다")
    if a.auto and mode != "record":
        raise SystemExit("--auto는 다른 방식과 함께 쓰지 않습니다")
    a.go = a.go or a.many and mode == "test"                     # 여러 물건 시험은 묻지 않는다 (2026-12-30 사용자)
    if a.many and mode not in ("record", "test"):
        raise SystemExit("--many는 --test나 --auto하고만 함께 씁니다")
    from fetch_server import zones

    def config(label: str) -> dict:
        try:
            cfg = top_pick.setup(*(load_config(config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")), label, moves=mode not in ("check", "mock"))
        except (KeyError, top_pick.NotApproved) as e:
            raise SystemExit(e.args[0]) from e
        cfg["side"]["shortest"] = cfg["record"]["shortest"] and mode != "vla"
        if mode == "record":
            quicker(cfg)
        zones(cfg, "mock" if mode == "mock" else "real")     # 벽·기기 자리. 2026-12-24 19:19에 실물에서 46N, 118N으로 부딪힌 것이 이 프로그램이다
        if a.near:
            from fetch_thing import near_people
            near_people(cfg, load_config(config_path(ROOT, "act.yaml")))
        cfg["speed"] = rt.pick_speed(cfg["speed"], mode in ("test", "vla"))
        if mode in ("test", "vla") and not a.go:
            cfg["loop"]["max_s"] = 1800                      # 사람이 Enter를 누르기까지 기다리는 시간도 들어간다
        return cfg
    cfg = config(a.thing)
    if mode != "mock":
        rt.warn_zones()
    if "push" in cfg["things"][a.thing]:
        raise SystemExit("미는 물건은 녹화하지 않습니다. tools/act/fetch_server.py에서 '휴지 상자'를 고르세요")
    if mode in ("record", "vla") and not tested(a.thing):
        raise SystemExit("먼저 --test로 한 번 성공해야 합니다: python tools/act/record_pick.py --thing " + a.thing + " --test")
    if mode == "vla" and a.thing in cfg["smolvla_pour"].get("knows", []):      # 컵은 붓기까지 배운 모델이 안다 (시험에서만. 로봇 서버는 그대로)
        cfg["smolvla"] = {**cfg["smolvla"], **cfg["smolvla_pour"]}
        print(f"모델: {cfg['smolvla']['name']} v{cfg['smolvla']['version']} (포트 {cfg['smolvla']['port']})")
    policy = PolicyClient(model_for(cfg, a.thing, cfg["things"][a.thing]["task"])) if mode == "vla" else None      # 배우지 않은 물건이면 여기서 끝난다
    cam = topic_camera()
    if cam is None:
        raise SystemExit("카메라 토픽이 없습니다. 다른 터미널에서 먼저: CAM_FPS=30 tools/robot/camera_topic.sh")
    eyes = stream = None
    try:
        gap = np.median(np.diff([cam.read()[2] for _ in range(9)]))
        print(f"카메라 {1 / gap:.0f}장/초, 속도 {cfg['speed']['tip'] * 1000:.0f}mm/s, 내려갈 때 힘 한계 {cfg['force']['down']:.0f}N")
        if gap > 0.045 and mode in ("test", "record", "vla"):
            raise SystemExit("카메라가 느립니다. 녹화하려면 30장/초로 다시 켜 주세요: CAM_FPS=30 tools/robot/camera_topic.sh")
        if mode in ("test", "record", "vla"):
            right_camera(cam, cfg["record"])
        eyes = open_eyes(settings()["eyes"])
        if mode == "mock":
            from bedside_robot.act_mock import MockJointArm
            arm, dr = MockJointArm(cfg["start_joints"], held_width=2 * cfg["things"][a.thing]["half"]), None
            stream, root = MockStream(arm), Path(tempfile.mkdtemp(prefix="record_pick_"))
        else:
            real = load_config(config_path(ROOT, "real.yaml"))
            real["gripper"]["force_n"] = cfg["things"][a.thing]["force_n"]
            arm = rt.connect(cfg, real)
            dr, root = arm.dr, ROOT / cfg["record"]["dir"]
            if mode != "check":
                from bedside_vla.stream import RobotStream
                stream = RobotStream(real["arm"]["id"], cfg["record"]["force_hz"])
        st = Station(arm, cam, eyes, cfg, a.thing, stream, root, mode, policy, a.many, back=a.many and (a.auto > 0 or mode == "test") and not top_pick.from_top(cfg["things"][a.thing]))

        if a.many:
            sys.path.insert(0, str(ROOT / "tools"))
            from integrated.table import desk
            st.fixed = [*st.fixed, *desk()]

        def fit(st: Station) -> Station:
            """서 있는지 누워 있는지 보고 그 자세를 잡는 방법으로 바꾼 것. 못 봤으면 그대로 (이유는 잴 때 나온다)."""
            try:
                st.look()
            except sp.Turned as e:
                if e.other:
                    new, watch = config(e.other), st.watch
                    arm.speed = new["speed"]
                    if hasattr(arm, "g"):
                        arm.g.g["force_n"] = new["things"][e.other]["force_n"]
                    print("  누워 있어 위에서 잡습니다" if new["things"][e.other].get("posture") == "lying" else "  서 있어 옆에서 잡습니다", flush=True)
                    st = Station(arm, cam, eyes, new, e.other, stream, root, mode, policy)
                    st.go, st.watch = a.go, watch
            except (sp.NotYet, RuntimeError):
                pass
            return st
        if mode == "check":
            return check(fit(st), dr)
        st.go = a.go
        ask_home = not (a.go or a.many or a.auto)                    # 이것들은 묻는 대신 알리고 몇 초 뒤에 간다
        if a.go or a.auto or a.many and not rt.at_home(arm, cfg):
            print(f"⚠ {st.cfg['go_wait_s']:g}초 뒤 팔이 움직입니다 (그만두기: Ctrl+C). 비상정지 옆에 서고, 책상에는 {st.thing['name']}{'과 다른 물건 1~3개' if a.many else ''}만, 로봇 앞과 오른쪽 50cm에는 사람이 없게 하세요", flush=True)
            try:
                time.sleep(st.cfg["go_wait_s"])
            except KeyboardInterrupt:
                return 0
        with st.watch:
            if not rt.at_home(arm, cfg):
                if ask_home and wait("홈 자세가 아닙니다. 비상정지 옆에 있고, 주변에 아무도 없고, 테이블의 물건을 치웠습니까? 홈으로 갑니다 (Enter = 예, q = 아니오)") != "":
                    return 0
                why = st.home()
                if why:
                    print(f"홈으로 못 갔습니다: {why}")
                    st._note("홈으로", why)
                    return 1
            if a.many and not a.auto:
                return st.many_loop()
            if a.auto:
                return st.auto(a.auto)
            return (fit(st) if a.go else st).loop()
    finally:
        for x in (stream, eyes, cam):
            if x is not None:
                x.close()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)          # 정리는 main이 끝냈다. 로봇 연결의 스레드가 남아 있으면 끝날 때 "terminate called"로 죽는다 (2026-12-24 --check)
