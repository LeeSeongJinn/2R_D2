"""병을 집어 컵에 붓고 제자리에 놓는 시험. 모델(VLA)은 쓰지 않는다: 손목 카메라의 깊이로 잰 자리로만 움직인다.

    tools/robot/arm_run.sh tools/act/pour_trial.py --check             # 안 움직임: 병과 컵을 재고, 붓는 길까지 있는지 본다. 사진은 logs/pour/check.jpg
    tools/robot/arm_run.sh tools/act/pour_trial.py --mock --go         # 안 움직임: 가짜 팔과 만들어 낸 사진 (카메라도 필요 없다)
    tools/robot/arm_run.sh tools/act/pour_trial.py --angle 45          # ⚠ 움직임: 시작할 때와 붓기 전에만 Enter. 처음에는 45도까지만
    tools/robot/arm_run.sh tools/act/pour_trial.py                     # ⚠ 움직임: 100도 (side.yaml pour.angle)
    tools/robot/arm_run.sh tools/act/pour_trial.py --go                # ⚠ 움직임: 묻지 않고 한 번
    tools/robot/arm_run.sh tools/act/pour_trial.py --vla --check       # 안 움직임: 모델의 첫 답까지 본다 (모델 서버가 켜져 있어야 한다)
    tools/robot/arm_run.sh tools/act/pour_trial.py --vla               # ⚠ 움직임: 병까지 가기만 모델이 한다. 모델이 움직이기 전마다 Enter
    (--vla-carry를 더하면 든 병을 컵 옆으로 옮기는 것도 모델이 한다. cup-pour-smolvla v1은 쓰지 않는다: 병을 들면 카메라에 컵이 안 보여 최대 23cm 틀린다)

순서: 홈에서 병과 컵을 재기 → 병 집기 (side_pick, 실물 확인됨) → 컵 옆으로 → 기울이기 → 멈추기 → 세우기 → 제자리에 내려놓기 → 홈.
붓는 길(pour.py)은 2026-12-27 계산으로만 확인했다. 실물 첫 시험은 빈 병으로 한다.
병은 뚜껑 연 병(side.yaml bottle_open)이 기본이다. 흰 뚜껑 닫은 파란 병은 --bottle bottle.
컵 자리는 홈에서 잰 것이고, 병을 든 뒤에는 다시 보지 않는다. 재고 나서 컵을 옮기면 안 된다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_pick as rp  # noqa: E402
import spot as sp  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot import pour, pour_taught, side_pick, vla_pour  # noqa: E402

rt, ROOT = rp.rt, rp.ROOT
OUT = ROOT / "logs/pour"
TAUGHT = ROOT / "ros2_ws/src/bedside_robot/config/pour_taught.yaml"      # 직접교시한 값 (teach_pour.py가 쓴다). 있으면 쓴다
ASK = ("컵 옆으로 옮기기", "병 기울이기")          # 이 구간 앞에서만 Enter를 기다린다 (pour.py의 이름)


def config(mode: str, angle: float | None, go: bool, bottle: str = "bottle_open", taught: dict | None = None, slow: bool = True) -> dict:
    from fetch_server import zones
    files = [rp.load_config(rp.config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")]
    cfg = rp.top_pick.setup(*files, bottle, moves=mode == "real")
    zones(cfg, "mock" if mode == "mock" else "real")
    cfg["speed"] = rt.pick_speed(cfg["speed"], slow)              # 천천히 (--test와 같은 속도). 녹화(pour_record.py)는 병·컵 녹화와 같은 속도
    if taught:
        cfg = pour_taught.use(cfg, taught, bottle)
    p = cfg["side"]["pour"]
    if angle is not None:
        top = math.degrees(p["angle"])
        if not 10 <= angle <= top + 0.01:
            raise SystemExit(f"--angle은 10에서 {top:.0f}도 사이입니다 (side.yaml pour.angle 또는 교시한 각도)")
        p["angle"] = math.radians(angle)
    if not go:
        cfg["loop"]["max_s"] = 1800                               # 사람이 Enter를 누르기까지 기다리는 시간도 들어간다
    return cfg


def _mm(s) -> list:
    return [round(float(s.x) * 1000, 1), round(float(s.y) * 1000, 1)]


def cup_spot(st) -> side_pick.Spot:
    """방금 st.look()이 함께 잰 테이블에서 컵 자리. 붓지 못할 컵이면 NotYet."""
    got = [f for f in st.table if f.label == "cup"]
    if not got:
        raise sp.NotYet("컵이 안 보여요. 병에서 15cm 넘게 떨어뜨려 세워 주세요")
    if len(got) > 1 and st.goes:
        got = [max(got, key=lambda f: f.conf)]
    if len(got) > 1:
        raise sp.NotYet("컵이 여러 개 보여요. 하나만 두세요")
    f = got[0]
    if f.posture != "standing":
        raise sp.NotYet("컵이 누워 있어요. 입구를 위로 세워 주세요")
    near = 1 - st.c["pour"]["cup_off"] / math.hypot(f.x, f.y)      # 로봇 쪽으로 당긴다
    return side_pick.Spot(f.x * near, f.y * near, f.z, 0.0, f.top_z, f.z - f.height / 2)


def on_table(cup: side_pick.Spot, thing: dict, table: float) -> side_pick.Spot:
    """컵 테두리 높이를 책상 + 자로 잰 높이로 올려 본 자리 (잰 것이 더 높으면 그대로).
    홈에서 잰 높이는 4~8mm 낮다 (실물 병 9회, 2026-12-27). 그대로 쓰면 테두리 위 2cm 여유가 줄어든다."""
    top = max(cup.top, table + thing["height"], cup.table + thing["height"])
    return side_pick.Spot(cup.x, cup.y, cup.z, cup.yaw, top, cup.table)


class Tasks:
    """모델 하나에 할 일 글을 바꿔 가며 묻는다. at("grasp"), at("carry"), at("tilt"), at("upright")가 PolicyClient와 같은 모양(ask)을 준다.
    붓기를 한 가지 글(pour)로 배운 모델(v1)에는 뒤의 셋을 모두 그 글로 묻는다."""

    def __init__(self, client, tasks: dict, links=None):
        self.client, self.tasks, self.links = client, tasks, links
        m = getattr(client, "m", None) or {}
        self.place, self.tissue_z = bool(m.get("place")), m.get("tissue_z")
        self.tip = bool(m.get("tip"))                              # 휴지 자리로 갑 가운데가 아니라 잰 휴지 끝을 배웠는지
        self.spots, self.see = bool(m.get("spots")), None          # 물건 표시 사진도 배운 모델인지와, 그것을 만드는 함수 (spotlight.seer. 카메라를 켠 뒤에 넣는다)

    def at(self, name: str, at=None):
        """at: 물건 자리 (x, y, 윗면 높이) [m]. 자리를 배운 모델(act.yaml smolvla_pour.place)만 쓰고, 그런 모델에 안 주면 묻지 않는다."""
        def ask(img, joints, width, step: str = "", at=at):
            said = self.tasks.get(f"{name}_{step}") or self.tasks.get(name) or (self.tasks["pour"] if name in ("carry", "tilt", "upright") else self.tasks[name])
            m = {**self.client.m, "task": said}
            if self.place:
                if at is None or not np.isfinite(at).all():
                    raise ValueError(f"물건 자리를 모르는 채로 모델에 물었습니다 ({said})")
                m["toward"] = joint_path.toward(joints, at, self.links).tolist()
            self.client.m = m
            if self.spots:
                if self.see is None:
                    raise ValueError("물건 표시 사진을 만들 수 없는 채로 모델에 물었습니다")
                label = "tissue_box" if name == "tissue" else "cup" if name in ("cup", "carry", "tilt", "upright") else "bottle"
                return self.client.ask(img, joints, width, self.see(img, joints, at, label))
            return self.client.ask(img, joints, width)
        return SimpleNamespace(ask=ask, place=self.place, tip=self.tip, tissue_z=self.tissue_z,
                               step=lambda step, at=at: SimpleNamespace(ask=lambda *a: ask(*a, step=step, at=at)))      # step: 집는 일 안의 단계 (vla_whole.py). 그 글을 안 배운 모델이면 하나로 묻는다

    def close(self) -> None:
        self.client.close()


class Mixed:
    """일마다 다른 모델에 묻는다 (act.yaml mix). at(이름)은 Tasks와 같다. 휴지와 컵이 아닌 것은 모두 붓기 모델."""

    def __init__(self, by: dict):
        self.by = by

    def at(self, name: str, at=None):
        return self.by.get(name, self.by["pour"]).at(name, at)

    def show(self, see) -> None:
        """물건 표시 사진을 만드는 함수 (spotlight.seer)."""
        for t in self.by.values():
            t.see = see

    @property
    def place(self) -> bool:
        """붓기 모델이 컵 자리도 받는지 (Trial.once가 본다)."""
        return self.by["pour"].place

    @property
    def spots(self) -> bool:
        return any(t.spots for t in self.by.values())

    def close(self) -> None:
        for t in self.by.values():
            t.close()


def mixed(cfg: dict) -> Mixed:
    by = {}
    try:
        for k, m in cfg["mix"].items():
            same = next((t for t in by.values() if (t.client.m["port"], t.client.m["sha256"]) == (m["port"], m["sha256"])), None)
            by[k] = Tasks(same.client, m["tasks"], cfg["limits"]["links"]) if same else model({**cfg, "smolvla_pour": m})      # 같은 모델은 하나만 켜서 같이 쓴다. 서버는 한 번에 한 곳만 상대한다
    except SystemExit:                                            # 하나라도 다르거나 꺼져 있으면 시작하지 않는다
        for t in by.values():
            t.close()
        raise
    return Mixed(by)


def model(cfg: dict) -> Tasks:
    """붓기를 배운 모델 (act.yaml smolvla_pour)에 연결한다."""
    from bedside_vla.client import PolicyClient, PolicyError
    m = {**cfg["model"], **cfg["smolvla_pour"]}
    if not m["sha256"]:
        raise SystemExit("붓기 모델이 아직 정해지지 않았습니다 (bedside_robot/config/act.yaml smolvla_pour.sha256)")
    try:
        return Tasks(PolicyClient(m), m["tasks"], cfg["limits"]["links"])
    except PolicyError as e:
        raise SystemExit(f"{e} (포트 {m['port']})") from e


class Shots:
    """붓는 동안의 일을 적고, 기울였을 때 손목 사진을 한 장 남긴다."""

    def __init__(self, cam, folder: Path, name: str, rec=None):
        self.cam, self.folder, self.name, self.events, self.rec = cam, folder, name, [], rec

    def event(self, name: str, **kw) -> None:
        self.events.append({"event": name, "t": round(time.time(), 2), **kw})
        if self.rec:
            self.rec.event(name, **kw)
        if name == "pour_upright":                                # 다 기울이고 멈춘 끝
            import cv2
            self.folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.folder / f"{self.name}_tilted.jpg"), self.cam.peek()[0])


class Trial:
    def __init__(self, st, ask, say=lambda s: print("  " + s, flush=True), out: Path = OUT):
        """ask(글): 다음 구간 전에 사람에게 묻는다. ""이면 간다."""
        self.st, self.ask, self.say, self.out = st, ask, say, out
        self.cup, self.thing = None, {**st.all_things["cup"]}
        self.after = None                                          # 붓고 병을 든 채 이어서 할 일 (run → 멈춘 이유). 없으면 제자리에 두고 홈으로. 있으면 녹화는 그 전에 끝난다
        self.model = None                                          # Tasks가 있으면 든 병을 모델이 옮기고, 기울이고, 세운다 (vla_pour.py). 병까지 가는 것은 st.policy
        self.rec, self.task, self.refusal = None, "", None          # rec: 학습용 녹화기 (pour_record.py). 없으면 저장하지 않는다. refusal: 출발하지 않은 이유(예외)

    def _pour_way(self, spot, plan):
        """이 길로 집었을 때의 붓는 길. 없으면 NoWay."""
        st, links = self.st, self.st.links
        held = side_pick.held_by(plan, spot, st.thing, links)
        cup = pour.cup_of(on_table(self.cup, self.thing, spot.table), self.thing)
        return pour.plan(plan.legs["up"][-1], held, pour.mouth_in_hand(spot, plan.legs["up"][0], links), cup, st.cfg)

    def ready(self, spot, plan) -> str:
        try:
            self._pour_way(spot, plan)
        except side_pick.NoWay as e:
            return f"집어도 부을 수 없는 자리예요: {e}"
        return ""

    def measure(self, tries: int = 3) -> tuple:
        """(병 자리, 집는 길). 붓는 길까지 있는 것만. 컵 자리는 self.cup."""
        for left in reversed(range(tries)):
            try:
                spot = self.st.look()
                self.cup = cup_spot(self.st)
                spot, plan = self.st.measure(spot=spot)              # 잡는 방향은 녹화(record_pick.py)와 똑같이, 붓기를 따지지 않고 고른다 (2026-12-27 사용자)
                why = self.ready(spot, plan)
                if why:
                    raise side_pick.NoUse(why)
                return spot, plan
            except (sp.NotYet, RuntimeError) as e:
                if isinstance(e, side_pick.NoWay) or not left:
                    raise
                time.sleep(self.st.cfg["loop"]["settle_s"])

    def describe(self, spot, plan) -> pour.Pour:
        w, c, s = self._pour_way(spot, plan), self.cup, self.st.cfg["side"]
        skew = math.degrees(math.remainder(math.atan2(spot.y, spot.x) + plan.turn - spot.yaw, math.pi / 2))
        print(f"  잡는 자세: 아래로 {math.degrees(plan.tilt):.0f}도 숙이고, 병 옆면과 {abs(skew):.0f}도 비뚤게" + (f" (병을 위에서 보아 시계 {'반대 ' if skew > 0 else ''}방향으로 {abs(skew):.0f}도 돌려 놓으면 똑바로 잡습니다)" if abs(skew) >= 3 else ""))
        if "az" in s["pour"]:
            r = joint_path.frame(w.tilt[-1], self.st.links)[1]
            off = math.degrees(math.remainder(math.atan2(r[1, 2], r[0, 2]) - math.atan2(c.y, c.x) - s["pour"]["az"], 2 * math.pi))
            if abs(off) > 1:
                print(f"  ⚠ 이 자리에서는 교시한 방향 그대로 부을 길이 없어 손을 {abs(off):.0f}도 돌려 붓습니다")
            if not w.moved and any(s["pour"]["start"]):
                print("  ⚠ 이 자리에서는 교시한 붓기 시작 자리로 갈 길이 없어, 제자리에서 기울입니다")
        print(f"  병: 앞으로 {spot.x * 100:.1f}, 왼쪽으로 {spot.y * 100:.1f}cm. 컵: 앞으로 {c.x * 100:.1f}, 왼쪽으로 {c.y * 100:.1f}cm (둘 사이 {math.hypot(spot.x - c.x, spot.y - c.y) * 100:.0f}cm)")
        print(f"  붓는 길 있음: 병을 {math.degrees(self.st.cfg['side']['pour']['angle']):.0f}도 기울임 (6번 관절 {math.degrees(w.turn6):+.0f}도), 병 입구 가운데는 컵 테두리에서 {(w.mouth[2] - max(c.top, spot.table + self.thing['height'])) * 100:.1f}cm 위", flush=True)
        return w

    def once(self) -> tuple:
        """한 번 (_once). rec이 있으면 출발부터 병을 제자리에 두고 홈에 올 때까지 녹화한다. 끝까지 된 것만 success."""
        self.run = self.pouring = self.refusal = None
        result, why = "halted", "프로그램 오류"
        try:
            result, why = self._once()
        finally:
            self._end("" if result == "poured" else why)
        return result, why

    def _end(self, why: str) -> None:
        """녹화를 끝낸다. 이미 끝났으면 아무것도 하지 않는다."""
        if self.rec and self.rec.dir is not None:
            s = self.run.spot if self.run else None
            self.rec.meta.update(why=why, **({"xy": _mm(s), "top_z": round(s.top * 1000, 1)} if s else {}),
                                 width_mm=round(self.run.r.widths[-1] * 1000, 1) if self.run and self.run.r.widths else None)
            self.rec.end("fail" if why else "success")

    def _begin(self, spot, plan) -> None:
        c, p = self.cup, self.st.cfg["side"]["pour"]
        self.rec.begin(task=self.task, said="", object="pour", bottle=self.st.key, xy=_mm(spot), home_xy=_mm(spot), cup_xy=_mm(c), top_z=round(spot.top * 1000, 1), cup_top_z=round(c.top * 1000, 1),
                       angle=round(math.degrees(spot.yaw), 1), turn=round(math.degrees(plan.turn), 1), tilt=round(math.degrees(plan.tilt), 1), pour_deg=round(math.degrees(p["angle"]), 1),
                       hold_s=p["hold_s"], force_n=p["force_n"], speed_tip=self.st.cfg["speed"]["tip"],
                       others=[[o.name, round(o.x * 1000), round(o.y * 1000)] for o in self.st.cfg.get("others", ())])
        self.rec.event("open_done", width=round(self.st.arm.width() * 1000, 1))

    def _once(self) -> tuple:
        """(결과, 글). 결과: poured 붓고 제자리에 둠 / refused 출발 안 함 / missed 붓지 못하고 병을 두고 홈에 옴 / halted 그 자리에 섬."""
        st = self.st
        try:
            spot, plan = self.measure()
            self.describe(spot, plan)
        except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
            self.refusal = e
            return "refused", str(e)
        if self.rec:
            self._begin(spot, plan)
        run = st.runner(spot, plan, watch=st.watch, say=self.say, before=self._before, rec=self.rec)
        run.avoid = st.avoid
        why = run.pick()
        self.run, self.pouring = run, None
        if getattr(st, "near_shot", None):                         # 가까이에서 본 사진과 깊이: 원인을 볼 때와 나중에 이 병을 학습할 때 쓴다
            import cv2
            name = self.out / f"{datetime.now():%Y%m%d_%H%M%S}_near"
            self.out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(f"{name}.jpg", st.near_shot[0])
            cv2.imwrite(f"{name}_depth.png", np.uint16(np.round(st.near_shot[1] * 1000)))
            if getattr(st, "front_shot", None):                    # 깊이로는 손 가운데가 아니라고 해서 색으로 다시 본 사진
                cv2.imwrite(f"{str(name)[:-5]}_front.jpg", st.front_shot[0])
                cv2.imwrite(f"{str(name)[:-5]}_front_depth.png", np.uint16(np.round(st.front_shot[1] * 1000)))
            st.near_shot = st.front_shot = None
        if why:
            if not isinstance(run.why, side_pick.Miss) or run.lost:
                return "halted", f"집다가 멈춤: {why}"
            back = run.leave()
            return ("halted", f"{why}. 돌아오다가 멈춤: {back}") if back else ("missed", f"집지 못했어요: {why}")
        shots = Shots(st.cam, self.out, f"{datetime.now():%Y%m%d_%H%M%S}", self.rec)
        try:                                                      # 가까이에서 다시 재어 잡은 자세로 길을 새로 만든다
            self.pouring = pour.for_episode(run, run.spot, on_table(self.cup, self.thing, run.spot.table), self.thing, shots)
            if self.model:
                axis = pour.mouth_in_hand(run.spot, run.p.legs["up"][0], st.links)[1]
                cup = {"at": (self.cup.x, self.cup.y, self.cup.top)} if getattr(self.model, "place", False) else {}      # 물건 자리도 받는 모델에는 컵 자리
                self.pouring = vla_pour.VlaPouring(self.pouring, axis, st.cam, *(self.model.at(k, **cup) for k in ("carry", "tilt", "upright")))
        except side_pick.NoWay as e:
            back = run.leave()
            return ("halted", f"{e}. 도로 내려놓다가 멈춤: {back}") if back else ("missed", f"부을 길이 없어 병을 도로 두었어요: {e}")
        why = run.then(self._level) or self.pouring.pour()
        self.events = shots.events
        if why:
            return "halted", f"붓다가 멈춤: {why}"
        if self.after:
            self.run = run
            self._end("")
            back = self.after(run)
            return ("halted", f"붓고 나서 병을 옮기다가 멈춤: {back}") if back else ("poured", "붓고 병을 새 자리에 두었어요")
        back = run.leave()
        return ("halted", f"붓고 나서 내려놓다가 멈춤: {back}") if back else ("poured", "붓고 병을 제자리에 두었어요")

    def _before(self, text: str) -> str:
        """집기와 되돌아오기는 묻지 않고 이어서 간다 (2026-12-27 사용자). 실물로 안 해 본 붓는 구간과 모델이 움직이는 구간만 묻는다."""
        return self.ask(text) if text in ASK or text.endswith("(모델)") else ""

    def _level(self) -> None:
        """병을 든 채의 힘을 새 기준으로."""
        self.run.force0 = np.asarray(self.st.arm.force(), float)

    def back(self) -> str:
        """멈춘 자리에서 되돌아온다: 붓던 길을 거꾸로 → 병을 제자리에 → 홈. 문제면 이유. 사람이 확인한 뒤에만 부른다."""
        self.st.watch.why = ""
        why = self.pouring.back() if self.pouring and self.run.held and self.run.leg == side_pick.LEGS[-1] else ""
        return why or self.run.leave()


def picture(st, spot, trial, path: Path) -> None:
    """홈 사진에 병(파랑)과 컵 테두리(빨강)의 잰 자리를 그린다."""
    import cv2
    img = st.cam.read()[0].copy()
    t = sp.camera_pose(st.arm.joints(), st.links, st.hand, st.tcp)
    a = np.linspace(0, 2 * math.pi, 40)
    for s, r, color in ((spot, st.thing["half"], (255, 80, 0)), (trial.cup, trial.thing["widest"], (0, 0, 255))):
        ring = np.c_[s.x + r * np.cos(a), s.y + r * np.sin(a), np.full(len(a), s.top)]
        cv2.polylines(img, [np.int32(sp.pixels(ring, st.k, t))], True, color, 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def mock_station(cfg: dict, bottle=(0.60, 0.0, 0.3), cup=(0.60, 0.20), thing: str = "bottle_open"):
    """가짜 팔과 만들어 낸 사진의 Station. 실제보다 훨씬 빨리 움직인다."""
    import fake_scene as sc
    for v in (cfg["speed"], cfg["speed"]["low"]):
        v["tip_max"] = 1e9
    cfg["loop"].update(settle_s=0.0, poll_s=0.002, start_wait_s=0.01)
    cfg["record"]["pour"]["cup_off"] = 0.0                        # 만들어 낸 사진은 컵을 제자리에 잰다
    w = sc.FakeWorld(cfg["start_joints"], cfg["limits"]["links"], [(sc.bottle_open if thing == "bottle_open" else sc.bottle)(*bottle), sc.cup(*cup)], fast=200)
    pose = rp.eye_of(cfg["limits"]["links"])
    st = rp.Station(w, sc.FakeCamera(w, pose, w.scene), sc.FakeEyes(w, pose, w.scene), cfg, thing, None, ROOT / "logs/mock", "fetch")
    return st, w


def note(result: str, why: str, trial: Trial, angle: float) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    run, c = getattr(trial, "run", None), trial.cup
    row = {"time": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "result": result, "why": why, "angle": round(math.degrees(angle)),
           "cup": c and [round(float(v), 4) for v in (c.x, c.y, c.top)], "bottle": run and [round(float(v), 4) for v in (run.spot.x, run.spot.y, run.spot.top)],
           "peak_n": run and run.r.peak_n, "widths": run and run.r.widths, "events": getattr(trial, "events", [])}
    with (OUT / "trials.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="움직이지 않고 재기와 길 찾기만")
    ap.add_argument("--mock", action="store_true", help="가짜 팔")
    ap.add_argument("--go", action="store_true", help="묻지 않고 한 번")
    ap.add_argument("--angle", type=float, help="병을 기울일 각도(도). 비우면 side.yaml pour.angle")
    ap.add_argument("--bottle", choices=["bottle_open", "bottle"], default="bottle_open", help="bottle_open: 뚜껑 연 병 (가까이에서는 깊이로만 찾는다), bottle: 흰 뚜껑 닫은 파란 병")
    ap.add_argument("--no-taught", action="store_true", help="직접교시한 값을 쓰지 않고 계산한 자세로")
    ap.add_argument("--vla", action="store_true", help="병까지 가기를 배운 모델이 한다. 집기, 옮기기, 기울이기는 잰 자리에 맞춘다")
    ap.add_argument("--vla-carry", action="store_true", help="--vla에 더해, 든 병을 컵 옆으로 옮기고, 기울이고, 세우는 것도 모델이 한다")
    a = ap.parse_args()
    a.vla = a.vla or a.vla_carry
    if a.vla:
        a.no_taught = True                                        # 녹화가 계산한 자세로 부은 것이라 모델도 그 자세를 배웠다
    mode = "mock" if a.mock else "check" if a.check else "real"
    taught = None if a.no_taught or not TAUGHT.exists() else rp.load_config(TAUGHT)
    if taught:
        print(f"직접교시한 값을 씁니다 ({taught['time']}. 쓰지 않으려면 --no-taught)\n  {pour_taught.told(taught)}")
    cfg = config(mode, a.angle, a.go, a.bottle, taught)
    angle, eyes, cam, tasks = cfg["side"]["pour"]["angle"], None, None, None
    ask = (lambda text: "") if a.go else (lambda text: "" if rp.wait(f"  다음: {text} (Enter = 예, q = 그만)") == "" else "사람이 그만둠")
    try:
        if mode == "mock":
            st, _ = mock_station(cfg, thing=a.bottle)
            st.watch = lambda: ""
            trial = Trial(st, ask)
            if a.vla:
                from fake_pour_model import FakeModel
                FakeModel(trial).use()
                trial.model = trial.model if a.vla_carry else None
            result, why = trial.once()
            print(f"{result}: {why}")
            return 0 if result == "poured" else 1
        tasks = model(cfg) if a.vla else None                     # 모델이 없으면 로봇에 연결하기 전에 끝난다
        rt.warn_zones()
        cam = rp.topic_camera()
        if cam is None:
            raise SystemExit("카메라 토픽이 없습니다. 다른 터미널에서 먼저: CAM_FPS=30 tools/robot/camera_topic.sh")
        eyes = rp.open_eyes(rp.settings()["eyes"])
        real = rp.load_config(rp.config_path(ROOT, "real.yaml"))
        real["gripper"]["force_n"] = cfg["side"]["pour"]["force_n"]      # 붓기는 30N (2026-12-28 사용자). 병만 집을 때의 things.*.force_n(40N)과 다르다
        arm = rt.connect(cfg, real)
        st = rp.Station(arm, cam, eyes, cfg, a.bottle, None, ROOT / "logs/pour", "fetch", tasks and tasks.at("grasp"))
        sys.path.insert(0, str(ROOT / "tools"))
        from integrated.table import desk
        st.go_around(desk())                                      # 부딪히는 것 말고는 막지 않는다. 손도 막지 않는다 (2026-12-30 사용자)
        trial = Trial(st, ask)
        trial.model = tasks if a.vla_carry else None
        if mode == "check":
            try:
                spot, plan = trial.measure()
                trial.describe(spot, plan)
            except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
                print(f"출발하지 않음: {e}")
                return 1
            picture(st, spot, trial, OUT / "check.jpg")
            if tasks:
                from bedside_robot.vla_side import approach
                now = arm.joints()
                points, there = approach(*tasks.at("grasp", at=(spot.x, spot.y, spot.top)).ask(st.cam()[0], now, arm.width()), now, spot, cfg)
                why = joint_path.check(now, points, cfg["limits"]) or side_pick.guard(now, points, cfg, side_pick.post_of(spot, st.thing)) if points else "움직이지 않으려 해요"
                tip = joint_path.pose(points[-1], st.links)[0] * 100 if points else None
                print(f"  모델의 첫 답: {why or '검사 통과'}" + (f", 손끝을 앞 {tip[0]:.0f}, 왼쪽 {tip[1]:.0f}, 높이 {tip[2]:.0f}cm로" if points and not why else ""))
            print(f"확인만 했고 움직이지 않았습니다. 잰 자리 사진: {OUT / 'check.jpg'} (파랑 병, 빨강 컵)")
            return 0
        with st.watch:
            say = "병이 비어 있고, 책상에 병과 컵만 있고, 비상정지에 손이 닿고, 팔이 닿는 곳에 아무도 없습니까?"
            if a.go:
                print(f"⚠ {say}\n{cfg['go_wait_s']}초 뒤 팔이 움직입니다 (그만두기: Ctrl+C)", flush=True)
                end = time.monotonic() + cfg["go_wait_s"]
                while time.monotonic() < end:
                    if st.watch():
                        return 0
                    time.sleep(0.02)
            elif rp.wait(f"⚠ {say} 병을 {math.degrees(angle):.0f}도 기울입니다 (Enter = 예, q = 아니오)") != "":
                return 0
            if arm.width() < cfg["gripper"]["open_min"]:
                print("그리퍼가 닫혀 있어 시작하지 않습니다")
                return 1
            if not rt.at_home(arm, cfg):
                if a.go or rp.wait("홈 자세가 아닙니다. 책상을 비웠습니까? 홈으로 갑니다 (Enter = 예, q = 아니오)") != "":
                    print("홈 자세가 아니어서 시작하지 않습니다")
                    return 1
                why = st.home()
                if why or rp.wait("병과 컵을 세우고 물러나 주세요 (Enter = 계속, q = 그만)") != "":
                    print(why and f"홈으로 못 갔습니다: {why}")
                    return 1
            result, why = trial.once()
            note(result, why, trial, angle)
            print(f"{result}: {why}", flush=True)
            if result != "halted":
                return 0 if result == "poured" else 1
            print("로봇이 서 있습니다. 병과 컵, 팔 둘레를 확인하세요", flush=True)
            if trial.run.lost or rp.wait("온 길로 되돌아가 병을 제자리에 놓고 홈에 갈까요? (Enter = 예, q = 그대로 둠)") != "":
                return 1
            why = trial.back()
            print(f"되돌아오지 못했습니다: {why}. 더 움직이지 말고 알려 주세요" if why else "홈에 왔습니다")
            return 1
    finally:
        for x in (eyes, cam, tasks):
            if x is not None:
                x.close()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)          # 로봇 연결의 스레드가 남아 있으면 끝날 때 죽는다 (record_pick.py와 같음)
