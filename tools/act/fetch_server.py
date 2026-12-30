"""⚠ --real 일 때 이 프로그램은 로봇과 그리퍼를 움직인다. 사람이 비상정지 버튼 옆에서 직접 실행한다. 기본은 모의 (장비를 안 움직임).

robot 노드(fetch_arm.py)가 맡긴 물건을 환자에게 건넨다. (전에는 시선 웹 gaze_ui도 불렀다. 2026-12-30에 지움)
티슈는 학습한 모델(SmolVLA)로 뽑고, 병·컵·충전기는 재어서 집는다 (fetch_thing.py. SmolVLA가 배운 물건이면 가까이까지는 모델이 간다).

  python tools/act/fetch_server.py                                  # 모의: 가짜 팔. 장비 없이 화면 흐름 시험 (127.0.0.1:8765)
  ROBOT_TOKEN=아무글자 python tools/act/fetch_server.py --host 0.0.0.0    # 다른 PC(시선 PC)에서 받는다. 토큰 필수
  python tools/act/fetch_server.py --real                           # 실제 팔. 먼저 브링업과 모델 서버(bedside_vla/policy_server.py)

환자 카드: 화면에서 온 요청은 여기서 검사한다 (card_gate.py. 금식이면 마실 것을 거부하고 간호사 화면에 알린다). robot 노드가 보낸 것은 그 노드가 이미 검사했다.
순서: 이름 → 배운 모델 찾기 (act.yaml fetch.items. 없으면 거부하고 명령을 하나도 안 낸다) → 건네줄 곳에 팔이 닿는지 미리 검사
     → 홈 자세·그리퍼 열림 확인 → 손목 카메라로 갑 확인 (학습한 RF-DETR, fetch.detector. 못 찾으면 출발 안 함) → ACT로 뽑기 (bedside_robot/act_run.py, real_trial.py와 같은 검사)
     → 건네줄 곳(give.xyz)으로 천천히 → 위로 3N 당기면 열기 → 홈 (bedside_robot/give.py)
멈춤: POST /stop (화면의 [중지] 버튼), 이 터미널의 Ctrl+C, 비상정지 버튼. 화면이 /state를 link_timeout_s 넘게 안 물어도 멈춘다.
      화면의 중지 버튼은 비상정지 버튼을 대신하지 않는다.
멈추거나 실패하면 로봇은 그 자리에 선다. 이 터미널에서 사람이 확인하고 Enter를 눌러야 다시 받는다 (실제 팔). 모의는 바로 되돌린다.
사람 감시: 음성으로 온 일은 robot 노드가 본다. 화면으로 온 일은 --human을 붙였을 때만 본다 (기본은 안 봄, 2026-12-24 사용자 결정).
금지 구역: act.yaml limits와 common.yaml forbidden_boxes를 합쳐, 손끝만이 아니라 팔 전체로 본다.

HTTP (JSON. 다른 PC에서 받을 때는 X-Robot-Token 머리글):
  GET  /state        → {"state": idle|working|handover|returning|stopping|stopped|error, "item", "message", "result", "seq", "items", "mode",
                        "undo": 되돌릴 수 있는 마지막 일 {"id", "name", "n": 몇 번까지} 또는 null,
                        "job": 지금(마지막) 일의 번호, "done": 마지막으로 끝난 일 {"job", "result", "message"}, "waiting": 들고 서서 기다리는 중인지,
                        "feeding": 입 앞에 선 때부터 그 일이 끝날 때까지 (이때는 취소가 멈춤이 아니라 "다 드셨다")}
                         "done"의 "holding": 그 일이 끝난 때 그리퍼에 물건이 있었는지
  GET  /state?who=robot&near=0|1&where=1 → robot 노드가 묻는 것. "tip"(손끝 m), "ahead"(남은 길의 손끝들), "holding"(그리퍼를 닫은 뒤 아직 안 열었는지)이 더 온다. near=1이면 놓은 뒤 물러나지 않고 기다린다
      일을 맡긴 쪽(who)이 link_timeout_s 넘게 안 물으면 멈춘다. 다른 쪽이 묻는 것은 치지 않는다
  POST /fetch {"item": "휴지", "who": ""} → 202 시작 / 403 환자 상태 때문에 안 됨 / 409 바쁨·멈춘 상태 / 400 배운 모델이 없는 물건
  POST /table/save {"name": "", "who": "robot"} → 지금 테이블의 물건 자리를 날짜, 시각과 함께 저장한다 (팔은 홈에 있는 채로 본다). robot 노드만 (403)
  POST /table/restore {"id": "", "who": "robot"} → 저장한 테이블대로 물건을 하나씩 옮긴다. 옮길 때마다 다시 잰다. robot 노드만 (403)
  GET  /tables     저장한 테이블들 [{"id", "t", "name", "items"}]. /state의 "tables"가 바뀌면 다시 묻는다
  POST /undo {"id": "", "who": ""} → 마지막으로 건넨 물건을 테이블에서 찾아 원래 자리에 돌려놓는다. id를 주면 그것이 마지막 일일 때만.
      202 시작 / 409 바쁨·멈춘 상태·그 사이 다른 일을 함 / 400 되돌릴 것이 없음. 티슈는 되돌리지 않는다 (목록에 없다)
  POST /look {"point": [x, y, z], "who": "robot"} → 시선이 닿은 점으로 손목 카메라를 돌리고 그대로 둔다 (결과 looked, /state의 turned).
      갈 수 없으면 움직이지 않고 refused. robot 노드만 (403). 다음 /fetch·/undo는 온 길로 홈에 돌아온 뒤 시작한다
  POST /home {"who": "robot"} → 돌려 둔 카메라를 온 길로 홈에
  POST /done         → 먹여주기(과자)에서 입 앞에 서서 기다리는 중에 "다 드셨다". 물러나 제자리에 둔다. 202 / 409 먹여주는 중이 아님
  POST /stop         → 200 (언제나 받는다). 헤더 X-Stop-Reason(퍼센트 인코딩)에 이유가 있으면 그대로 말한다. 없으면 화면의 버튼으로 본다
  GET  /camera.jpg   → 손목 카메라 최신 사진 (저장하지 않음. 모의는 503). 먹여주기 중에는 얼굴 인식과 과자→입 거리를 그린 사진
"""
from __future__ import annotations

import argparse
import copy
import hmac
import importlib.util
import json
import math
import os
import signal
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ("ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot", "ros2_ws/src/bedside_vla", "ros2_ws/src/bedside_bringup"):
    sys.path.insert(0, str(ROOT / p))
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.korean import josa  # noqa: E402
from bedside_core.memory import tables  # noqa: E402
from bedside_core.memory.episodes import Episodes  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_core.scene import graph, restore  # noqa: E402
from bedside_robot.act_mock import MockJointArm  # noqa: E402
from bedside_robot.act_run import ActRun  # noqa: E402
from bedside_core.safety.crowd import Crowd  # noqa: E402
from bedside_robot.give import DOWN, give, reachable  # noqa: E402
from bedside_robot.side_pick import Spot  # noqa: E402
from bedside_robot.signals import close_like_ctrl_c  # noqa: E402

TISSUE, SNACK, POUR = "tissue", "snack", "pour"
DONE = ("handed", "returned", "already", "looked", "poured")          # 끝까지 된 결과. poured: 물을 컵에 따르고 병을 제자리에 둠

LOOPBACK = ("127.0.0.1", "localhost", "::1")


class HumanGuard:
    """사람 감시가 없을 때 (사용자 결정 2026-12-24). 늘 "" (멈출 이유 없음)."""
    ready = False

    def __call__(self, waiting: bool = False) -> str:
        return ""

    def near(self) -> bool:
        return False


class RosHuman(HumanGuard):
    """--human: 고정 카메라의 사람 감시(bedside_gaze/human_node.py)를 받아, 화면으로 온 일도 사람이 가까우면 멈춘다.
    음성으로 온 일은 robot 노드가 같은 계산(Crowd)으로 이미 본다."""
    ready = True

    def __init__(self, cfg: dict, where, thick: float, clock=time.monotonic):
        """cfg: common.yaml + real.yaml. where(): 지금 팔의 자리 (where 함수의 답)."""
        self.crowd, self.where, self.thick, self.clock, self.lock = Crowd(cfg), where, thick, clock, threading.Lock()

    def listen(self, node) -> None:
        from bedside_interfaces.msg import HumanState
        node.create_subscription(HumanState, "human_state", self.take, 10)

    def take(self, m) -> None:
        with self.lock:
            self.crowd.take(m, self.clock(), time.time())

    def _close(self, still: bool) -> str:
        w = self.where()
        if w["tip"] is None:
            return self.crowd.near(None, self.clock())
        return self.crowd.near([w["tip"]] + ([] if still else w["ahead"]), self.clock(), w["arm"][:1] if still else w["arm"], self.thick)

    def __call__(self, waiting: bool = False) -> str:
        """waiting: 물건을 든 채 서서 받기를 기다리는 중. 손이 와도 된다."""
        with self.lock:
            return "사람 감시 끊김" if self.crowd.lost(self.clock()) else "" if waiting else self._close(False)

    def near(self) -> bool:
        with self.lock:
            return self.crowd.lost(self.clock()) or bool(self._close(True))

    def heads(self) -> list:
        """지금 보이는 머리의 점들 (로봇 기준). 끊겼거나 좌표 기준이 다르면 빈 목록."""
        with self.lock:
            c = self.crowd
            return [] if c.lost(self.clock()) or c.frame != c.cfg["frames"]["base"] else [p for kind, p in c.people if kind == "head"]


class Status:
    def __init__(self, items, mode):
        self.lock = threading.Lock()
        self.d = {"state": "idle", "item": "", "message": "기다리는 중", "result": "", "seq": 0, "items": items, "mode": mode,
                  "job": 0, "done": {}, "waiting": False, "feeding": False, "undo": None, "tables": "", "turned": False}

    def set(self, **kw) -> None:
        with self.lock:
            self.d.update(kw)
            self.d["seq"] += 1

    def get(self) -> dict:
        with self.lock:
            return dict(self.d)


def where(arm, links) -> dict:
    """손끝이 지금 어디 있고 어디로 가는지 (m). 팔에 묻지 않고 마지막으로 받은 값만 쓴다 (두산 함수는 다른 스레드에서 부르면 안 된다)."""
    if isinstance(arm, MockJointArm):
        now = arm.joints()
    else:
        last = arm._last
        if last is None or time.monotonic() - last[0] > 0.5:
            return {"tip": None, "ahead": [], "arm": [], "holding": arm.holding}
        now = last[1]
    goal = list(arm.goal)
    left = goal[int(np.abs(np.array(goal) - now).max(1).argmin()):] if goal else []
    bones = [np.round(joint_path.bones(q, links), 3).tolist() for q in [now, *left]]
    some = bones[1:-1][::max(1, len(bones) // 8)]                # 이어지는 자세는 비슷하므로 몇 개만
    front = [arm.front] if getattr(arm, "front", None) else []           # 밀고 있는 상자의 맨 앞
    return {"tip": bones[0][-1], "ahead": [b[-1] for b in bones[1:]] + front, "arm": bones[:1] + some + bones[1:][-1:], "holding": arm.holding}


class Hold:
    """들고 기다리기 시작해서 물러나도 될 때까지. 그동안 팔은 서 있다."""

    def __init__(self, status: Status, near, finished=lambda: False):
        """finished(): 먹여주기에서 다 드셨다고 했는지."""
        self.status, self.near, self.finished, self.settle, self.since = status, near, finished, 0.0, None

    def begin(self, feeding: bool = False, settle: float = 0.0) -> None:
        """settle: 이만큼 이어서 비켜 있어야 물러난다. 막 비켜나는 순간에 출발하면 바로 다시 가깝다고 멈춘다 (2026-12-27 시뮬)."""
        self.settle, self.since = settle, None
        self.status.set(waiting=True, feeding=feeding)

    def __call__(self) -> str:
        if self.near():
            self.since = None
            return "손이 가까이 있어요"
        self.since = self.since or time.monotonic()
        if time.monotonic() - self.since < self.settle:
            return "사람이 비켜나는 중이에요"
        self.status.set(waiting=False)
        return ""


class Turned:
    """시선 쪽으로 카메라를 돌려 둔 팔. 홈에서 검사하며 간 길을 적어 두고, 돌린 자세 그대로일 때만 그 길로 돌아온다."""

    def __init__(self, cfg: dict, arm):
        """cfg: act.yaml에 금지 구역을 더한 것 (zones)."""
        self.cfg, self.arm, self.path = cfg, arm, []      # path: [홈, ..., 지금 자세]. 비면 돌리지 않은 것

    @property
    def turned(self) -> bool:
        return bool(self.path)

    def forget(self) -> None:
        self.path = []

    def _moved(self) -> bool:
        return np.abs(self.arm.joints() - self.path[-1]).max() > self.cfg["loop"]["start_tol"]

    def look(self, point, watch, say) -> tuple:
        """화면 한가운데가 point에 오게 한다. (결과, 글). 갈 수 없으면 명령을 내지 않고 refused."""
        import real_trial as rt
        from bedside_robot import side_pick
        from bedside_robot.aim import Aim, CannotAim
        cfg = self.cfg
        side = load_config(config_path(ROOT, "side.yaml"))
        check = {**cfg, "side": side["side"], "body": side["body"]}       # 그리퍼·카메라 모양까지 본다. 한계는 넓히지 않는다
        if self.path and self._moved():
            self.forget()
            return "refused", "팔이 옮겨졌어요. 로봇 터미널에서 확인해 주세요"
        if not self.path and not rt.at_home(self.arm, cfg):
            return "refused", "홈 자세가 아니에요. 로봇 터미널에서 확인해 주세요"
        aim = Aim(cfg["start_joints"], np.load(config_path(ROOT, "perception.yaml").parent / "flange_to_cam.npy"),
                  load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"], cfg["limits"], cfg["limits"]["first_jump"] * 0.9)
        try:
            q = aim.joints(point)
        except CannotAim as e:
            return "refused", str(e)
        now = self.arm.joints()
        points = list(joint_path.split(now, [q], cfg["limits"]["first_jump"] * 0.9)[1:])
        why = joint_path.check(now, points, cfg["limits"]) or side_pick.guard(now, points, check)
        if why:
            return "refused", why
        say("그쪽을 볼게요")
        path = self.path or [np.asarray(cfg["start_joints"], float)]
        self.forget()                                      # 도중에 멈추면 온 길을 믿지 않는다
        why = rt.go(self.arm, cfg, points, watch)
        if why:
            return "halted", why
        self.path = [*path, *points]
        return "looked", "그쪽을 보고 있어요"

    def home(self, watch) -> str:
        """돌려 둔 것이 있으면 온 길로 홈에 돌아온다. 돌리지 않았으면 아무것도 하지 않는다. 문제면 이유."""
        if not self.path:
            return ""
        import real_trial as rt
        if self._moved():
            self.forget()
            return "카메라를 돌린 뒤 팔이 옮겨졌어요. 로봇 터미널에서 확인해 주세요"
        back = self.path[:-1][::-1]
        self.forget()
        return rt.go(self.arm, self.cfg, back, watch)


# ───────── 팔 쪽 (모의 / 실제). 둘 다 run(작업, watch, say, state, hold, note)과 undo(물건, 원래 자리, watch, say, state, note) → (결과, 글) 을 낸다 ─────────
# note(자리, 테이블): 처음 움직이기 바로 전에 부른다 (되돌리기용 기록). 되돌릴 수 없는 티슈는 부르지 않는다

def zones(cfg: dict, mode: str) -> dict:
    """환자 몸, 줄, 기기 자리(common.yaml forbidden_boxes)를 팔의 금지 구역에 더한다. 아직 재지 않았으면(null) 그대로 둔다:
    음성으로 온 전달은 robot 노드가 거부하고, 화면으로 온 것은 켤 때 사람이 확인한다."""
    more = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, f"{mode}.yaml"))["forbidden_boxes"] or []
    cfg["limits"]["forbidden_boxes"] = cfg["limits"]["forbidden_boxes"] + more
    return cfg


def undo(ft, st, goal, watch, say, state, note) -> tuple:
    if "push" in st.thing:                               # 민 것은 도로 민다
        return ft.slide(st, ft.around(goal, st.cfg["fetch"]["undo"]["near"] - st.thing["push"]["near"]), watch, say, state, note=note, done=("returned", "제자리에 돌려놓았어요"))
    try:
        return ft.put_back(st, goal, watch, say, state, note=note)
    except ft.sp.Turned as e:                            # 누워 있던 것을 세워 놓았거나 그 반대다. 원래 자세로는 돌려놓지 못한다
        return "refused", str(e)


def scan(station, labels: list, watch, exact: bool = True, looks: int = 3) -> tuple:
    """팔을 움직이지 않고 테이블의 물건을 모두 잰다. (물건들, "") 또는 (None, 이유). 물건: 되돌리기용 테이블(spot.scene_of)과 같고, 집을 만큼 잰 것에는 spot(Spot의 값)이 더 있다.
    station(이름) → (Station, "") 또는 (None, 이유). exact가 False면 처음 잰 물건 하나에만 spot이 있다 (순서만 정할 때. 훨씬 빠르다)."""
    import spot as sp
    objects, spots, why = None, {}, ""
    for label in labels:
        if objects is not None and (not exact or label not in [o["label"] for o in objects]):
            continue
        name = label
        for _ in range(looks):
            if watch():
                return None, watch()
            st, bad = station(name)
            if bad:
                why = bad
                break
            try:
                s = st.look()
            except sp.Turned as e:                       # 누워 있는 병처럼 자세가 다르다
                if not e.other:
                    why = str(e)
                    break
                name = e.other
                continue
            except sp.Unseen as e:
                why = str(e)
                break
            except (sp.NotYet, RuntimeError) as e:
                why = str(e)
                continue
            objects, spots[label], names = st.scene, asdict(s), st.all_things
            break
    if objects is None:
        return None, f"테이블을 재지 못했어요: {why}"
    return [{**o, "name": names.get(o["label"], o).get("name", o["name"]), **({"spot": spots[o["label"]]} if o["label"] in spots else {})} for o in objects], ""


def first_plug(label: str) -> bool:
    """이 물건을 건네기 전에 어댑터를 꽂아야 하는지 (top.yaml things.adapter.plug)."""
    p = load_config(config_path(ROOT, "top.yaml"))["things"]["adapter"]["plug"]
    return p["use"] and label == p["before"]


class MockBackend:
    """가짜 팔 (MockJointArm). 뽑기는 모델 대신 '갑 위로 가서 닫고 올라옴'을 흉내 내고, 건네기는 실제 give()를 그대로 쓴다.
    가짜 팔은 fast배 빨리 움직이므로 잰 속도 검사만 끈다 (실제 팔 설정은 건드리지 않는다)."""
    mode = "mock"

    def __init__(self, cfg: dict):
        self.cfg = copy.deepcopy(cfg)
        m = cfg["fetch"]["mock"]
        for s in (self.cfg["speed"], self.cfg["speed"]["low"], self.cfg["give"]):
            s["tip_max"] = 1e9
        self.cfg["loop"]["poll_s"] = 0.01
        self.arm = MockJointArm(cfg["start_joints"], fast=m["fast"])
        self.at: dict = {}                               # 물건이 지금 놓인 자리 (건넨 뒤와 되돌린 뒤에 바뀐다)
        self.plugged = False                             # 가짜 어댑터가 멀티탭에 꽂혀 있는지
        self.world = None                                # 병·컵·충전기를 집는 동안의 가짜 테이블 (fake_scene.FakeWorld)
        self.turn = Turned(self.cfg, self.arm)

    def blind(self) -> str:
        """손목 카메라가 끊겼으면 이유."""
        return ""

    def halt(self) -> None:
        """모의 팔은 드라이버를 기다리지 않는다. 작업 스레드의 감시가 멈춘다."""

    def commands(self) -> int:
        """지금까지 보낸 이동·그리퍼 명령 수 (시험용)."""
        return len(self.arm.log) + len(self.arm.grips)

    def camera_jpg(self):
        return None

    def where(self) -> dict:
        return where(self.world or self.arm, self.cfg["limits"]["links"])

    def scan(self, watch, say, labels: list, exact: bool = True) -> tuple:
        return scan(lambda name: (self._station(name, desk=True)[1], ""), labels, watch, exact)

    def _station(self, label: str, desk: bool = False) -> tuple:
        """병·컵·충전기: 만들어 낸 카메라와 테이블에서, 실제 팔과 같은 코드(fetch_thing.py)를 그대로 돌린다. desk: 다른 물건들도 함께 있는 테이블 (테이블 저장)."""
        import fake_episodes as fe
        import fake_scene as fs
        import fetch_thing as ft
        cfg, m = thing_config(label, moves=False), self.cfg["fetch"]["mock"]
        for v in (cfg["speed"], cfg["speed"]["low"], cfg["give"]):
            v["tip_max"] = 1e9
        cfg["loop"].update(settle_s=0.0, poll_s=0.01)
        for k in ("wait_s", "after_open_s"):
            cfg["give"][k] = self.cfg["give"][k]
        links, bodies, seen = cfg["limits"]["links"], [], cfg["things"][label].get("label", label)
        if label != "adapter":
            spots = m["desk"] if desk else m["things"]
            bodies += [fe.MAKE[m.get("lay", {}).get(k, k)](*(self.at.get(k) or spots[k])) for k in ([seen, *(x for x in spots if x != seen)] if desk else [seen])]
            self.world = w = fs.FakeWorld(cfg["start_joints"], links, bodies, fast=30.0 * m["fast"] / 4.0, slip=m.get("slip", ""))
        else:
            self.world = w = fs.PlugWorld(cfg["start_joints"], links, bodies, cfg["things"][label], fast=m["fast"])
        fixtures = ft.rp.plug.fixed(load_config(config_path(ROOT, "top.yaml"))["things"]["adapter"])
        if fixtures:                                     # 꽂기를 쓰면 멀티탭과 어댑터도 테이블에 있다
            bodies += fs.table_plug(fixtures, self.plugged)
        w.log, w.grips = self.arm.log, self.arm.grips
        pose = ft.rp.eye_of(links)
        st = ft.rp.Station(w, fs.FakeCamera(w, pose, w.scene), fs.FakeEyes(w, pose, w.scene), cfg, label, None, ROOT / "logs/mock", "fetch")
        return ft, st, cfg, w

    def _thing(self, label: str, watch, say, state, hold, note) -> tuple:
        if first_plug(label):
            ft, st, _, w = self._station("adapter")
            res, msg = ft.plug_in(st, watch, say, state)
            if res not in ("plugged", "already"):
                return res, msg
            self.plugged = True
        ft, st, cfg, w = self._station(label)
        m = self.cfg["fetch"]["mock"]
        say("(모의) 만들어 낸 테이블에서 찾아요")
        if "push" in st.thing:
            out = ft.slide(st, st.thing["push"]["to"], watch, say, state, note=note)
            self.at[label] = [(b := w.scene()[0]).x, b.y, b.yaw]
            return out

        def go(st) -> tuple:
            up = np.array([0, 0, (st.cfg["give"]["lift_n"] + 1) * st.cfg["give"]["up_sign"]], float)
            return ft.fetch(st, watch, say, state, waiting=lambda: hold.begin() or threading.Timer(m["lift_s"], lambda: setattr(st.arm, "push", up)).start(), clear=hold, note=note)
        out = ft.either(lambda name: (st if name == label else self._station(name)[1], ""), label, go)
        if out[0] == "handed":
            self.at[label] = m["put"][label]             # 받은 사람이 쓰고 테이블에 다시 놓았다고 친다
        return out

    def undo(self, label: str, goal, watch, say, state, note, desk: bool = False) -> tuple:
        ft, st, _, w = self._station(label, desk)
        out = undo(ft, st, goal, watch, say, state, note)
        b = w.scene()[0]
        self.at[st.label] = [b.x, b.y, b.yaw]
        return out

    def look(self, point, watch, say) -> tuple:
        self.world = None                                # 손끝 위치를 돌리는 팔에서 읽는다
        return self.turn.look(point, watch, say)

    def home(self, watch) -> str:
        self.world = None
        return self.turn.home(watch)

    def _snack(self, watch, say, state, hold) -> tuple:
        """입 자리만 지어내고(feeding.yaml mock) 나머지는 실제 팔과 같은 코드를 돌린다."""
        from types import SimpleNamespace

        from bedside_robot.feeding import path as feed
        from bedside_robot.feeding.run import Feeder
        self.world, c = None, feed.settings(ROOT, self.cfg)
        for s in (c["speed"], c["speed"]["low"]):
            s["tip_max"] = 1e9
        m, face = c["mock"], np.radians(c["mock"]["face_deg"])
        seen = SimpleNamespace(point=np.array(m["mouth"], float), facing=np.array([np.cos(face), np.sin(face), 0.0]))
        thin, self.arm.held = self.arm.held, c["snack"]["thick"]
        try:
            return Feeder(self.arm, c, lambda: seen, mock=True, bite=lambda t: t > m["bite_s"]).run(watch, say, state, hold)
        finally:
            self.arm.held = thin

    def _pour(self, watch, say) -> tuple:
        """만들어 낸 테이블(병과 컵)과 가짜 모델로, 실제 팔과 같은 붓기 코드(pour_trial.Trial)를 돌린다."""
        import pour_trial as pt
        from fake_pour_model import FakeModel
        cfg = pt.config("mock", None, True)
        st, w = pt.mock_station(cfg)
        self.world, w.fast, w.log, w.grips = w, 30.0 * self.cfg["fetch"]["mock"]["fast"] / 4.0, self.arm.log, self.arm.grips
        st.watch = _Watch(watch)
        trial = pt.Trial(st, lambda text: "", say=say, out=ROOT / "logs/mock")
        FakeModel(trial).use()
        trial.model = None                               # 실제 팔과 같게: 병까지 가기만 모델, 든 병을 옮기고 기울이는 것은 잰 자리로
        say("(모의) 병과 컵을 찾아 물을 따라요")
        return trial.once()

    def run(self, task: str, watch, say, state, hold, note=lambda spot, scene: None) -> tuple:
        if task == SNACK:
            return self._snack(watch, say, state, hold)
        if task == POUR:
            return self._pour(watch, say)
        if task != TISSUE:
            return self._thing(task, watch, say, state, hold, note)
        c, m = self.cfg, self.cfg["fetch"]["mock"]
        mover = ActRun(c, self.arm, None, None, watch)
        mover.end, mover.force0 = time.monotonic() + c["loop"]["max_s"], np.asarray(self.arm.force(), float)
        now = self.arm.joints()
        if np.abs(now - c["start_joints"]).max() > c["loop"]["start_tol"]:
            return "refused", "홈 자세가 아니에요"
        q = joint_path.reach(now, m["box"], DOWN, c["limits"]["links"])
        pts = list(joint_path.split(now, [q], c["limits"]["first_jump"] * 0.9)[1:]) if q is not None else []
        why = "갑 위에 팔이 닿지 않아요" if not pts else joint_path.check(now, pts, c["limits"])
        if why:
            return "refused", why
        say("(모의) 갑 위로 가서 티슈를 뽑아요")
        try:
            mover._move(now, pts)
            mover._stop_if()
            self.arm.close_gripper()
        except BaseException as e:
            self.arm.stop()
            if not isinstance(e, Exception):
                raise
            return "halted", str(e)
        state("handover")
        lift = lambda: hold.begin() or threading.Timer(m["lift_s"], lambda: setattr(self.arm, "push", np.array([0, 0, (c["give"]["lift_n"] + 1) * c["give"]["up_sign"]], float))).start()  # noqa: E731
        r = give(self.arm, c, watch, say, waiting=lift, clear=hold)
        self.arm.push = np.zeros(3)
        return ("handed", r.reason) if r.ok else ("gone" if r.released else "halted", f"{r.reason} (단계: {r.stage}{', 놓음' if r.released else ''})")

    def recover(self, ask, stopped) -> bool:
        """모의: 그 자리에서 바로 홈으로 되돌린다 (가짜 팔)."""
        (self.world or self.arm).stop()
        self.world = None
        self.turn.forget()
        self.arm.q, self.arm.w, self.arm.push = np.array(self.cfg["start_joints"], float), 0.1, np.zeros(3)
        self.arm.holding = False
        return True


class Found:
    """real_trial.see_box가 읽는 모양 (label, conf)."""
    def __init__(self, label, conf):
        self.label, self.conf = label, conf


class TrainedGate:
    """학습한 검출기(train_detect.py 결과 폴더)로 손목 사진에서 물건 찾기. 채점 때와 같은 predictor를 쓴다."""

    def __init__(self, run: Path, conf: float):
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "vision" / "tools"))
        from train_detect import predictor
        model = run / "model" if (run / "model/info.json").exists() else run      # 학습 결과 폴더 또는 MLflow에서 받은 폴더
        info = json.loads((model / "info.json").read_text(encoding="utf-8"))
        import torch
        self.run = predictor(info["kind"], model / info["weights"], info, "cuda" if torch.cuda.is_available() else "cpu")
        self.classes, self.conf, self.title = info["dataset"]["classes"], conf, f"{info['kind']} ({run.name})"

    def predict(self, img, conf):
        t = time.monotonic()
        out = [Found(self.classes[c], s) for c, s, _ in self.run(img) if s >= conf and 0 <= c < len(self.classes)]
        return out, (time.monotonic() - t) * 1000


class BridgedGate:
    """TrainedGate와 같은 일. rfdetr이 없는 가상환경(leash_venv)에서는 venvs/detect에서 따로 돌리고 답만 받는다 (eyes.py)."""

    def __init__(self, run: Path, conf: float):
        sys.path.insert(0, str(HERE))
        import eyes
        model = run / "model" if (run / "model/info.json").exists() else run
        self.eyes = eyes.Detr({**eyes.settings()["eyes"], "rfdetr": str(model), "rfdetr_conf": conf})
        self.conf, self.title = conf, f"{self.eyes.name}, venvs/detect"

    def predict(self, img, conf):
        t = time.monotonic()
        return [Found(s.label, s.conf) for s in self.eyes.find(img) if s.conf >= conf], (time.monotonic() - t) * 1000


def open_gate_detector(cfg: dict):
    """fetch.detector에 적힌 검출기. conf는 갑 확인 기준값."""
    d = cfg["fetch"]["detector"]
    if d["kind"] == "yoloe":
        import real_trial as rt
        det = rt.open_detector()
        det.conf = cfg["gate"]["conf"]
        return det
    run = ROOT / Path(d["run"]).expanduser() if d["run"] else None           # 상대 경로는 저장소 기준 (절대 경로는 그대로)
    if run is not None:
        sys.path.append(str(HERE.parent))
        import model_fetch
        model_fetch.ensure(run, ROOT)                                       # 없으면 MLflow에서 그 버전을 받는다
        if not run.is_dir():
            raise SystemExit(f"검출기 폴더가 없어요: {run} (MLflow에서 받거나 act.yaml fetch.detector.run을 고쳐 주세요)")
    if run is None and (ROOT / f"vision/models/objects-{d['kind']}_v1/info.json").is_file():
        run = ROOT / f"vision/models/objects-{d['kind']}_v1"                    # MLflow에서 받은 것 (vision 담당이 채점한 판)
    if run is None:
        has = lambda p: (p / "model/info.json").is_file() or (p / "info.json").is_file()  # noqa: E731
        runs = sorted((p for p in (ROOT / "vision/runs/detect").glob(f"*_{d['kind']}_*") if not p.name.endswith("_smoke") and has(p)),
                      key=lambda p: p.name.rsplit("_", 2)[-2:])
        if not runs:
            raise SystemExit(f"{d['kind']} 검출기가 없어요 (vision/models/objects-{d['kind']}_v1 또는 vision/runs/detect/). act.yaml fetch.detector.run에 폴더를 적어 주세요")
        run = runs[-1]
    here = d["kind"] != "rfdetr" or importlib.util.find_spec("rfdetr")
    det = (TrainedGate if here else BridgedGate)(run, d["conf"])
    print("갑 확인 검출기:", det.title, f"기준 {d['conf']}", flush=True)
    return det


def thing_config(label: str, moves: bool, where: str = "") -> dict:
    """병·컵·충전기의 설정 (사람에게 건네는 일이라 낮은 곳 힘 한계는 act.yaml 값). moves: 실제 팔이 움직이면 True (승인 안 된 물건은 거부). where: 자리 구역 (real, mock). 비우면 moves를 따른다."""
    import fetch_thing as ft
    act, side, top = (load_config(config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml"))
    return ft.near_people(ft.top_pick.setup(zones(act, where or ("real" if moves else "mock")), side, top, label, moves=moves), act)


class RealBackend:
    """실제 팔 (M0609 + RG2 + 손목 D435). real_trial.py의 연결·카메라·갑 확인·깊이 맞추기를 그대로 쓴다."""
    mode = "real"

    def __init__(self, cfg: dict):
        import real_trial as rt
        import rclpy
        from dsr_msgs2.srv import MoveStop
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.signals import SignalHandlerOptions
        from bedside_robot import real_arm
        from bedside_robot.act_arm import ActArm
        from bedside_robot.rg2 import Rg2
        from bedside_vla.client import PolicyClient
        self.rt, self.cfg = rt, cfg
        real = load_config(config_path(ROOT, "real.yaml"))
        self.policy = PolicyClient(cfg["model"])
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        node = rclpy.create_node("fetch_server")
        client = node.create_client(MoveStop, f"/{real['arm']['id']}/dsr_controller2/motion/move_stop")
        ex = SingleThreadedExecutor()
        ex.add_node(node)
        threading.Thread(target=ex.spin, daemon=True).start()
        dr = real_arm.connect(real["arm"])
        real_arm.check_startup(real["arm"], dr, client, node.count_services)
        self.arm = ActArm(real_arm.RealArm(real["arm"], dr, client, MoveStop.Request), Rg2(real["gripper"]), cfg["speed"])
        self.node = node
        self.arm.listen(node)                            # 잰 시각이 붙은 관절값. 없으면 속도를 두 배로 잘못 재어 헛멈춤이 난다 (real_trial.py와 같게)
        self.arm.ready()
        self.turn = Turned(cfg, self.arm)
        self.avoid, self.bumps, self.st = {}, [], None        # 물건마다 못 집은 자세, 모두가 함께 피할 부딪힌 자리, 지금 물건의 Station
        self.trial = None                                    # 지금 하는 물 따르기 (pour_trial.Trial). 병을 든 채 멈추면 온 길로 되돌아간다
        self.feeder, self.heads, self.mouth, self.view = None, None, None, None     # view: 먹여주기 화면 (feeding/view.py). feeder: 지금 하는 먹여주기. heads: 고정 카메라가 본 머리 (--human일 때만). mouth: 입 재는 함수
        self.eyes, self.grip_n, self.now = None, real["gripper"]["force_n"], cfg      # now: 지금 쓰는 설정 (물건마다 다르다. 멈춘 뒤 돌아올 때도 쓴다)
        self.cam = rt.topic_camera() or rt.Camera()      # 카메라 토픽이 켜져 있으면 직접 열 수 없다 (Device or resource busy)
        self.det = open_gate_detector(cfg)
        print(f"연결됨: 홈과 차이 {np.degrees(np.abs(self.arm.joints() - cfg['start_joints']).max()):.1f}도, 그리퍼 {self.arm.width() * 1000:.0f}mm", flush=True)

    def where(self) -> dict:
        return where(self.arm, self.cfg["limits"]["links"])

    def halt(self) -> None:
        """정지만 보낸다 (기다리지 않는다). 정지 클라이언트는 따로 도는 노드의 것이라 다른 스레드에서 불러도 된다."""
        self.arm.arm.stop()

    def blind(self) -> str:
        return "손목 카메라가 끊겼어요" if time.monotonic() - self.cam()[1] > self.cfg["fetch"]["camera_lost_s"] else ""

    def camera_jpg(self):
        import cv2
        if self.view is not None and self.view.run and self.view.jpg():      # 먹여주기 중: 얼굴 인식을 그린 사진
            return self.view.jpg()
        img, t = self.cam()
        if img is None or time.monotonic() - t > 2.0:
            return None
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()

    def _plain(self) -> None:
        """앞의 일에서 물건마다 바꾼 설정과 지나온 길을 지운다 (멈춘 뒤 돌아올 때 옛 길을 따라가지 않게)."""
        self.st, self.now, self.arm.g.g["force_n"], self.arm.speed = None, self.cfg, self.grip_n, self.cfg["speed"]
        self.feeder = self.trial = None

    def look(self, point, watch, say) -> tuple:
        self._plain()
        return self.turn.look(point, watch, say)

    def home(self, watch) -> str:
        self._plain()
        return self.turn.home(watch)

    def run(self, task: str, watch, say, state, hold, note=lambda spot, scene: None) -> tuple:
        rt = self.rt
        self.st, self.now, self.arm.g.g["force_n"], self.arm.speed = None, self.cfg, self.grip_n, self.cfg["speed"]
        self.feeder = self.trial = None
        if task == SNACK:
            return self._snack(watch, say, state, hold)
        if task == POUR:
            return self._pour(watch, say)
        if task != TISSUE:
            return self._thing(task, watch, say, state, hold, note)
        c = copy.deepcopy(self.cfg)
        if not rt.at_home(self.arm, c):
            return "refused", "홈 자세가 아니에요. 로봇 터미널에서 확인해 주세요"
        if self.arm.width() < c["gripper"]["open_min"]:
            return "refused", "그리퍼가 열려 있지 않아요. 로봇 터미널에서 확인해 주세요"
        seen = rt.see_box(self.cam, self.det, {**c["gate"], "conf": self.det.conf})
        if not seen:
            return "refused", "손목 카메라에서 티슈 갑을 찾지 못해 출발하지 않았어요"
        say("티슈 갑을 찾았어요 (확신 " + ", ".join(f"{v:.2f}" for v in seen) + ")")
        r = ActRun(c, self.arm, self.cam, self.policy, watch, say, lambda text: "", rt.box_finder(self.cam, c), rt.aimer(self.cam, c)).run()
        if not r.ok:
            return "halted", f"뽑다가 멈춤: {r.reason}"
        state("handover")
        g = give(self.arm, c, watch, say, hold.begin, clear=hold)
        return ("handed", g.reason) if g.ok else ("gone" if g.released else "halted", f"{g.reason} (단계: {g.stage}{', 놓음' if g.released else ''})")

    def _thing(self, label: str, watch, say, state, hold, note) -> tuple:
        if first_plug(label):
            st, why = self._station("adapter", say)
            res, msg = ("refused", why) if why else self.ft.plug_in(st, watch, say, state)
            if res not in ("plugged", "already"):
                return res, msg
            say(msg)
        import fetch_thing as ft

        def go(st) -> tuple:
            if "push" in st.thing:
                return ft.slide(st, st.thing["push"]["to"], watch, say, state, note=note)
            return ft.fetch(st, watch, say, state, waiting=hold.begin, clear=hold, note=note)
        return ft.either(lambda name: self._station(name, say), label, go)

    def _pour(self, watch, say) -> tuple:
        """물 따르기 (pour_trial.py --vla와 같은 코드): 병까지는 배운 모델(act.yaml smolvla_pour)이 가고, 집기·컵 옆으로 옮기기·기울이기·제자리에 두기는 잰 자리로 한다.
        든 병을 모델이 옮기게 하지 않는다: 병을 들면 손목 카메라에 컵이 안 보여 최대 23cm 틀린다 (docs/POUR.md)."""
        import fetch_thing as ft
        import pour_trial as pt
        from eyes import open_eyes, settings
        if self.cfg["smolvla_pour"].get("approved") is not True:
            return "refused", "물 따르기는 아직 승인 전이에요 (act.yaml smolvla_pour.approved)"
        if not hasattr(self.cam, "read"):
            return "refused", "카메라 토픽이 꺼져 있어요. 카메라 PC에서 CAM_FPS=30 tools/robot/camera_topic.sh를 켜고 이 프로그램을 다시 켜 주세요"
        tasks = None
        try:
            cfg = ft.near_people(pt.config("real", None, True), self.cfg)      # 천천히 (pour_trial.py와 같은 속도)
            if not self.rt.at_home(self.arm, cfg) or self.arm.width() < cfg["gripper"]["open_min"]:
                return "refused", "홈 자세가 아니거나 그리퍼가 닫혀 있어요. 로봇 터미널에서 확인해 주세요"
            tasks = pt.model(cfg)
        except (ft.top_pick.NotApproved, SystemExit) as e:                      # pt.model은 모델 서버가 없으면 SystemExit을 낸다
            return "refused", str(e)
        try:
            self.eyes = self.eyes or open_eyes(settings()["eyes"])
            self.now, self.arm.g.g["force_n"], self.arm.speed = cfg, cfg["side"]["pour"]["force_n"], cfg["speed"]
            st = ft.rp.Station(self.arm, self.cam, self.eyes, cfg, "bottle_open", None, ROOT / "logs/pour", "fetch", tasks.at("grasp"))
            st.watch = _Watch(watch)
            self.trial = pt.Trial(st, lambda text: "", say=say)
            say("병과 컵을 찾고 있어요")
            return self.trial.once()
        finally:
            tasks.close()

    def _snack(self, watch, say, state, hold) -> tuple:
        """먹여주기 (bedside_robot/feeding). 나중에 모델을 배우면 바꿀 곳은 여기 find(과자 찾기)와 Feeder(집어서 입까지)뿐이다.
        웹과 서버의 나머지(이름, 환자 카드, 승인, 멈춤)는 그대로 쓴다. 되돌리기 기록은 남기지 않는다: 과자는 사람이 받았거나 그릇에 도로 꽂혀 있다."""
        from bedside_robot.feeding import camera
        from bedside_robot.feeding import path as feed
        from bedside_robot.feeding.run import Feeder
        c = feed.settings(ROOT, self.cfg)
        if c["approved"] is not True:
            return "refused", "먹여주기는 아직 승인 전이에요 (feeding.yaml approved)"
        if not hasattr(self.cam, "read"):
            return "refused", "카메라 토픽이 꺼져 있어요. 카메라 PC에서 CAM_FPS=30 tools/robot/camera_topic.sh를 켜고 이 프로그램을 다시 켜 주세요"
        self.mouth = self.mouth or camera.measurer(ROOT, self.arm, self.cam, c["limits"]["links"])
        self.now, self.arm.g.g["force_n"], self.arm.speed = c, c["snack"]["force_n"], c["speed"]
        self.arm.g.g["close_still_s"] = c["snack"]["close_still_s"]
        find = camera.finder(ROOT, self.arm, self.cam, c["limits"]["links"], c["plate"], c["snack"])     # 깊이로 접시의 과자를 찾는다 (학습한 모델 없음)
        try:                                                 # 얼굴 인식과 과자→입 거리를 그린 사진을 /camera.jpg로 (시선 화면의 로봇 카메라 칸). 저장하지 않는다
            self.view = camera.viewer(ROOT, self.arm, self.cam, c["limits"]["links"], c["stick"], c["stop"]["gap"], getattr(self.view, "faces", None))
            self.view.start()
        except Exception as e:                               # 그림이 안 돼도 먹여주기는 한다 (그림은 팔을 멈추는 데 쓰지 않는다)
            print(f"먹여주기 화면을 켜지 못했어요: {e}", flush=True)
            self.view = None
        view = self.view

        def measure():
            m = self.mouth()
            if view:
                view.checked(m)
            return m

        def told(text: str) -> None:
            if view:
                view.say(text)
            say(text)
        if getattr(self, "follow", None) is None:            # 움직이면서 입을 재는 것. 안 되면 전처럼 6cm마다 서서 잰다
            try:
                self.follow = camera.follower(ROOT, self.arm, self.cam, c["limits"]["links"])
            except Exception as e:
                print(f"움직이며 얼굴 재기를 켜지 못했어요: {e}", flush=True)
                self.follow = None
        self.feeder = Feeder(self.arm, c, measure, self.heads, find=find, scan=True, follow=self.follow)
        try:
            return self.feeder.run(watch, told, state, hold)
        finally:
            self.arm.g.g.pop("close_still_s", None)          # 다른 물건은 real.yaml의 시간 제한 그대로
            if view:
                view.stop()

    def scan(self, watch, say, labels: list, exact: bool = True) -> tuple:
        self._plain()
        try:
            return scan(lambda name: self._station(name, say, moves=False), labels, watch, exact)
        finally:
            self._plain()

    def undo(self, label: str, goal, watch, say, state, note, desk: bool = False) -> tuple:
        self.now, self.arm.g.g["force_n"], self.arm.speed = self.cfg, self.grip_n, self.cfg["speed"]
        st, why = self._station(label, say)
        return ("refused", why) if why else undo(self.ft, st, goal, watch, say, state, note)

    def _station(self, label: str, say, moves: bool = True) -> tuple:
        """(Station, "") 또는 (None, 출발하지 않는 이유). moves=False: 홈에서 재기만 한다. 움직이지 않으므로 승인 전인 물건도 잰다."""
        import fetch_thing as ft
        self.ft = ft
        from bedside_vla.client import PolicyClient, PolicyError, model_for
        from eyes import open_eyes, settings
        try:
            cfg = thing_config(label, moves=moves, where="real")
        except (KeyError, ft.top_pick.NotApproved) as e:
            return None, str(e.args[0])
        if not hasattr(self.cam, "read"):                 # 직접 연 카메라는 찍힌 시각과 깊이를 함께 주지 않는다
            return None, "카메라 토픽이 꺼져 있어요. 카메라 PC에서 CAM_FPS=30 tools/robot/camera_topic.sh를 켜고 이 프로그램을 다시 켜 주세요"
        if not self.rt.at_home(self.arm, cfg) or self.arm.width() < cfg["gripper"]["open_min"]:
            return None, "홈 자세가 아니거나 그리퍼가 닫혀 있어요. 로봇 터미널에서 확인해 주세요"
        policy = None
        if moves and label in cfg["smolvla"]["knows"]:             # 배운 물건이면 가까이까지 모델이 간다. 아니면 규칙이 간다
            try:
                policy = PolicyClient(model_for(cfg, label, cfg["things"][label]["task"]))
            except PolicyError as e:
                return None, f"모델 서버를 쓸 수 없어요: {e}"
        self.eyes = self.eyes or open_eyes(settings()["eyes"])
        self.now, self.arm.g.g["force_n"], self.arm.speed = cfg, cfg["things"][label]["force_n"], cfg["speed"]
        if moves:
            say(f"{cfg['things'][label]['name']}: {'모델이 가까이까지 가요' if policy else '재어서 가요'}")
        st = ft.rp.Station(self.arm, self.cam, self.eyes, cfg, label, None, ROOT / "logs/fetch", "fetch", policy)
        st.avoid = self.avoid.setdefault(label, st.avoid)          # 전에 못 집은 자세와 부딪힌 자리. 프로그램을 끄면 잊는다
        st.avoid.bumps, self.st = self.bumps, st
        return st, ""

    def recover(self, ask, stopped) -> bool:
        """멈춘 뒤: 사람이 확인하고, 원하면 그리퍼를 열고 홈으로 간다. 홈이 아니면 받지 않는다.
        stopped(): 홈으로 가는 중에 멈출 이유 (중지 버튼, Ctrl+C). 일하는 스레드에서 불리므로 real_trial.Watch(신호 처리)는 쓰지 않는다."""
        self.turn.forget()
        if self.feeder and self.feeder.done:             # 과자는 여기서 놓지 않는다: 쥐었던 자리(그릇)까지 온 길로 돌아가 놓는다
            return self.feeder.recover(ask, _Watch(stopped))
        if self.trial and self.trial.run and self.trial.run.held and not self.trial.run.lost:
            # 물이 든 병을 쥐고 있다: 그 자리에서 그리퍼를 열지 않는다. 온 길로 되돌아가 병을 제자리에 두고 홈으로
            if not ask("병을 든 채 멈춰 있습니다. 비상정지 옆에 있고 로봇 근처에 아무도 없습니까? 온 길로 되돌아가 병을 제자리에 놓고 홈으로 갑니다"):
                return False
            self.trial.st.watch.stopped = stopped
            why = self.trial.back()
            if why:
                print("병을 제자리에 두지 못함:", why, "— 로봇은 그 자리에 있습니다. 병을 손으로 받친 뒤에만 그리퍼를 여세요", flush=True)
                self.trial = None                        # 다음부터는 사람이 병을 치운 뒤 아래의 보통 순서로
                return False
            self.trial = None
        if self.arm.width() < self.cfg["gripper"]["open_min"] and ask("그리퍼를 열까요? (벌어질 자리에 손이 없을 때만)"):
            self.arm.open_gripper()
        if not self.rt.at_home(self.arm, self.cfg):
            if not ask("비상정지 옆에 있고 로봇 근처에 아무도 없습니까? 홈으로 갑니다"):
                return False
            why = self._home(_Watch(stopped))
            if why:
                print("홈으로 가지 못함:", why, "— 로봇은 그 자리에 있습니다. 더 움직이지 말고 알려 주세요")
                return False
        if self.bumps and not ask("로봇이 부딪힌 것이 아직 그 자리에 있나요? 그러면 다음부터 그 자리를 피해 갑니다 (치웠거나 아무것도 없었으면 n)"):
            self.bumps.clear()
        return self.rt.at_home(self.arm, self.cfg) and self.arm.width() >= self.cfg["gripper"]["open_min"]

    def _home(self, watch) -> str:
        """멈춘 자리에서 홈으로. 옆으로 잡던 중이면 손이 누워 있어 옆 잡기의 돌아오는 길을 쓴다. 문제면 이유."""
        slow = {**self.now, "speed": self.rt.pick_speed(self.now["speed"], True)}      # 서 있다가 다시 출발하며 43.3N이 튀어 멈췄다 (실물 2026-12-27). 한계는 그대로 두고 천천히 간다
        came = self.st.came if self.st else None
        if came:                                         # 방금 지나온 길을 거꾸로 가는 것이 먼저다
            from bedside_robot import side_pick
            self.st.came = None
            why = side_pick.retrace(self.arm, slow, came, watch)
            if why or self.rt.at_home(self.arm, self.cfg):
                return why or ""
        if top_down(self.arm.joints(), self.cfg):
            return self.rt.go_home(self.arm, slow, watch)
        if "things" not in slow:                         # 다시 켜서 무엇을 잡던 중인지 모른다 (실물 2026-12-27: "여기서는 위로 올라갈 수 없어요")
            slow = lying_config(self.arm.joints(), self.cfg)
            slow["speed"] = self.rt.pick_speed(slow["speed"], True)
        from bedside_robot import side_give, side_pick
        now = self.arm.joints()
        cfg, legs = side_pick.widen(slow, now), "낮은 곳"
        g = cfg["side"]["give"]
        if joint_path.pose(now, cfg["limits"]["links"])[0][2] >= min(cfg["side"]["split_z"], g["xyz"][2] - g["below"]):      # 건네주던 높이면 손가락 사이에 물건과 받는 손이 있을 수 있다. 건네준 뒤처럼 곧게 물러난 다음 돌아간다
            legs = side_give.Sideways().home(now, cfg)
        if isinstance(legs, str):
            legs = side_pick.way_home(now, cfg)
        for leg in [] if isinstance(legs, str) else legs:
            why = self.rt.go(self.arm, cfg, leg, watch)
            if why:
                return why
        return legs if isinstance(legs, str) else ""


def lying_config(q, act: dict) -> dict:
    """손이 누워 있는데 무엇을 잡던 중인지 모를 때 돌아올 설정: 옆으로 잡는 물건(병, 컵) 가운데 손 기울기가 가장 가까운 것."""
    tilt = math.pi / 2 - joint_path.pose(q, act["limits"]["links"])[1]             # 수평에서 아래로
    return min((thing_config(label, moves=True) for label in ("bottle", "cup")), key=lambda c: min(abs(t - tilt) for t in c["side"]["tilt"]))


def top_down(q, act: dict) -> bool:
    """그리퍼가 아래를 보고 있는지 (act.yaml의 높은 곳 기울기 안)."""
    return joint_path.pose(q, act["limits"]["links"])[1] <= act["limits"]["high"]["tilt"]


class _Watch:
    """real_trial.go_home이 쓰는 감시 모양 (with 문, why, 부르면 이유). 신호 처리기를 바꾸지 않는다."""
    why = ""

    def __init__(self, stopped):
        self.stopped = stopped

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def __call__(self) -> str:
        return self.why or self.stopped()


# ───────── 일 하나를 맡아 하는 곳 ─────────

PRESSED = "중지 버튼을 눌렀어요"
DONE = ("handed", "returned", "already", "looked", "saved", "restored")      # 끝까지 된 결과


class FetchService:
    def __init__(self, cfg: dict, backend, human=None, ask=None, log_dir: Path | None = None, gate=None):
        """gate: 환자 카드 검사 (card_gate.py). 없으면 robot 노드가 보낸 것만 받는다."""
        self.cfg, self.backend, self.human = cfg, backend, human or HumanGuard()
        self.items = cfg["fetch"]["items"]
        self.status = Status(sorted(k for k in self.items if not k.isascii()), backend.mode)
        self.done_ev = threading.Event()                 # 먹여주기에서 다 드셨다고 함
        self.stop_ev, self.last_poll, self.lock = threading.Event(), time.monotonic(), threading.Lock()
        self.ask = ask or (lambda text: input(text + " (Enter = 예, n = 아니오) ").strip().lower() not in ("n", "no", "아니오"))
        self.log_dir, self.thread = log_dir, None
        u, self.scene = cfg["fetch"]["undo"], load_config(config_path(ROOT, "common.yaml"))["scene"]
        self.tmp = None if log_dir else tempfile.TemporaryDirectory()          # 기록할 곳을 안 정했으면(시험) 끝날 때 지운다
        self.past = Episodes(Path(log_dir or self.tmp.name) / backend.mode, u["max_age_s"], u["most"], rel=lambda things: graph.relations(graph.from_saved(things), self.scene))       # 모의에서 한 일을 실제 팔이 되돌리지 않게 따로 둔다
        self.tables = tables.Tables(self.past.dir)              # 저장한 테이블 (모의와 실제를 따로)
        self._tell_undo()
        self._tell_tables()
        self.gate, self.giving = gate, ""                # giving: 화면이 시켜 환자에게 가져다주는 중인 물건
        self.stopped_at = 0.0                            # 마지막으로 중지를 받은 때
        self.stop_why = PRESSED                          # 그 이유
        self.who, self.near = "", False                  # 일을 맡긴 쪽, 그쪽이 본 '손이 가까이 있음'

    def poll(self, who: str = "", near: bool = False, where: bool = False) -> dict:
        if who == self.who:
            self.last_poll, self.near = time.monotonic(), near
        return {**self.status.get(), **({**self.backend.where(), "thick": self.cfg["limits"]["arm_radius"]} if where else {})}

    def watch(self) -> str:
        """멈춰야 할 이유. 정지 명령 > 화면 끊김 > 환자 카드 > 카메라 > 사람 감시."""
        if self.stop_ev.is_set():
            return self.stop_why
        if time.monotonic() - self.last_poll > self.cfg["fetch"]["link_timeout_s"]:
            return "화면과 연결이 끊겼어요"
        if self.giving:
            why = self.gate.changed(self.giving)
            if why:
                return why
        if self.status.get()["state"] == "working":      # 건네는 중에는 손목 카메라를 쓰지 않는다. 환자 앞에 물건을 든 채 서지 않게 그때는 보지 않는다
            why = self.backend.blind()
            if why:
                return why
        return self.human(self.status.get()["waiting"])

    def _stopped(self) -> str:
        return self.stop_why if self.stop_ev.is_set() else ""

    def fetch(self, item: str, who: str = "") -> tuple:
        """(HTTP 코드, 몸). 202일 때만 일을 시작한다. 그 밖에는 명령을 하나도 내지 않는다."""
        asked, name = time.monotonic(), str(item or "").strip()
        task = self.items.get(name) or self.items.get(name.replace(" ", ""))
        with self.lock:
            st = self.status.get()["state"]
            if st != "idle":
                return 409, {"ok": False, "error": "로봇이 기다리는 상태가 아니에요" + (" (직원 확인이 필요해요)" if st in ("stopped", "error") else "")}
            if not task:
                return 400, {"ok": False, "error": f"'{name}'은(는) 아직 가져올 수 없어요 (배운 모델이 없어요)"}
            why = reachable(self.cfg) if task == TISSUE else ""      # 다른 물건은 잡을 자세를 잰 뒤에 본다 (fetch_thing.py)
            if why:
                return 400, {"ok": False, "error": why}
            why = "" if who == "robot" else self.gate.refuse(task) if self.gate else "환자 정보를 확인할 수 없어요"
            if not why:
                return self._begin(asked, name, who, f"{name} 가지러 가요", lambda note: self._fetch(name, task, note), "" if who == "robot" else task)
        told = bool(self.gate) and self.gate.tell(f"{name}: {why}")          # 로봇을 잡아 두지 않게 lock 밖에서
        return 403, {"ok": False, "error": why + (". 간호사에게 알렸어요" if told else ". 직원을 불러 주세요")}

    def undo(self, i: str = "", who: str = "") -> tuple:
        """마지막으로 건넨 것을 원래 자리로. i: 물어볼 때의 id. 그 사이 다른 일을 했으면 거부한다. (HTTP 코드, 몸)."""
        asked = time.monotonic()
        with self.lock:
            st, e = self.status.get()["state"], self.past.last()
            if st != "idle":
                return 409, {"ok": False, "error": "로봇이 기다리는 상태가 아니에요" + (" (직원 확인이 필요해요)" if st in ("stopped", "error") else "")}
            if not e:
                return 400, {"ok": False, "error": "되돌릴 것이 없어요"}
            if i and i != e["id"]:
                return 409, {"ok": False, "error": "그 사이 다른 일을 했어요. 다시 말씀해 주세요"}
            return self._begin(asked, e["name"], who, f"{josa(e['name'], '을를')} 원래 자리로 돌려놓을게요", lambda note: self._undo(e, note))

    def save_table(self, name: str = "", who: str = "") -> tuple:
        """지금 테이블을 저장한다. (HTTP 코드, 몸)."""
        return self._turning(who, "테이블을 볼게요", lambda: self._save_table(str(name or "")), "테이블 저장")

    def restore(self, i: str, who: str = "") -> tuple:
        """저장한 테이블대로 되돌린다. (HTTP 코드, 몸)."""
        e = self.tables.get(i)
        if not e:
            return 400, {"ok": False, "error": "저장한 테이블을 찾지 못했어요"}
        return self._turning(who, "저장한 테이블대로 해 볼게요", lambda: self._restore(e), "테이블 되돌리기")

    def _save_table(self, name: str) -> tuple:
        why = self.backend.home(self.watch)
        if why:
            return "halted", why
        got, why = self.backend.scan(self.watch, self._say, self.cfg["fetch"]["table"]["labels"])
        if why:
            return "halted" if self.watch() else "refused", why
        e = self.tables.save(name, got)
        self._tell_tables()
        close = self._cup_close(got)
        return "saved", tables.say_time(e, self.tables.clock().replace(tzinfo=None)) + " 테이블로 저장했어요. " + josa(", ".join(tables.brief(e)["items"]), "이가") + " 있어요" + (f". {close}" if close else "")

    def _cup_close(self, got: list) -> str:
        """컵 옆에 다른 물건이 cup_clear보다 가까우면 떨어뜨려 달라는 말. 되돌릴 때 컵이 막히기 쉽다."""
        cup = next((o for o in got if o["label"] == "cup"), None)
        if cup is None:
            return ""
        kinds = {k: v for f in ("side.yaml", "top.yaml") for k, v in load_config(config_path(ROOT, f))["things"].items()}
        side = load_config(config_path(ROOT, "side.yaml"))["side"]
        cup_r = kinds["cup"]["widest"]                           # 컵 몸통 반지름 (입구 기준, 지나갈 때 틈)
        near = []
        for o in got:
            if o["label"] == "cup" or o["label"] not in kinds:
                continue
            d = math.hypot(o["x"] - cup["x"], o["y"] - cup["y"])
            need = cup_r + kinds[o["label"]]["half"] + side["space"] + side["spare"]     # 최소 간격: 두 반지름 + 손과 물건 틈 + 여유
            if d < need:
                near.append((d, o["name"]))
        near.sort()
        if not near:
            return ""
        names = ", ".join(dict.fromkeys(n for _, n in near))
        return f"컵 옆에 {names}이(가) 가까워요. 조금 떨어뜨려 두시면 되돌릴 때 컵이 잘 옮겨져요"

    def _restore(self, e: dict) -> tuple:
        import fetch_thing as ft
        c, near, saved = self.cfg["fetch"]["table"], self.cfg["fetch"]["undo"]["near"], e["objects"]
        kinds = {k: v for f in ("side.yaml", "top.yaml") for k, v in load_config(config_path(ROOT, f))["things"].items()}
        p, steps = c["park"], lambda a, b: np.arange(a, b + 1e-6, c["park"]["step"]).round(3).tolist()
        area, want = [(x, y) for x in steps(*p["x"]) for y in steps(*p["y"])], restore.things(saved)
        goals, whys, keep, parked, moved = {o["label"]: o.get("spot") for o in saved}, {}, set(c["by_hand"]), set(), 0
        stuck, fine, later, step = set(keep), set(), {}, None      # later: {비켜 둔 것: 그것을 기다리는 물건}. keep: 다시 옮기지 않을 것. fine: 자세히 재니 이미 제자리였던 것
        why = self.backend.home(self.watch)
        if why:
            return "halted", why
        while True:
            now, why = self.backend.scan(self.watch, self._say, c["labels"], exact=False)
            if why:                                      # 팔은 홈에 있고 빈손이다
                return ("halted", why) if self.watch() else ("missed", f"{moved}번 옮긴 뒤 테이블을 다시 재지 못했어요: {why}") if moved else ("refused", why)
            two = restore.twins(now)
            fixed = [restore.Thing(o["label"], o["name"], o["x"], o["y"], float(np.hypot(o["length"], o["width"])) / 2) for o in now if o["label"] in two]
            here = restore.things(now)
            if step is None and moved < c["most"]:
                later = {o: k for o, k in later.items() if k not in stuck}
                step = restore.next_step(want, here, c, near, stuck | set(later), area, parked, fixed)
                if step is None and later:               # 기다리던 물건은 할 만큼 했다. 비켜 둔 것을 제자리로
                    later = {}
                    step = restore.next_step(want, here, c, near, stuck, area, parked, fixed)
            if step is None:
                break
            k = step.label
            base = goals.get(k)
            if step.park:                                # 지금 놓인 높이와 방향 그대로 자리만 옮긴다
                parked.add(k)
                one, _ = self.backend.scan(self.watch, self._say, [k], exact=False)
                base = next((o.get("spot") for o in one or () if o["label"] == k), None)
            res, msg = "refused", "자리를 자세히 재지 못했어요"
            for x, y in step.spots if base else ():
                goal = Spot(**{**base, **({"x": x, "y": y} if step.park else {})})
                res, msg = self.backend.undo(ft.as_it_was(k, goal, kinds), goal, self.watch, self._say, lambda s: self.status.set(state=s), lambda spot, scene: None, desk=True)
                if step.park and res == "already":       # 비켜 둘 곳이 지금 자리와 거의 같다. 다음 곳으로
                    res = "refused"
                if res not in ("refused", "already"):    # 옮겼거나 옮기다 섰다. 그 앞의 일은 이제 되돌리지 않는다
                    self.past.cut()
                if res != "refused" or self.watch():
                    break
                self.status.set(state="working")
            if res in ("halted", "missed"):
                return res, msg
            if self.watch():
                return "halted", self.watch()
            self.status.set(state="working")
            park, step = step.park, None
            if res == "refused":
                stuck.add(k)
                whys[k] = msg
                # 막는 것이 어느 물건인지 msg의 이름으로 맞춘다. 이름이 안 맞으면 (화면 이름과 시험 이름이 다르다) 남은 후보를 차례로 해 본다.
                left = [o for o in c["clear"] if o != k and o in here and o in want and goals[o] and o not in parked | set(c["by_hand"])]
                named = [o for o in left if here[o].name in msg or any(f"가는 길에 {n}" in msg for n in c["blocker_names"].get(o, ()))]
                step = None
                if "가는 길에" in msg and not park and moved + 2 < c["most"]:
                    for o in named or left:
                        step = restore.aside(o, k, want, here, c, area, fixed, load_config(config_path(ROOT, "side.yaml"))["side"]["turn"])
                        if step:                         # 하나를 비켜 두고 다시 해 본다
                            later[o] = k
                            break
            elif res == "already":
                stuck.add(k)
                keep.add(k)
                fine.add(k)
            else:
                moved += 1
                if park:                                 # 비켜 둔 것은 나중에 제자리로 가야 한다
                    keep.discard(k)
                    stuck.discard(k)
                if k in later:                           # 길을 비웠다. 막혔던 물건을 다시
                    stuck.discard(later[k])
                if not park:                             # 하나가 치워졌으니 막혔던 것을 다시 해 본다. 제자리에 놓은 것은 다시 옮기지 않는다
                    keep.add(k)
                    stuck, whys = set(keep), {}
        left = restore.report([o for o in saved if o["label"] not in fine], now, near, whys, c["by_hand"])
        if not moved:
            return ("refused", ". ".join(left)) if left else ("already", "이미 그때와 같아요")
        return "restored", ". ".join([f"{moved}번 옮겨서 그때처럼 해 두었어요" if not left else "옮길 수 있는 것은 옮겼어요", *left])

    def look(self, point, who: str = "") -> tuple:
        """카메라를 시선이 테이블에 닿은 점으로 돌린다. 사람 감시와 시선 거름을 거치는 robot 노드만 시킬 수 있다. (HTTP 코드, 몸)."""
        try:
            point = [float(v) for v in point]
        except (TypeError, ValueError):
            point = []
        if len(point) != 3 or not np.isfinite(point).all():
            return 400, {"ok": False, "error": "볼 곳이 잘못됐어요"}
        return self._turning(who, "그쪽을 볼게요", lambda: self.backend.look(point, self.watch, self._say))

    def home(self, who: str = "") -> tuple:
        """돌려 둔 카메라를 홈으로."""
        def todo() -> tuple:
            why = self.backend.home(self.watch)
            return ("halted", why) if why else ("looked", "테이블을 보고 있어요")
        return self._turning(who, "제자리를 볼게요", todo)

    def _turning(self, who: str, message: str, todo, name: str = "바라보기") -> tuple:
        asked = time.monotonic()
        if who != "robot":
            return 403, {"ok": False, "error": "robot 노드만 시킬 수 있어요"}
        with self.lock:
            if self.status.get()["state"] != "idle":
                return 409, {"ok": False, "error": "로봇이 기다리는 상태가 아니에요"}
            return self._begin(asked, name, who, message, lambda note: (*todo(), None))

    def _begin(self, asked: float, name: str, who: str, message: str, todo, giving: str = "") -> tuple:
        """lock을 잡고 부른다. asked: 요청을 받은 때. 그 뒤에 온 중지는 지우지 않는다 (지운 다음에 본다. stop()은 반대 순서로 적는다)."""
        self.stop_ev.clear()
        self.done_ev.clear()
        if self.stopped_at >= asked:
            return 409, {"ok": False, "error": self.stop_why}
        self.last_poll, self.who, self.near, self.giving = time.monotonic(), who, False, giving
        job = self.status.get()["job"] + 1
        self.status.set(state="working", item=name, message=message, result="", job=job, waiting=False, feeding=False)
        self.thread = threading.Thread(target=self._job, args=(name, todo), daemon=True)
        self.thread.start()
        return 202, {"ok": True, "job": job}

    def _tell_undo(self) -> None:
        e = self.past.last()
        self.status.set(undo={"id": e["id"], "name": e["name"], "n": len(self.past.stack())} if e else None)

    def _tell_tables(self) -> None:
        got = self.tables.all()
        self.status.set(tables=f"{len(got)}:{got[-1]['id']}" if got else "")

    def _fetch(self, name: str, task: str, note) -> tuple:
        def first(spot, scene) -> None:
            shown = thing_config(task, moves=False)["things"][task]["name"]
            try:
                note(self.past.begin(name, task, shown, asdict(spot), scene))
            except OSError as e:                         # 저장하지 못하면 이 일은 되돌릴 수 없다. 가져다주는 것은 막지 않는다
                self._say(f"되돌리기용 기록을 남기지 못했어요 ({e})")
        why = self.backend.home(self.watch)              # 카메라를 돌려 두었으면 먼저 홈으로
        if why:
            return "halted", why, None
        res, msg = self.backend.run(task, self.watch, self._say, lambda s: self.status.set(state=s), Hold(self.status, lambda: self.near or self.human.near(), self.done_ev.is_set), first)
        if res in ("handed", "gone", "poured") and self.giving:
            self.gate.handed(self.giving)
        return res, msg, "patient" if res == "handed" else None

    def _undo(self, e: dict, note) -> tuple:
        why = self.backend.home(self.watch)
        if why:
            return "halted", why, None
        import fetch_thing as ft
        goal = Spot(**e["from"])
        saved, moved = self.past.scene(e), []
        kinds = {k: v for f in ("side.yaml", "top.yaml") for k, v in load_config(config_path(ROOT, f))["things"].items()}

        def first(spot, scene) -> None:
            note(self.past.begin(e["item"], e["label"], e["name"], asdict(spot), scene, e["id"]))
            if saved is not None:                        # 알려 주기만 한다. 갈지 말지는 지금 화면으로 따로 본다 (put_back)
                moved.extend(graph.changes(saved, scene, self.scene["moved"], e["label"]))
                if moved:
                    self._say("그 사이 " + ", ".join(moved))
        res, msg = self.backend.undo(ft.as_it_was(e["label"], goal, kinds), goal, self.watch, self._say, lambda s: self.status.set(state=s), first)
        if moved and res == "returned":
            msg += ". 그 사이 " + ", ".join(moved)
        if res == "already":                             # 움직이지 않았지만 이 일은 끝난 것으로 치고 그 앞의 일을 되돌릴 수 있게 한다
            note(self.past.begin(e["item"], e["label"], e["name"], e["from"], [], e["id"]))
        return res, msg, e["from"] if res in ("returned", "already") else None

    def finish(self) -> tuple:
        """입 앞에 서서 기다리는 중에 다 드셨다고 함. 물러나 제자리에 두고 일을 끝낸다. (HTTP 코드, 몸)."""
        if not self.status.get()["feeding"]:
            return 409, {"ok": False, "error": "먹여 드리는 중이 아니에요"}
        self.done_ev.set()
        return 202, {"ok": True}

    def stop(self, why: str = "") -> dict:
        """why: 멈춘 이유 (robot 노드가 보낸다). 비어 있으면 화면의 중지 버튼."""
        self.stop_why = why or PRESSED                   # 작업 스레드가 정지를 보는 순간 이유도 있게 먼저 적는다
        self.stopped_at = time.monotonic()
        self.stop_ev.set()
        st = self.status.get()["state"]
        if st in ("working", "handover", "returning"):
            self.status.set(state="stopping", message="멈추는 중")
        print(f"⛔ 정지: {self.stop_why}", flush=True)
        try:                                             # 작업 스레드가 드라이버 응답을 기다리고 있어도 정지는 바로 보낸다. 멈춤 확인은 작업 스레드가 한다
            self.backend.halt()
        except Exception as e:                           # noqa: BLE001 작업 스레드가 다시 보낸다
            print(f"정지를 바로 보내지 못함 ({e!r}). 작업 스레드가 보냅니다", flush=True)
        return {"ok": True, "state": self.status.get()["state"]}

    def _say(self, text: str) -> None:
        print("  " + text, flush=True)
        self.status.set(message=text)

    def _job(self, name: str, todo) -> None:
        t0, past = time.monotonic(), []
        self.trace.clear()
        try:
            res, msg, to = todo(past.append)
        except Exception as e:                           # 생각 못 한 오류도 멈춘 상태로 남긴다
            res, msg, to = "halted", f"오류: {e!r}", None
        for i in past:
            try:
                self.past.end(i, res, to)
            except OSError as e:                         # 한 일은 한 것이다. 되돌리기만 안 된다
                print(f"기록하지 못함: {e}", flush=True)
        self._tell_undo()
        stopped = self.stop_ev.is_set()
        self.status.set(turned=self.backend.turn.turned, waiting=False, feeding=False, done={"job": self.status.get()["job"], "result": res, "message": msg, "holding": bool(self.backend.where().get("holding"))})
        if res in DONE:
            self.status.set(state="idle", result=res, message=msg)
        elif res in ("refused", "missed"):               # 출발 전에 막힘(명령 없음), 또는 못 집고 빈손으로 홈에 돌아옴 (직원 알림)
            self.status.set(state="idle", result=res, message=msg)
        else:
            self.status.set(state="stopped" if stopped else "error", result="stopped" if stopped else "failed", message=msg)
        print(f"결과: {res} · {msg} ({time.monotonic() - t0:.0f}초)", flush=True)
        self._write_log(name, res, msg, time.monotonic() - t0)
        if res not in (*DONE, "refused", "missed"):
            self._recover()

    def _recover(self) -> None:
        """멈춘 뒤 다시 받을지 사람이 정한다 (모의는 바로)."""
        if self.backend.mode == "mock":
            self.backend.recover(self.ask, self._stopped)
            self.status.set(state="idle", result="recovered", message="(모의) 다시 고를 수 있어요")
            return
        while True:
            print("👉 로봇이 멈춘 자리에서 상태를 확인하세요. 원인을 알기 전에는 다시 움직이지 마세요", flush=True)
            if not self.ask("다시 받을 준비를 할까요?"):
                continue
            self.stop_ev.clear()
            t0, before = time.monotonic(), len(self.trace)
            try:
                ok = self.backend.recover(self.ask, self._stopped)
            except Exception as e:                       # 그리퍼 안전 스위치가 걸려 안 열리자 이 스레드가 죽어 서버가 멎었다 (실물 2026-12-27)
                ok = False
                print(f"준비하지 못함: {e}", flush=True)
            if self.trace[before:]:                      # 돌아가다 멈춰도 힘을 볼 수 있게 따로 남긴다
                self._write_log("홈으로", "recovered" if ok else "halted", "멈춘 뒤 홈으로", time.monotonic() - t0, self.trace[before:])
            if ok:
                self.backend.arm.holding = False         # 다시 받을 준비가 됐다는 것은 그리퍼가 비어 열려 있다는 뜻
                self.status.set(state="idle", result="recovered", message="다시 고를 수 있어요")
                return

    @property
    def trace(self) -> list:
        """구간마다 잰 힘(push, total)과 속도(tip), 그 한계(limit). 실제 팔에만 있다. 헛멈춤이 나면 이것을 보고 고친다."""
        return getattr(self.backend.arm, "trace", [])

    def _write_log(self, item, res, msg, s, trace=None) -> None:
        if not self.log_dir:
            return
        trace = self.trace if trace is None else trace
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with (self.log_dir / "fetch_server.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%F %T"), "mode": self.backend.mode, "item": item, "result": res,
                                "message": msg, "s": round(s, 1), **({"trace": trace} if trace else {})}, ensure_ascii=False) + "\n")


def make_handler(svc: FetchService, token: str):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body):
            b = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _ok(self) -> bool:
            if token and not hmac.compare_digest(self.headers.get("X-Robot-Token", ""), token):
                self._send(401, {"ok": False, "error": "토큰이 달라요"})
                return False
            return True

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            try:
                return json.loads(self.rfile.read(min(n, 4096)) or b"{}")
            except ValueError:
                return {}

        def do_GET(self):
            if not self._ok():
                return
            path, q = urlsplit(self.path).path, parse_qs(urlsplit(self.path).query)
            if path == "/state":
                return self._send(200, svc.poll(q.get("who", [""])[0], q.get("near") == ["1"], q.get("where") == ["1"]))
            if path == "/tables":
                return self._send(200, [tables.brief(e) for e in svc.tables.all()])
            if self.path == "/camera.jpg":
                jpg = svc.backend.camera_jpg()
                if jpg is None:
                    return self._send(503, {"ok": False, "error": "손목 카메라 사진 없음"})
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
                return
            self._send(404, {"ok": False})

        def do_POST(self):
            if self.path == "/stop":                     # 멈춤은 토큰이 틀려도 받는다 (멈추는 것은 언제나 안전한 쪽)
                return self._send(200, svc.stop(" ".join(unquote(self.headers.get("X-Stop-Reason", "")).split())[:60]))      # 본문은 읽지 않는다 (기다리면 정지가 늦는다)
            if not self._ok():
                return
            if self.path == "/fetch":
                b = self._body()
                code, body = svc.fetch(b.get("item"), str(b.get("who") or ""))
                return self._send(code, body)
            if self.path == "/look":
                b = self._body()
                return self._send(*svc.look(b.get("point"), str(b.get("who") or "")))
            if self.path == "/home":
                return self._send(*svc.home(str(self._body().get("who") or "")))
            if self.path == "/done":
                return self._send(*svc.finish())
            if self.path == "/table/save":
                b = self._body()
                return self._send(*svc.save_table(b.get("name"), str(b.get("who") or "")))
            if self.path == "/table/restore":
                b = self._body()
                return self._send(*svc.restore(str(b.get("id") or ""), str(b.get("who") or "")))
            if self.path == "/undo":
                b = self._body()
                return self._send(*svc.undo(str(b.get("id") or ""), str(b.get("who") or "")))
            self._send(404, {"ok": False})

        def log_message(self, *_):
            pass
    return H


def confirmed(go: bool, wait_s: float) -> bool:
    """실제 팔을 켜기 전의 확인. go: 묻지 않는다. 명령을 치는 것이 확인이고, 알린 뒤 기다렸다가 켠다 (2026-12-26 사용자 결정)."""
    if not go:
        return input("비상정지 옆에 사람이 있고, 건네줄 곳 근처에는 비상정지를 누를 수 있는 사람만 있습니까? (yes 입력) ").strip() == "yes"
    print(f"⚠ {wait_s}초 뒤 로봇 서버를 켭니다 (그만두기: Ctrl+C). 비상정지 옆에 서고 팔 근처를 비우세요. 홈이 아니면 홈으로 가고, 그리퍼가 닫혀 있으면 엽니다", flush=True)
    try:
        time.sleep(wait_s)
    except KeyboardInterrupt:
        return False
    return True


def settle(backend, ask) -> bool:
    """켤 때 홈이 아니거나 그리퍼가 닫혀 있으면, 사람에게 묻고 맞춘다. 안 맞추면 오는 요청을 모두 거절하게 된다 (2026-12-26). Ctrl+C면 멈춘다."""
    why = []
    old = {s: signal.signal(s, lambda *_: why.append("사람이 멈춤")) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        return backend.recover(ask, lambda: why[0] if why else "")
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true", help="실제 팔을 쓴다 (없으면 모의)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--root", type=Path, default=ROOT, help="환자 카드와 기록(logs/)을 둔 저장소 최상위")
    ap.add_argument("--store", choices=["file", "neo4j"], default="file", help="환자 카드를 읽는 곳")
    ap.add_argument("--patient", default="", help="neo4j의 환자. 비우면 설정값")
    ap.add_argument("--human", action="store_true", help="화면으로 온 일도 고정 카메라의 사람 감시를 받는다 (bedside_gaze/human_node.py를 먼저 켠다)")
    ap.add_argument("--go", action="store_true", help="켤 때 묻지 않는다. 몇 초 알린 뒤 켠다")
    ap.add_argument("--smolvla", action="store_true", help="받기만 한다. 티슈는 늘 SmolVLA로 뽑는다 (모델 서버 8790)")
    a = ap.parse_args()
    token = os.environ.get("ROBOT_TOKEN", "")
    if a.host not in LOOPBACK and not token:
        print("다른 PC에서 받으려면 ROBOT_TOKEN이 필요해요")
        return 2
    cfg = zones(load_config(config_path(ROOT, "act.yaml")), "real" if a.real else "mock")
    why = reachable(cfg)
    if why:
        print("시작하지 않음:", why)
        return 1
    if a.real:
        import real_trial
        cfg["model"] = real_trial.pick_model(cfg)
        print("⚠ 실제 팔을 씁니다. " + ("사람 감시가 끊기거나 사람이 가까우면 멈춥니다. 이불과 팔에 가린 손은 못 봅니다." if a.human else "사람 감시(HumanState)가 없어 사람 손을 보지 못합니다."))
        print(f"  모델 {cfg['model']['name']} v{cfg['model']['version']} (승인 전), 건네줄 곳 {[round(v * 1000) for v in cfg['give']['xyz']]}mm (★확인 전)")
        real_trial.warn_zones()
        if not confirmed(a.go, cfg["go_wait_s"]):
            print("시작하지 않음")
            return 0
        backend = RealBackend(cfg)
        if not settle(backend, (lambda text: True) if a.go else real_trial.ask):      # 멈춘 뒤 다시 받을 때는 --go여도 묻는다
            print("홈에 있지 않거나 그리퍼가 닫혀 있어 시작하지 않습니다")
            return 1
    else:
        backend = MockBackend(cfg)
    from card_gate import make_gate
    gate = make_gate(a.root, backend.mode, cfg, a.store, a.patient)
    if backend.mode == "mock" and a.store == "file" and (gate.store.card() is None or "오래" in gate.refuse("tissue")):
        from bedside_bringup.mock_setup import prepare_mock
        prepare_mock(a.root)                             # 모의 카드가 없거나 오래됐으면 새로 만든다 (실제 카드는 간호사 화면에서만)
    human = None
    if a.human:
        if not a.real:
            raise SystemExit("--human은 --real과 함께 씁니다")
        human = RosHuman(load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "real.yaml")), backend.where, cfg["limits"]["arm_radius"])
        human.listen(backend.node)
        backend.heads = human.heads
    svc = FetchService(cfg, backend, human, log_dir=a.root / "logs", gate=gate)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(svc, token))
    print(f"{'실제 팔' if a.real else '모의 (장비 안 움직임)'} · http://{a.host}:{a.port} · 물건: {', '.join(svc.status.get()['items'])}", flush=True)
    try:
        close_like_ctrl_c()
        srv.serve_forever()
    except KeyboardInterrupt:
        svc.stop("터미널에서 서버를 껐어요")
        if svc.thread:
            svc.thread.join(5)
            if a.real and svc.thread.is_alive():
                print("정지를 확인하지 못하고 끝냅니다. 로봇을 눈으로 확인하고 비상정지를 누르세요", flush=True)
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
