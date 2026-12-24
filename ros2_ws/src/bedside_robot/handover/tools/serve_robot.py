"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다. 사람이 비상정지 버튼 옆에서 직접 실행한다.
시선 웹(gaze_ui)에서 환자가 고른 물건을 손목 카메라로 찾아 집고, 손에 건네준다.

  python tools/serve_robot.py                  # 이 PC의 시선 웹만 받는다 (127.0.0.1:8765)
  ROBOT_TOKEN=아무글자 python tools/serve_robot.py --host 0.0.0.0   # 다른 PC(시선 PC)에서 받는다. 토큰 필수
  python tools/serve_robot.py --pick-only      # 티슈만 뽑아 든 채 멈춘다. 위로 3N 밀면 그 자리에서 연다. 사람 쪽으로 가지 않는다 (컵은 받지 않음)
  python tools/serve_robot.py --dry-run        # 모의 로봇·모의 카메라. 장비를 안 움직인다 (웹 연결 시험용)

순서: 찾기 → 잡기 → 건네줄 곳(wrist.handover_xyz)으로 천천히 → 사람이 위로 3N 이상 들어 올리면 열기 → 홈.
환자의 "예"만으로 출발한다 (2026-12-23 사용자 결정). 시작할 때의 조작자 확인 질문은 그대로 묻는다.
컵은 환자 상태 카드(config/patient_card.yaml)를 확인한다. 카드가 없거나 오래됐거나 마시면 안 되면
움직이지 않고 간호사 호출을 남긴다. 티슈는 확인하지 않는다.
움직이는 동안 손을 보지 못한다. 멈춤: 웹의 멈춤 버튼(POST /stop), 이 터미널의 Ctrl+C, 비상정지 버튼.
움직인 뒤 멈추거나 오류가 나면 웹 요청을 더 받지 않는다. 이 터미널에서 사람이 확인하고 Enter를 눌러야 다시 받는다.

HTTP (JSON):
  GET  /state               → {"state": idle|working|handover|stopping|stopped|error, "item", "message", "seq", "items"}
  GET  /camera.jpg          → 손목 카메라 최신 사진 (저장하지 않음)
  POST /fetch {"item": "컵"} → 202 시작 / 409 바쁨·멈춘 상태 / 400 등록 안 된 물건
  POST /stop                → 언제나 받는다. 움직이는 중이면 바로 멈춘다
"""
import json
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from _common import guarded, load, parser

from leash_arm.config import resolve
from leash_arm.gates import ActionGate, TaskGate
from leash_arm.hw.checks import confirm_estop, tool_down_error_deg
from leash_arm.hw.io import ConsoleIO, yes
from leash_arm.hw.wrist import Cup, PickError, WristPicker, choose, find_target
from leash_arm.llm import MockLLM
from leash_arm.patient import PatientError, PatientGuard
from leash_arm.robot import RobotError
from leash_arm.types import Decision, Scene

LOOPBACK = ("127.0.0.1", "localhost", "::1")


class Stopped(Exception):
    """멈춤 요청 (웹 버튼 또는 Ctrl+C)."""


def make_stoppable(robot, ev: threading.Event) -> dict:
    """멈춤 요청이 오면 감시 루프(spin_once)와 출발 명령에서 Stopped를 낸다.
    이동 함수들은 예외가 나면 stop_and_wait()로 멈추고 확인한다. 멈추는 동안에는 다시 내지 않는다.
    반환: {"moved": 출발 명령을 보낸 적이 있는지} (작업마다 False로 되돌린다)"""
    st = {"stopping": 0, "moved": False}
    spin, saw, mla, home = robot.spin_once, robot.stop_and_wait, robot.movel_async, robot.move_home

    def check():
        if ev.is_set() and not st["stopping"]:
            raise Stopped("멈춤 요청")

    def spin_once(dt=0.0):
        spin(dt)
        check()

    def stop_and_wait():
        st["stopping"] += 1
        try:
            saw()
        finally:
            st["stopping"] -= 1

    def movel_async(*a, **k):
        check()
        st["moved"] = True
        return mla(*a, **k)

    def move_home(*a, **k):
        check()
        st["moved"] = True
        return home(*a, **k)

    robot.spin_once, robot.stop_and_wait, robot.movel_async, robot.move_home = spin_once, stop_and_wait, movel_async, move_home
    return st


class Status:
    def __init__(self, items):
        self._lock = threading.Lock()
        self._d = {"state": "idle", "item": None, "message": "준비됐어요", "result": None, "seq": 0, "items": items}

    def set(self, **k):
        with self._lock:
            self._d.update(k)
            self._d["seq"] += 1
            self._d["t"] = round(time.time(), 2)

    def get(self) -> dict:
        with self._lock:
            return dict(self._d)


class RobotService:
    """웹 요청 → 작업 하나씩 (로봇은 작업 스레드 하나에서만 부른다). HTTP 없이도 시험할 수 있다."""

    def __init__(self, cfg, robot, picker: WristPicker, look, log_dir=None, say=print, pick_only=False, guard=None):
        self.guard = guard or PatientGuard(cfg)          # 컵은 환자 상태 카드를 확인하고 건넨다
        self.cup_ml = float(self.guard.p["items"]["water_cup"]["ml"])   # 컵 안을 알 수 없어 마실 것 한 컵으로 센다
        self.record_failed = False                        # 마신 양을 못 남기면 그 뒤로 컵은 거부
        self.pick_only = pick_only                        # 뽑아서 든 채로 끝낸다 (건네주지 않음)
        self.cfg, self.robot, self.picker, self.look = cfg, robot, picker, look
        self.ev = threading.Event()
        self.no_wait = threading.Event()                  # 조작자가 Enter로 놓기를 골랐다 → 위로 미는 힘을 그만 기다린다
        self.mv = make_stoppable(robot, self.ev)
        w = cfg["wrist"]
        self.status = Status(sorted(w["targets"]))
        self.gate = TaskGate(cfg, MockLLM(cfg))           # 규칙만 쓴다: 인터넷 없이 되고 말이 밖으로 나가지 않는다
        self.jobs: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.log_dir, self._say, self.lines = log_dir, say, []
        picker.say = self.say

    def say(self, m):
        self.lines.append(str(m))
        self.status.set(message=str(m))
        self._say(m)

    # ── HTTP에서 부른다 ──
    def fetch(self, item) -> tuple:
        item = str(item or "").strip()
        t = find_target(item, self.cfg["wrist"]) if item else None
        if t is None:
            return 400, {"ok": False, "error": f"'{item}'은(는) 로봇에 등록되지 않은 물건이에요",
                         "items": self.status.get()["items"]}
        with self.lock:
            s = self.status.get()["state"]
            if s != "idle":
                return 409, {"ok": False, "error": "지금은 받을 수 없어요 (" + s + ")", "state": s}
            if self.pick_only and self.picker.held is not None:
                return 409, {"ok": False, "error": "이미 들고 있어요. 직원이 받을 때까지 기다려 주세요", "state": s}
            self.ev.clear()
            self.no_wait.clear()
            self.status.set(state="working", item=t[0], result=None, message=f"{t[0]} 찾는 중")
            self.jobs.put(("fetch", item))
        return 202, {"ok": True, "item": t[0]}

    def stop(self) -> tuple:
        with self.lock:
            s = self.status.get()["state"]
            if s in ("working", "handover"):
                self.ev.set()
                self.status.set(state="stopping", message="멈추는 중")
        self._say(f"⛔ 웹에서 멈춤 요청 (상태 {s})")
        return 200, {"ok": True, "state": self.status.get()["state"]}

    # ── 터미널(조작자)에서 부른다 ──
    def recover(self) -> None:
        self.ev.clear()
        self.status.set(state="working", message="조작자가 정리하는 중")
        self.jobs.put(("recover", None))

    def release(self) -> None:
        """든 티슈를 놓기만 한다 (움직이지 않음). 홈으로 가는 것은 손을 뺀 뒤 따로 확인받는다."""
        self.ev.clear()
        self.no_wait.set()
        self.status.set(state="working", message="티슈를 놓는 중")
        self.jobs.put(("release", None))

    # ── 작업 스레드 ──
    def run_forever(self, stop_flag: threading.Event) -> None:
        while not stop_flag.is_set():
            try:
                kind, arg = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            self.run_job(kind, arg)

    def run_job(self, kind, arg) -> str:
        self.lines, self.mv["moved"], t0 = [], False, time.time()
        try:
            out = self._fetch(arg) if kind == "fetch" else self._release() if kind == "release" else self._recover()
            if out == "released":                         # 손이 아직 가까이 있을 수 있다 → 사람이 확인할 때까지 멈춰 있는다
                self.status.set(state="stopped", result=out)
            else:
                self.status.set(state="idle", result=out)
        except Stopped:
            out = self._halt("stopped", "멈췄어요")
        except KeyboardInterrupt:                         # 이동 명령을 보내는 중에 누른 Ctrl+C는 이 스레드에서 난다
            self.ev.set()
            out = self._halt("stopped", "Ctrl+C로 멈췄어요")
            self._say("끝내려면 q를 누르거나 Ctrl+C를 한 번 더 누르세요")
        except PickError as e:
            out = self._halt("error", f"안 할게요: {e}")
        except RobotError as e:
            out = self._halt("error", f"로봇 오류: {e}")
        except Exception as e:                            # noqa: BLE001 — 모르는 오류도 멈춘 채로 사람에게 넘긴다
            out = self._halt("error", f"내부 오류: {type(e).__name__}: {e}")
        self._write_log(kind, arg, out, time.time() - t0)
        return out

    def _halt(self, why, msg) -> str:
        try:
            self.robot.stop_and_wait()
        except RobotError as e:
            msg += f" / {e}"
        moved = self.mv["moved"]
        self.say(msg)
        if not moved:                                     # 출발 전이면 장비 상태가 그대로라 다시 받는다
            self.status.set(state="idle", result="cancelled" if why == "stopped" else "refused")
            return "cancelled" if why == "stopped" else "refused"
        held = " 물체를 잡고 있어요." if self.picker.held is not None else ""
        self.status.set(state=why, result=why, message=msg + held + " 직원이 확인할 때까지 기다려 주세요")
        self._say("👉 로봇 주변을 확인한 뒤 이 터미널에서 Enter를 누르세요")
        return why

    def _check_patient(self, name, labels):
        """티슈가 아니면 마실 것으로 보고 확인한다. 안 되면 간호사를 부르고 PickError (움직이기 전).
        돌려주는 값: 마신 양을 남길 환자 이름 (티슈면 None)."""
        if labels == ["tissue"]:
            return None
        try:
            if self.record_failed:
                raise PatientError("섭취 기록을 남길 수 없어요")
            return self.guard.check_drink("water_cup")
        except PatientError as e:
            self.guard.call_nurse(str(e), f"웹에서 {name} 요청")
            raise PickError(f"{e}. 간호사를 부를게요") from e

    def _record_drink(self, patient, name) -> None:
        if not patient:
            return
        try:
            self.guard.fluid.add(patient, self.cup_ml, name)
        except OSError as e:
            self.record_failed = True
            self._say(f"⚠ 마신 양을 남기지 못했습니다: {e}")

    def _fetch(self, item) -> str:
        if self.picker.held is not None:
            raise PickError("이미 물체를 잡고 있어요")
        t = find_target(item, self.cfg["wrist"])
        g = self.gate.check(f"{t[0]} 가져다 줘", Scene())
        if g.decision == Decision.REFUSE:
            raise PickError("; ".join(g.reasons))
        patient = self._check_patient(t[0], t[1])
        self.robot.spin_once(0.0)                         # 멈춤 요청이 먼저 왔으면 찍기 전에 끝낸다
        cups, bad, _ = self.look(t[1])
        for b in bad:
            self._say(f"  (버림) {b}")
        cup = choose(cups, t[1], self.cfg["wrist"])
        if self.pick_only:
            return self._pick_only(t, cup)
        plan = self.picker.plan(cup)
        hp_check = self.cfg["wrist"]["handover_xyz"]      # 잡기 전에 건네줄 곳도 갈 수 있는지 미리 본다
        self.say(f"{t[0]} 가지러 가요 (x {cup.x:.0f}, y {cup.y:.0f} → 건네줄 곳 {hp_check})")
        self.robot.spin_once(0.0)
        if not self.picker.pick(cup, plan):
            self.picker.look_pose()
            self.say("잘 못 잡았어요. 다시 골라 주세요")
            return "missed"
        self.status.set(state="handover")
        hp = self.picker.handover_plan()
        self.say(f"{t[0]} 가져가는 중")
        try:
            took = self.picker.hand_over(hp)
        except BaseException:                             # 손을 연 뒤 물러나다 멈춰도 이미 드신 것으로 센다
            if self.picker.held is None:
                self._record_drink(patient, t[0])
            raise
        if took:
            self._record_drink(patient, t[0])
        self.picker.look_pose()
        self.say("다 했어요" if took else "받지 않으셔서 제자리에 돌려놨어요")
        return "handed" if took else "returned"

    def _pick_only(self, t, cup) -> str:
        """홈에서 찾음 → 바로 티슈 위로 → 다시 재기 → 뽑기 → 든 채로 멈춤 (pick_by_voice와 같은 순서)."""
        p = self.picker
        self.robot.spin_once(0.0)
        self.say(f"{t[0]} 뽑으러 가요 (x {cup.x:.0f}, y {cup.y:.0f})")
        p.approach(cup)
        cups, bad, _ = self.look(t[1])
        cup = p.closer_look(cup, cups, bad)
        plan = p.plan(cup)
        self.robot.spin_once(0.0)
        if not p.pick(cup, plan):
            p.look_pose()
            self.say("잘 못 잡았어요. 다시 골라 주세요")
            return "missed"
        self.say(f"{t[0]} 뽑았어요. 직원이 받아 드릴게요")
        self._say("👉 그리퍼 끝을 아래에서 위로 살짝 밀면 놓습니다. 안 되면 이 터미널에서 Enter를 누르세요")
        self.status.set(state="handover")
        up = p.wait_lift(self.cfg["wrist"]["nudge_wait_s"], self.no_wait.is_set)
        if up is None:
            if not self.no_wait.is_set():
                self.say("미는 힘이 없어서 들고 있어요. 직원이 놓아 드릴게요")
            return "picked"
        p.let_go(up)
        return self._released()

    def _release(self) -> str:
        if self.picker.held is not None:                  # y를 누르는 사이에 위로 밀어서 이미 놓았을 수 있다
            self.picker.put_back()
        return self._released()

    def _released(self) -> str:
        self.say("티슈를 놓았어요. 직원이 확인하는 중이에요")
        self._say("👉 티슈를 치우고 손을 뺀 뒤 Enter를 누르세요 (홈으로 갑니다)")
        return "released"

    def _recover(self) -> str:
        p, r = self.picker, self.cfg["robot"]
        if p.held is not None and p.held.name == "tissue":   # 갑 위로 되돌아가지 않고 그 자리에서 놓는다
            p.put_back()
        if p.held is not None:
            cur, g = self.robot.current_xyz(), p.grasp
            if cur[2] < r["travel_z"] - 5 and p._go([cur[0], cur[1], r["travel_z"]], self.robot.current_abc(),
                                                    self.cfg["wrist"]["vel_down"]):
                raise PickError("올라가다가 무언가에 닿아 멈췄어요")
            if p._go([g.xyz[0], g.xyz[1], r["travel_z"]], g.abc, self.cfg["wrist"]["vel_handover"]):
                raise PickError("돌아가다가 무언가에 닿아 멈췄어요")
            p.put_back()
        p.look_pose()
        self.say("정리했어요. 다시 고를 수 있어요")
        return "recovered"

    def _write_log(self, kind, arg, out, s) -> None:
        if not self.log_dir:
            return
        with open(os.path.join(self.log_dir, "serve_robot.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%F %T"), "job": kind, "item": arg, "result": out, "s": round(s, 1),
                                "lines": self.lines}, ensure_ascii=False) + "\n")


def camera_jpg(max_age_s: float = 2.0):
    """손목 카메라의 최신 사진 (leash_arm/hw/view.py가 초당 10장 갱신). 멈춘 옛 사진은 보여 주지 않는다."""
    from leash_arm.hw.view import VIEW
    try:
        return VIEW.read_bytes() if time.time() - VIEW.stat().st_mtime < max_age_s else None
    except OSError:
        return None


def make_handler(svc: RobotService, token: str):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body):
            b = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _authorized(self) -> bool:
            if token and self.headers.get("X-Robot-Token", "") != token:
                self._send(401, {"ok": False, "error": "토큰이 맞지 않아요"})
                return False
            return True

        def do_GET(self):
            if not self._authorized():
                return
            if self.path.split("?")[0] == "/state":
                return self._send(200, svc.status.get())
            if self.path.split("?")[0] == "/camera.jpg":
                jpg = camera_jpg()
                if jpg is None:
                    return self._send(503, {"ok": False, "error": "로봇 카메라 영상이 없어요"})
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                return self.wfile.write(jpg)
            self._send(404, {"ok": False})

        def do_POST(self):
            if not self._authorized():
                return
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            except ValueError:
                return self._send(400, {"ok": False, "error": "JSON이 아니에요"})
            path = self.path.split("?")[0]
            if path == "/stop":
                return self._send(*svc.stop())
            if path == "/fetch":
                return self._send(*svc.fetch(body.get("item")))
            self._send(404, {"ok": False})

        def log_message(self, fmt, *args):                # /state 폴링으로 터미널이 덮이지 않게
            pass
    return H


def start_http(svc, host, port, token):
    srv = ThreadingHTTPServer((host, port), make_handler(svc, token))
    srv.daemon_threads = True
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv


# ───────── 모의 (--dry-run) ─────────
def dry_tissue(want=None):
    time.sleep(0.5)
    ok = want == ["tissue"]
    return ([Cup("tissue", 380.0, 0.0, 160.0, 118.0, 0.0, 1.0, 145.0, 90.0)] if ok else []), [], 0.0


def dry_rig(cfg, pick_only=False):
    """모의 로봇 + 모의 카메라 + 건네줄 곳에서 2초 뒤 위로 드는 사람. 실제 시간에 맞춰 천천히 움직인다."""
    import numpy as np

    from leash_arm.robot import make_robot
    from leash_arm.world import MockWorld
    layout = [{"label": "red_cup", "pos": [380, 0, 0]}]
    world = MockWorld(cfg, layout)
    robot, grip = make_robot(cfg, world)
    cfg["mock"]["held_width_mm"] = 90
    spin, force = robot.spin_once, robot.tool_force
    arrive = {"t": None}
    hx = np.asarray(cfg["wrist"]["handover_xyz"], float)

    def slow_spin(dt=0.0):
        time.sleep(dt if dt > 0 else 0.005)
        spin(dt)

    def person(*_):
        f = force()
        at = (abs(robot.current_xyz()[2] - cfg["wrist"]["tissue"]["lift_z"]) < 2 and grip.width() < cfg["gripper"]["width_open_mm"] - 1 if pick_only
              else world.held is not None and np.linalg.norm(robot.current_xyz() - hx) < 2)
        if at and not robot.is_moving():
            arrive["t"] = arrive["t"] or robot.now()
            if robot.now() - arrive["t"] > 2.0:
                f[2] += cfg["wrist"]["handover_up_sign"] * 5.0
                world.pull_active = True                  # 열면 사람 손으로 넘어간다
        else:
            arrive["t"] = None
        return f
    robot.spin_once, robot.tool_force = slow_spin, person

    def look(want=None):
        time.sleep(1.0)
        if not world.objects:                             # 건네준 뒤에는 새 컵을 같은 자리에 놓았다고 본다
            world.objects = MockWorld(cfg, layout).objects
        out = [Cup(o.label.replace("_", " "), o.pos[0], o.pos[1], o.height, 0.0, 2 * o.footprint_r)
               for o in world.objects if o.label.replace("_", " ") in (want or [])]
        return out, [], 0.0
    return robot, grip, look


def main(argv=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--pick-only", action="store_true")
    a = ap.parse_args(argv)
    token = os.environ.get("ROBOT_TOKEN", "")
    if a.host not in LOOPBACK and not token:
        print("다른 PC에서 받으려면 ROBOT_TOKEN을 정하세요 (시선 웹에도 같은 값을 GAZE_ROBOT_TOKEN으로)")
        return 2
    cfg, io = load(a), ConsoleIO()
    if a.pick_only:                                       # 홈과 물건을 pick_by_voice와 같게 (컵은 옆에서 잡는 동작이 생길 때까지 제외)
        cfg["robot"]["home_j"] = list(cfg["wrist"]["view_j"])
        cfg["wrist"]["targets"] = {k: v for k, v in cfg["wrist"]["targets"].items() if v == ["tissue"]}
    log = resolve(cfg, cfg["logging"]["dir"])
    os.makedirs(log, exist_ok=True)
    cam = None
    if a.dry_run:
        robot, grip, look = dry_rig(cfg, a.pick_only)
        look = dry_tissue if a.pick_only else look
    else:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe"))
        from preflight import real_launches
        n = real_launches()
        if n != 1:
            print(f"STOP ❌ 실제 로봇 드라이버(mode:=real)가 {n}개 켜져 있습니다. 1개만 켜세요 (roboton과 같이 쓰면 안 됨)")
            return 1
        from leash_arm.hw.view import stop_live
        from leash_arm.hw.wrist import WristCamera
        from leash_arm.robot import make_robot
        robot, grip = make_robot(cfg)
        stop_live()                                       # 카메라만 띄운 창이 카메라를 쥐고 있으면 닫는다
        cam = WristCamera(cfg, robot.dr.get_current_tool_flange_posx, time.sleep)

        def look(want=None):
            import cv2
            r = cam.look(want)
            cv2.imwrite(os.path.join(log, "wrist_look.jpg"), cam.last)
            return r
    done, svc, worker = threading.Event(), None, None
    try:
        if not a.dry_run:
            if not confirm_estop(io):
                return 1
            robot.set_software_limits()
        picker = WristPicker(cfg, robot, grip, ActionGate(cfg), print)
        if not a.dry_run and not yes(io.ask("보는 자세(홈)로 천천히 갑니다. 그리퍼가 비어 있고 길에 아무것도 없나요? (y/n)")):
            return 1
        if a.pick_only:                                   # 기울어진 홈 → 내려가기 전에 똑바로 세우고 확인한다
            picker.via = list(cfg["wrist"]["look_j"])
        picker.look_pose()
        if not a.pick_only and tool_down_error_deg(cfg, robot.current_abc()) > cfg["checks"]["home_abc_tol_deg"]:
            print("홈 자세가 설정과 달라서 중단합니다")
            return 1
        guard = None
        if a.dry_run:                                     # 모의 실행은 실제 섭취·호출 기록에 쓰지 않는다
            guard = PatientGuard(cfg, fluid_log=os.path.join(log, "dryrun_fluid.jsonl"),
                                 nurse_log=os.path.join(log, "dryrun_nurse_calls.jsonl"))
        svc = RobotService(cfg, robot, picker, look, log, pick_only=a.pick_only, guard=guard)
        srv = start_http(svc, a.host, a.port, token)
        worker = threading.Thread(target=svc.run_forever, args=(done,), daemon=True)
        worker.start()
        print(f"\n시선 웹 요청을 기다립니다: http://{a.host}:{a.port}  (등록된 물건: {', '.join(svc.status.get()['items'])})")
        print("⚠ 환자의 '예'만으로 움직입니다. 비상정지 버튼 옆에 있으세요. 끝내기: q 또는 Ctrl+C")
        while True:
            try:
                key = io.ask("").strip().lower()
            except EOFError:                              # 터미널 입력이 닫히면 사람이 없는 것 → 끝낸다
                print("입력이 닫혀서 끝냅니다")
                break
            s = svc.status.get()
            if key == "q":
                if s["state"] in ("idle", "stopped", "error") and not (picker.held is None and picker.at_home()) \
                        and yes(io.ask("홈으로 간 뒤 끝냅니다 (들고 있는 티슈는 놓습니다). 길에 사람과 물건이 없나요? (y/n)")):
                    svc.recover()
                    while svc.status.get()["state"] == "working":
                        time.sleep(0.1)
                break
            if a.pick_only and picker.held is not None and s["state"] in ("idle", "handover", "stopped", "error"):
                if yes(io.ask("그리퍼를 열어 티슈를 놓습니다. 로봇은 움직이지 않습니다 (y/n)")):
                    svc.release()
            elif s["state"] in ("stopped", "error"):
                q = ("들고 있는 물체를 집었던 자리에 내려놓고 홈으로 천천히 갑니다" if picker.held is not None
                     else "홈으로 천천히 갑니다")
                if yes(io.ask(f"{q}. 길에 사람과 물건이 없나요? (y/n)")):
                    svc.recover()
            else:
                print(f"상태: {s['state']} / {s['message']}")
        srv.shutdown()
        return 0
    except KeyboardInterrupt:
        print("\n멈추는 중...")
        raise
    finally:
        done.set()
        if svc is not None:
            svc.ev.set()
        if worker is not None:
            worker.join(5.0)                              # 작업 스레드가 정지 명령과 멈춤 확인을 끝낼 때까지
        try:
            robot.stop_and_wait()
        except Exception as e:                            # noqa: BLE001
            print(f"정지 확인 실패: {e} — 비상정지 버튼을 누르세요")
        if cam is not None:
            cam.close()


if __name__ == "__main__":
    sys.exit(guarded(main))
