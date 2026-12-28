"""실제 팔을 잇는 코드(RealBackend, ActArm, RealArm, Rg2)를 드라이버만 가짜로 바꿔 끝까지 돌린다. 실제 시간으로 움직이므로 느리다. 장비를 안 움직인다."""
import copy
import json
import sys
import threading
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_doosan as fd  # noqa: E402
import fake_episodes as fe  # noqa: E402
import fake_scene  # noqa: E402
import fetch_server as fs  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

rclpy = pytest.importorskip("rclpy")
AT = {"bottle": (0.65, -0.05, 0.4), "cup": (0.65, -0.05), "cup_lying": (0.50, 0.0, 1.9), "charger": (0.45, -0.05, 0.4), "airpods": (0.45, 0.05, 2.0), "tissue_box": (0.42, 0.03, 0.2)}
FORCE = {"bottle": 40, "cup": 10, "cup_lying": 10, "charger": 15, "airpods": 6}


class Gate:
    given = ()

    def refuse(self, task):
        return ""

    changed = refuse

    def handed(self, task):
        self.given = (*self.given, task)

    def tell(self, reason):
        return False


class Rig:
    def __init__(self, monkeypatch, tmp_path, label: str, **over):
        """over: act.yaml의 값을 바꿀 것 (예: give={"wait_s": 1})."""
        load = fs.load_config

        def approved(*paths):                                  # 실제 팔은 승인한 물건만 받는다
            c = load(*paths)
            for t in c.get("things", {}).values():
                if isinstance(t, dict) and "approved" in t:
                    t["approved"] = True
            for k, v in over.items():
                if k in c:
                    c[k].update(v)
            return c
        monkeypatch.setattr(fs, "load_config", approved)
        self.cfg = approved(fs.config_path(fs.ROOT, "act.yaml"))
        self.label, links = label, fs.thing_config(label, moves=True)["limits"]["links"]
        self.w = w = fd.World(self.cfg["start_joints"], links, [fe.MAKE[label](*AT[label])])
        self.mods = fd.driver(w)
        self.dr = self.mods["DSR_ROBOT2"]
        for k, m in self.mods.items():
            monkeypatch.setitem(sys.modules, k, m)
        self.bus = fd.Modbus(w)
        monkeypatch.setitem(sys.modules, "pymodbus", types.ModuleType("pymodbus"))
        monkeypatch.setitem(sys.modules, "pymodbus.client", types.SimpleNamespace(ModbusTcpClient=lambda ip, port: self.bus))
        import eyes
        import real_trial as rt

        import bedside_vla.client as vc
        from record_pick import eye_of
        self.cam = fd.Camera(w, eye_of(links), w.scene)
        monkeypatch.setattr(rt, "topic_camera", lambda: self.cam)
        monkeypatch.setattr(eyes, "open_eyes", lambda c: fake_scene.FakeEyes(w, eye_of(links), w.scene))
        monkeypatch.setattr(vc, "PolicyClient", lambda *a: None)
        monkeypatch.setattr(fs, "open_gate_detector", lambda c: None)
        self.stop = fd.StopClient(w)
        make = rclpy.create_node

        def node(name, **k):
            n = make(name, **k)
            n.create_client, n.count_services = lambda *a: self.stop, lambda name: 1
            return n
        monkeypatch.setattr(rclpy, "create_node", node)
        self.b = fs.RealBackend(copy.deepcopy(self.cfg))
        self.end = threading.Event()
        threading.Thread(target=self._topic, daemon=True).start()
        self.svc = fs.FetchService(self.b.cfg, self.b, gate=Gate(), ask=self._ask, log_dir=tmp_path)
        self.log = tmp_path / "fetch_server.jsonl"
        threading.Thread(target=self._screen, daemon=True).start()

    def _ask(self, q: str) -> bool:
        """로봇 터미널의 직원. 멈춘 뒤에는 시험이 끝날 때까지 답하지 않는다."""
        self.end.wait()
        raise SystemExit                                       # 시험이 끝났다. 묻는 스레드도 끝낸다

    def _topic(self) -> None:
        """관절값 토픽 (초당 100번, 잰 시각이 붙어 있다. 이름의 순서는 뒤섞여 온다)."""
        order = (3, 1, 2, 6, 5, 4)
        while not self.end.is_set():
            q, t = self.w.joints(), time.time()
            self.b.arm._heard(types.SimpleNamespace(name=[f"joint_{i}" for i in order], position=[q[i - 1] for i in order],
                                                    header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=int(t), nanosec=int(t % 1 * 1e9)))))
            time.sleep(0.01)

    def _screen(self) -> None:
        while not self.end.is_set():
            self.svc.poll()
            if self.svc.status.get()["waiting"]:
                self.w.push = np.array([0, 0, 5.0 * self.cfg["give"]["up_sign"]])
            time.sleep(0.1)

    def done(self, s: float) -> dict:
        end = time.monotonic() + s
        while time.monotonic() < end:
            d = self.svc.status.get()
            if d["state"] in ("idle", "stopped", "error") and d["result"]:
                return d
            time.sleep(0.05)
        raise AssertionError(self.svc.status.get())

    def close(self) -> None:
        self.end.set()
        self.cam.close()
        rclpy.try_shutdown()


@pytest.fixture
def rig(monkeypatch, tmp_path):
    made = []

    def make(label, **over):
        made.append(Rig(monkeypatch, tmp_path, label, **over))
        return made[-1]
    yield make
    for r in made:
        r.close()


def moving(r, low: bool = False) -> None:
    """팔이 움직이고 있을 때까지 (low면 낮은 곳으로 내려가고 있을 때까지) 기다린다."""
    end = time.monotonic() + 60
    while time.monotonic() < end:
        z = fd.joint_path.pose(r.w.joints(), r.w.links)[0][2]
        if r.w.running() and time.monotonic() - r.w.t0 > 1.0 and (not low or z < 0.30):
            return
        time.sleep(0.02)
    raise AssertionError(r.svc.status.get())


@pytest.mark.parametrize("item,label", [("물통", "bottle"), ("에어팟", "airpods"), ("컵", "cup"), ("컵", "cup_lying")])
def test_whole_delivery_through_the_real_driver_code(rig, item, label):
    r = rig(label)
    assert r.svc.fetch(item)[0] == 202
    d = r.done(240)
    assert d["result"] == "handed", d
    assert np.abs(r.w.joints() - r.cfg["start_joints"]).max() < 0.01 and r.w.w == 0.1
    assert r.bus.force[0] == FORCE[label] and not r.stop.at                       # 쥐는 힘은 물건마다 다르고, 헛멈춤이 없다
    row = json.loads(r.log.read_text(encoding="utf-8"))
    assert len(row["trace"]) == len(r.w.moves) and all(t["tip"] < t["limit"][2] and t["push"] < t["limit"][0] for t in row["trace"])


class Near:
    """갑 근처 위로만 데려가는 가짜 모델. 갑 가운데에서 3cm 빗나가고, 닫으라고 하지 않는다."""

    def __init__(self, links):
        self.links = links

    def ask(self, img, q, width):
        goal = fd.joint_path.reach(q, [0.45, 0.05, 0.385], fs.DOWN, self.links)
        n = np.arange(1, 51)[:, None]
        return q + (goal - q) * np.minimum(1.0, 0.035 * n / max(np.abs(goal - q).max(), 1e-9)), np.ones(50)


def tissue(r, rise: float):
    """갑 위로 rise(m)만큼 나온 티슈를 얹는다."""
    links, b, N = r.cfg["limits"]["links"], r.w.bodies[0], types.SimpleNamespace
    from record_pick import eye_of
    r.w.links, r.cam.pose = links, eye_of(links)                                   # 티슈는 act.yaml의 팔 길이를 쓴다
    r.w.bodies.append(fake_scene.Body("tissue", b.x, b.y, 0.9, [("box", 0.006, 0.035, 0.0, rise, (255, 255, 255))], up=0.118))
    r.b.policy, r.b.det = Near(links), N(conf=0.7, predict=lambda img, c: [[N(label="tissue_box", conf=0.9)]])
    return r.w.bodies[1]


def test_tissue_through_the_real_driver_code(rig):
    r = rig("tissue_box")
    t = tissue(r, 0.040)
    assert r.svc.fetch("휴지")[0] == 202
    d = r.done(240)
    assert d["result"] == "handed", d["message"]
    assert r.w.grips == ["close", "open"] and np.hypot(t.x - 0.45, t.y + 0.25) < 0.03 and not r.stop.at


def test_tissue_that_is_too_short_is_said_and_never_pressed(rig):
    r = rig("tissue_box")
    tissue(r, 0.015)
    r.svc.fetch("휴지")
    d = r.done(120)
    assert d["result"] == "failed" and "세워 주세요" in d["message"] and not r.w.grips
    assert min(fd.joint_path.pose(p, r.w.links)[0][2] for _, pts, _ in r.w.log for p in pts) > 0.34       # 재기 전에는 내려가지 않는다


def test_stop_reaches_the_arm_while_the_driver_is_not_answering(rig):
    """드라이버가 1.5초 동안 답하지 않아도 정지는 따로 나가 팔이 바로 선다. 그 뒤로는 움직이지 않는다."""
    r = rig("airpods")
    r.svc.fetch("에어팟")
    moving(r)
    r.dr.hang = 1.5
    time.sleep(0.1)                                                               # 작업 스레드가 그 답을 기다리기 시작한다
    t = time.monotonic()
    r.svc.stop()
    d = r.done(10)
    n = len(r.w.moves)
    assert d["state"] == "stopped" and r.w.moves[-1][1] - t < 0.4, r.w.moves[-1][1] - t
    time.sleep(1.0)
    assert len(r.w.moves) == n and r.svc.fetch("에어팟")[0] == 409


@pytest.mark.parametrize("what,word", [("camera", "카메라"), ("touch", "닿은"), ("guard", "도착하지"), ("topic", "관절값")])
def test_trouble_in_the_middle_stops_and_waits_for_the_staff(rig, what, word):
    r = rig("airpods")
    r.svc.fetch("에어팟")
    moving(r, low=what == "touch")
    t, n = time.monotonic(), len(r.w.moves)
    if what == "camera":
        r.cam.off = True
    elif what == "touch":
        r.w.push = np.array([0, 0, 12.0])
    elif what == "guard":                                                         # 로봇이 충돌을 느끼고 스스로 멈춤
        r.w.state, r.w.path = 5, None
        r.w.moves[-1][1] = t
    else:
        r.b.arm._heard = lambda m: None                                           # 토픽이 끊김
    d = r.done(10)
    assert d["state"] == "error" and word in d["message"], d["message"]
    assert len(r.w.moves) == n and r.w.moves[-1][1] - t < (1.8 if what == "camera" else 1.3)      # 끊김을 알아채는 시간까지


def test_robot_in_a_protective_stop_gets_no_command(rig):
    r = rig("airpods")
    r.w.state = 5
    r.svc.fetch("에어팟")
    d = r.done(20)
    assert "스스로 멈춘" in d["message"] and not r.w.moves and r.w.w == 0.1


class Stream:
    """RobotStream 대신: 관절 100Hz, 힘 30Hz. 출발하고 1초 동안은 힘이 비어 있다 (2026-12-24 실물에서 그랬다)."""

    def __init__(self, w):
        self.w, self.joints, self.forces, self.on = w, [], [], True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        n = 0
        while self.on:
            t, n = time.monotonic(), n + 1
            self.joints.append((t, np.degrees(self.w.joints()).tolist()))
            if n % 3 == 0 and not (self.w.running() and t - self.w.t0 < 1.0):
                self.forces.append((t, {k: [0.0] * 6 for k in ("force", "joint_torque", "ext_torque")}))
            time.sleep(0.01)

    def between(self, a, b) -> tuple:
        time.sleep(0.1)
        return tuple([r for r in list(d) if a - 0.2 <= r[0] <= b + 0.2] for d in (self.joints, self.forces))


def test_recording_with_the_real_driver_code_can_be_learned_from(rig, monkeypatch, tmp_path):
    """record_pick.py로 한 회: 잡고, 저장하고, 제자리에 놓고, 홈으로. 저장한 것이 학습용 점검을 통과하고 답(다음 관절, 그리퍼)이 맞게 나온다."""
    import cv2
    import eyes
    import record_pick as rp
    from convert import moving_rows, settings, vectors

    from bedside_vla.record import usable
    r = rig("cup")
    r.cam.dt, stream = 0.05, Stream(r.w)
    cfg = fs.thing_config("cup", moves=True)
    cfg["force"]["down"] = 40.0
    asked = []

    def wait(*a) -> str:                              # 사람처럼: 걸러진 회(시험 컴퓨터가 바빠 영상이 끊긴 것 등)는 다시 녹화한다. 세 번까지
        asked.append(a)
        return "q" if usable(tmp_path / "raw/cup") or len(asked) > 4 else ""
    monkeypatch.setattr(rp, "wait", wait)
    monkeypatch.setattr(rp, "LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a: -1)
    st = rp.Station(r.b.arm, r.cam, eyes.open_eyes({}), cfg, "cup", stream, tmp_path / "raw", "record")
    try:
        assert st.loop() == 0 and usable(tmp_path / "raw/cup") == [st.rec.last]
    finally:
        stream.on = False
    assert np.abs(r.w.joints() - r.cfg["start_joints"]).max() < 0.01 and r.w.w == 0.1 and not r.stop.at
    rows = moving_rows([json.loads(x) for x in (st.rec.last / "synced.jsonl").read_text(encoding="utf-8").splitlines()], settings())
    s, a = vectors(rows, settings())
    k = int(np.argmin(a[:, 6]))                                                   # 처음으로 닫으라고 하는 줄
    assert (a[:-1, :6] == s[1:, :6]).all() and (a[:k, 6] == 1).all() and (a[k:, 6] == 0).all()
    assert s[k, 6] == 1.0 and s[-1, 6] == pytest.approx(0.68, abs=0.01) and np.abs(np.diff(s[:, :6], axis=0)).max() < 4      # 폭 68mm로 쥠, 한 장에 4도 넘게 튀지 않음
    assert np.abs(s[k, :6] - s[k + 5, :6]).max() < 0.05                           # 닫는 동안 팔은 서 있다


def test_look_then_fetch_goes_home_through_the_real_driver_code(rig):
    r = rig("bottle")
    assert r.svc.look([0.55, -0.05, 0.001], "robot")[0] == 202
    d = r.done(60)
    assert d["result"] == "looked" and d["turned"], d
    assert np.abs(r.w.joints() - r.cfg["start_joints"]).max() > 0.01 and not r.stop.at
    r.svc.status.set(result="")
    assert r.svc.fetch("물통")[0] == 202
    d = r.done(240)
    assert d["result"] == "handed" and not d["turned"], d
    assert np.abs(r.w.joints() - r.cfg["start_joints"]).max() < 0.01 and not r.stop.at


def test_saving_a_table_never_moves_the_arm_and_needs_no_approval(rig, monkeypatch):
    """재기만 하므로 승인 전인 물건도 자리를 남긴다. 옮기는 것은 승인 전이면 거부한다."""
    r = rig("charger")
    load = fs.load_config

    def not_yet(*paths):
        c = load(*paths)
        for k in ("charger",) if "charger" in c.get("things", {}) else ():
            c["things"][k]["approved"] = False
        return c
    monkeypatch.setattr(fs, "load_config", not_yet)
    was = list(r.w.joints())
    got, why = r.b.scan(lambda: "", print, ["charger"])
    assert not why and got[0]["label"] == "charger" and got[0]["spot"]["x"] == pytest.approx(AT["charger"][0], abs=0.01)
    assert list(r.w.joints()) == was
    assert r.b.undo("charger", None, lambda: "", print, lambda s: None, lambda *a: None)[0] == "refused"
