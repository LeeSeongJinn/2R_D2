"""시선 화면 → 로봇 서버 (fetch_server.py) 모의: 가짜 팔만 쓴다. 장비를 안 움직인다."""
import copy
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import fetch_server as fs  # noqa: E402
import pytest  # noqa: E402

CFG = fs.load_config(fs.config_path(fs.ROOT, "act.yaml"))
CFG["fetch"]["mock"].update(fast=400.0, lift_s=0.05)
CFG["give"].update(after_open_s=0.01)
CFG["loop"].update(start_wait_s=0.02)


class Gate:
    """카드가 늘 허락하는 문. 진짜 카드로는 아래 '환자 카드' 시험에서 본다."""
    def __init__(self):
        self.given = []

    def refuse(self, task):
        return ""

    changed = refuse

    def handed(self, task):
        self.given.append(task)

    def tell(self, reason):
        return False


def service(**kw):
    c = copy.deepcopy(CFG)
    for k, v in kw.items():
        c["fetch"][k] = v
    b = fs.MockBackend(c)
    return fs.FetchService(c, b, gate=Gate()), b


def b_status(b):
    return fs.Status([], b.mode)


def keep_polling(svc, until):
    """화면처럼 /state를 계속 묻는다."""
    def run():
        while not until.is_set():
            svc.poll()
            time.sleep(0.05)
    threading.Thread(target=run, daemon=True).start()


def wait_idle(svc, s=10.0):
    end = time.monotonic() + s
    while time.monotonic() < end:
        st = svc.status.get()
        if st["state"] == "idle" and st["result"]:
            return st
        time.sleep(0.02)
    raise AssertionError(f"끝나지 않음: {svc.status.get()}")


def test_unknown_item_is_refused_with_no_command():
    svc, b = service()
    code, body = svc.fetch("리모컨")
    assert code == 400 and "가져올 수 없어요" in body["error"] and b.commands() == 0
    assert svc.status.get()["state"] == "idle"


def test_tissue_is_handed_over():
    svc, b = service()
    done = threading.Event()
    keep_polling(svc, done)
    code, _ = svc.fetch("휴지")
    st = wait_idle(svc)
    done.set()
    assert code == 202 and st["result"] == "handed", st
    assert b.arm.grips == ["close", "open"] and b.commands() > 2


def test_busy_refuses_second_job():
    svc, b = service()
    done = threading.Event()
    keep_polling(svc, done)
    assert svc.fetch("휴지")[0] == 202
    assert svc.fetch("휴지")[0] == 409
    wait_idle(svc)
    done.set()


def test_stop_halts_and_does_not_open():
    svc, b = service()
    b.cfg["fetch"]["mock"]["lift_s"] = 30.0                 # 아무도 안 당김 → 들고 기다리는 중에 멈춤
    done = threading.Event()
    keep_polling(svc, done)
    svc.fetch("휴지")
    end = time.monotonic() + 10
    while svc.status.get()["state"] != "handover" and time.monotonic() < end:
        time.sleep(0.01)
    time.sleep(0.2)
    svc.stop()
    st = wait_idle(svc)
    done.set()
    assert st["result"] == "recovered" and "open" not in b.arm.grips and b.arm.stops >= 1


def test_lost_screen_stops_robot():
    svc, b = service(link_timeout_s=0.1)
    b.cfg["fetch"]["mock"]["lift_s"] = 30.0
    svc.fetch("휴지")                                       # 아무도 /state를 안 묻는다
    end = time.monotonic() + 10
    while not b.arm.stops and time.monotonic() < end:
        time.sleep(0.01)
    assert b.arm.stops >= 1 and "open" not in b.arm.grips
    wait_idle(svc)


def test_http_stop_works_without_token():
    svc, _ = service()
    h = fs.make_handler(svc, "secret")
    assert h is not None and svc.stop()["ok"]


def test_real_arm_uses_the_camera_topic_when_it_is_on():
    """2026-12-24: 카메라 토픽이 켜져 있는데 카메라를 직접 열어 'Device or resource busy'로 죽었다."""
    import inspect
    assert "rt.topic_camera() or rt.Camera()" in inspect.getsource(fs.RealBackend.__init__)


def test_rfdetr_from_another_venv_keeps_the_strict_threshold(monkeypatch, tmp_path):
    """rfdetr이 이 가상환경에 없으면 eyes.Detr로 받는다. 기준값(0.7)은 그대로다."""
    from types import SimpleNamespace as N
    import eyes
    asked = {}

    class Detr:
        name = "가짜"

        def __init__(self, c):
            asked.update(c)

        def find(self, img):
            return [N(label="tissue_box", conf=0.72), N(label="tissue_box", conf=0.69)]
    monkeypatch.setattr(eyes, "Detr", Detr)                 # 설정은 진짜 pick.yaml을 읽는다
    monkeypatch.setattr(fs.importlib.util, "find_spec", lambda name: None)
    cfg = {"fetch": {"detector": {"kind": "rfdetr", "run": str(tmp_path), "conf": 0.7}}}
    det = fs.open_gate_detector(cfg)
    assert asked["rfdetr"] == str(tmp_path) and asked["rfdetr_conf"] == det.conf == 0.7 and {"answer_s", "start_s", "rfdetr_python"} <= set(asked)
    assert [d.conf for d in det.predict(None, det.conf)[0]] == [0.72]


@pytest.mark.parametrize("item", ["물통", "컵", "충전기", "에어팟"])
def test_other_things_are_measured_picked_and_handed_over(item):
    svc, b = service()
    done = threading.Event()
    keep_polling(svc, done)
    assert svc.fetch(item)[0] == 202
    st = wait_idle(svc, 60)
    done.set()
    assert st["result"] == "handed", st
    w = b.world
    assert w.grips == ["close", "open"] and max(abs(w.joints() - CFG["start_joints"])) < 0.01
    x, y, z = b.world.bodies[0].x, b.world.bodies[0].y, b.world.bodies[0].up
    want = [0.55, -0.25] if item in ("물통", "컵") else CFG["give"]["xyz"][:2]
    assert abs(x - want[0]) < 0.01 and abs(y - want[1]) < 0.01                       # 건네줄 곳에서 놓았다


def test_two_empty_grasps_call_the_staff_and_come_home():
    svc, b = service()
    b.cfg["fetch"]["mock"]["slip"] = "empty"
    done = threading.Event()
    keep_polling(svc, done)
    svc.fetch("충전기")
    st = wait_idle(svc, 60)
    done.set()
    assert st["result"] == "missed" and "2번 시도" in st["message"] and "직원" in st["message"], st
    assert b.world.grips == ["close", "open"] * 2 and max(abs(b.world.joints() - CFG["start_joints"])) < 0.01


def test_a_thing_dropped_while_lifting_is_not_tried_again():
    """떨어진 물건이 어디 있는지 모른다: 그 자리에 서서 직원을 부른다."""
    svc, b = service()
    b.cfg["fetch"]["mock"]["slip"] = "lift"
    res, msg = b.run("charger", lambda: "", lambda t: None, lambda s: None, fs.Hold(b_status(b), lambda: False))
    assert res == "halted" and "놓쳤어요" in msg and "직원" in msg and b.world.grips == ["close"]


def test_the_low_force_limit_for_people_is_not_the_bottle_recording_one():
    """side.yaml의 40N은 근처에 사람이 없을 때만 쓰기로 했다 (2026-12-24 사용자 결정)."""
    assert fs.thing_config("bottle", moves=False)["force"]["down"] == CFG["force"]["down"] == 8.0


def test_real_arm_refuses_things_nobody_approved():
    for t in ("cup", "charger", "airpods"):
        with pytest.raises(Exception, match="승인"):
            fs.thing_config(t, moves=True)
    fs.thing_config("bottle", moves=True)


def test_real_arm_listens_to_the_joint_topic():
    """listen이 없으면 get_current_posj로 속도를 재어 헛멈춤이 난다 (2026-12-24 기록)."""
    import inspect
    assert "self.arm.listen(node)" in inspect.getsource(fs.RealBackend.__init__)


# ───────── 되돌리기 ─────────

def do(svc, start):
    done = threading.Event()
    keep_polling(svc, done)
    try:
        code, body = start()
        assert code == 202, body
        return wait_idle(svc, 40)
    finally:
        done.set()


def test_undo_one_by_one_and_tissue_is_not_on_the_list():
    svc, b = service()
    assert svc.undo()[0] == 400 and svc.status.get()["undo"] is None
    assert do(svc, lambda: svc.fetch("에어팟"))["result"] == "handed"
    assert do(svc, lambda: svc.fetch("충전기"))["result"] == "handed"
    assert do(svc, lambda: svc.fetch("휴지"))["result"] == "handed"
    u = svc.status.get()["undo"]
    assert (u["name"], u["n"]) == ("충전기", 2)
    n = b.commands()
    assert svc.undo("엉뚱한 id")[0] == 409 and b.commands() == n
    st = do(svc, lambda: svc.undo(u["id"]))
    assert st["result"] == "returned", st["message"]
    home = CFG["fetch"]["mock"]["things"]["charger"]
    assert b.at["charger"][:2] == pytest.approx(home[:2], abs=0.006)
    assert svc.status.get()["undo"]["name"] == "에어팟"
    assert do(svc, svc.undo)["result"] == "returned" and svc.status.get()["undo"] is None and svc.undo()[0] == 400


def test_stop_during_undo_keeps_it_on_the_list():
    svc, b = service()
    do(svc, lambda: svc.fetch("충전기"))
    svc.backend.run = None
    say, u = svc._say, svc.status.get()["undo"]
    svc._say = lambda s: (say(s), svc.stop() if "원래 자리로 옮겨요" in s else None)
    st = do(svc, svc.undo)
    assert st["result"] == "recovered" and svc.status.get()["done"]["result"] == "halted" and svc.status.get()["undo"] == u


def test_scene_that_cannot_be_saved_does_not_block_the_delivery(monkeypatch):
    svc, _ = service()

    def full(*a, **k):
        raise OSError("디스크가 가득 참")
    monkeypatch.setattr(svc.past, "begin", full)
    assert do(svc, lambda: svc.fetch("충전기"))["result"] == "handed" and svc.status.get()["undo"] is None


# ───────── 환자 카드 (게이트 1) ─────────

@pytest.fixture
def ward(tmp_path):
    """진짜 카드 파일을 읽는 서버."""
    import shutil

    import card_gate
    from bedside_core.store.card_book import CardBook
    shutil.copytree(fs.config_path(fs.ROOT, "mock.yaml").parent, fs.config_path(tmp_path, "mock.yaml").parent)
    svc, b = service()
    svc.gate = card_gate.make_gate(tmp_path, "mock", CFG)
    svc.gate.every_s, svc.told = 0.0, []
    svc.gate.tell = lambda reason: svc.told.append(reason) or True
    book = CardBook(tmp_path / "logs/mock/card.yaml", tmp_path / "logs/mock/history.jsonl")
    form = {"patient": "demo-01", "npo": False, "swallow": "normal", "head_up": True, "fluid_limit_ml": 300, "allergies": []}
    return svc, b, book, form


def test_every_item_of_the_server_is_known_to_the_patient_rules(ward):
    svc, _, book, form = ward
    book.save(form, "A", "")
    assert {t: svc.gate.refuse(t) for t in set(CFG["fetch"]["items"].values())} == dict.fromkeys(set(CFG["fetch"]["items"].values()), "")


def test_no_card_or_fasting_is_refused_and_the_nurse_is_told(ward):
    svc, b, book, form = ward
    assert svc.fetch("물통")[0] == 403 and b.commands() == 0
    book.save({**form, "npo": True}, "A", "")
    code, body = svc.fetch("물통")
    assert code == 403 and "금식" in body["error"] and "알렸어요" in body["error"] and "금식" in svc.told[-1]
    assert b.commands() == 0 and svc.status.get()["state"] == "idle"
    assert do(svc, lambda: svc.fetch("휴지"))["result"] == "handed"                  # 마실 것이 아니면 된다


def test_without_a_gate_only_the_robot_node_is_served():
    svc, b = service()
    svc.gate = None
    assert svc.fetch("휴지")[0] == 403 and b.commands() == 0
    done = threading.Event()
    threading.Thread(target=lambda: [svc.poll("robot") or time.sleep(0.05) for _ in iter(done.is_set, True)], daemon=True).start()
    assert svc.fetch("휴지", "robot")[0] == 202
    assert wait_idle(svc)["result"] == "handed"
    done.set()


def test_drinks_add_up_to_the_limit(ward):
    svc, _, book, form = ward
    book.save(form, "A", "")                                                        # 한도 300, 한 번에 200
    svc.gate.handed("bottle")
    svc.gate.handed("charger")
    assert "한도" in svc.gate.refuse("bottle") and svc.gate.refuse("charger") == ""


def test_fasting_set_on_the_way_stops_the_arm(ward):
    svc, b, book, form = ward
    book.save(form, "A", "")
    book.clock = lambda: fs_later()
    say = svc._say
    svc._say = lambda s: (say(s), book.save({**form, "npo": True}, "B", book.read()["updated_at"]) if "당겨" in s or "건네줄" in s else None)
    b.cfg["fetch"]["mock"]["lift_s"] = 30.0
    done = threading.Event()
    keep_polling(svc, done)
    assert svc.fetch("컵")[0] == 202
    st = wait_idle(svc, 40)
    done.set()
    assert st["result"] == "recovered" and "금식" in svc.status.get()["done"]["message"], (svc.status.get(), book.history())
    assert not (book.card_path.parent / "intakes.jsonl").exists()                    # 안 준 것은 마신 양에 넣지 않는다


def fs_later():
    from datetime import datetime, timedelta
    return datetime.now() + timedelta(seconds=2)
