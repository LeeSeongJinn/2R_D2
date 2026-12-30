"""시선 화면 → 로봇 서버 (fetch_server.py) 모의: 가짜 팔만 쓴다. 장비를 안 움직인다."""
import copy
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import fetch_server as fs  # noqa: E402
import numpy as np
import pytest  # noqa: E402

from bedside_core.safety.path import seg_hits_box  # noqa: E402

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


def keep_polling(svc, until, *who):
    """화면처럼 /state를 계속 묻는다."""
    def run():
        while not until.is_set():
            svc.poll(*who)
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


@pytest.mark.parametrize("header,said", [
    ("%EC%9D%8C%EC%84%B1%20%EC%A0%95%EC%A7%80", "음성 정지"),          # robot 노드가 보낸 이유
    (None, "중지 버튼을 눌렀어요"),                                     # 화면의 버튼은 이유를 붙이지 않는다
    ("%ff%zz%0A%0A", ""),                                               # 이유가 깨져 있어도 정지는 된다
    ("a" * 5000, "a" * 60)])
def test_the_real_reason_of_a_stop_is_told(header, said):
    """음성 정지로 멈췄는데 "중지 버튼을 눌렀어요"라고 나왔다 (실물 2026-12-26)."""
    from http.server import ThreadingHTTPServer
    from urllib.request import Request, urlopen
    svc, b = service()
    b.cfg["fetch"]["mock"]["lift_s"] = 30.0
    http, done = ThreadingHTTPServer(("127.0.0.1", 0), fs.make_handler(svc, "secret")), threading.Event()
    threading.Thread(target=http.serve_forever, daemon=True).start()
    keep_polling(svc, done)
    try:
        assert svc.fetch("휴지")[0] == 202
        end = time.monotonic() + 10
        while svc.status.get()["state"] != "handover" and time.monotonic() < end:
            time.sleep(0.01)
        r = Request(f"http://127.0.0.1:{http.server_port}/stop", b"{}", {} if header is None else {"X-Stop-Reason": header})      # 토큰 없이
        assert urlopen(r, timeout=2).status == 200
        wait_idle(svc)
    finally:
        done.set()
        http.shutdown()
        http.server_close()
    message = svc.status.get()["done"]["message"]
    assert svc.status.get()["done"]["result"] == "halted" and b.arm.stops >= 1 and "open" not in b.arm.grips
    assert said in message and "\n" not in message and len(message) < 200, message
    assert header is None or "중지 버튼" not in message or not said, message


def test_the_reason_of_an_old_stop_is_not_told_again():
    svc, _ = service()
    svc.stop("음성 정지")
    svc.stop()
    assert svc.watch() == "중지 버튼을 눌렀어요"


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


def test_detector_folder_is_found_from_the_repo_not_the_current_folder(monkeypatch, tmp_path):
    """act.yaml의 run은 상대 경로다. 어디서 켜도 같은 폴더여야 하고, 없으면 다른 판을 쓰지 않고 멈춘다."""
    got = []
    (tmp_path / "vision/models/objects-rfdetr_v2").mkdir(parents=True)
    monkeypatch.setattr(fs, "ROOT", tmp_path)                 # tmp에는 venvs/mlflow가 없어 서버를 부르지 않는다
    monkeypatch.chdir("/")
    monkeypatch.setattr(fs.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(fs, "BridgedGate", lambda run, conf: got.append(run) or type("D", (), {"title": "가짜"})())
    cfg = {"fetch": {"detector": {"kind": "rfdetr", "run": "vision/models/objects-rfdetr_v2", "conf": 0.75}}}
    fs.open_gate_detector(cfg)
    assert got == [tmp_path / "vision/models/objects-rfdetr_v2"]
    cfg["fetch"]["detector"]["run"] = "vision/models/objects-rfdetr_v9"
    with pytest.raises(SystemExit, match="objects-rfdetr_v9"):
        fs.open_gate_detector(cfg)


@pytest.mark.parametrize("item", ["물통", "컵", "충전기"])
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
    want = {"물통": [0.55, -0.25], "컵": [0.70, -0.25]}.get(item, CFG["give"]["xyz"][:2])      # 컵은 cup_side.yaml의 자리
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


def test_cups_and_bottles_go_down_without_the_low_limit_and_the_handover_keeps_its_own():
    """컵 위에서 닿은 것 없이 10.0N이 튀어 멈췄다. 컵과 병만 8N을 없앤다 (2026-12-26 사용자 결정). 사람에게 건넬 때는 15N 그대로."""
    from bedside_robot.give import slow_cfg
    for t in ("cup", "cup_lying", "bottle", "bottle_lying"):
        c = fs.thing_config(t, moves=False)
        assert c["force"]["down"] == c["force"]["travel"] == 40.0, t
        assert max(slow_cfg(c)["force"][k] for k in ("down", "travel", "total")) <= CFG["give"]["force_n"] == 15.0
    assert fs.thing_config("charger", moves=False)["force"]["down"] == CFG["force"]["down"] == 8.0


def test_real_arm_refuses_things_nobody_approved():
    for t in ("adapter",):
        with pytest.raises(Exception, match="승인"):
            fs.thing_config(t, moves=True)
    for t in ("bottle", "bottle_lying", "cup", "cup_lying", "charger"):       # 컵은 2026-12-26, 충전기는 2026-12-29 사용자 승인
        fs.thing_config(t, moves=True)


def test_real_arm_listens_to_the_joint_topic():
    """listen이 없으면 get_current_posj로 속도를 재어 헛멈춤이 난다 (2026-12-24 기록)."""
    import inspect
    assert "self.arm.listen(node)" in inspect.getsource(fs.RealBackend.__init__)


# ───────── 되돌리기 ─────────

def do(svc, start, *who, wait=90):
    done = threading.Event()
    keep_polling(svc, done, *who)
    try:
        code, body = start()
        assert code == 202, body
        return wait_idle(svc, wait)
    finally:
        done.set()


def test_undo_one_by_one_and_tissue_is_not_on_the_list():
    svc, b = service()
    assert svc.undo()[0] == 400 and svc.status.get()["undo"] is None
    assert do(svc, lambda: svc.fetch("컵"))["result"] == "handed"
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
    assert svc.status.get()["undo"]["name"] == "컵"
    assert do(svc, svc.undo)["result"] == "returned" and svc.status.get()["undo"] is None and svc.undo()[0] == 400


def test_undo_tells_what_changed_on_the_table():
    """되돌리기 전에 저장한 장면과 지금 장면을 견준다. 알려 주기만 하고 움직임은 그대로다."""
    svc, b = service()
    do(svc, lambda: svc.fetch("충전기"))
    e = svc.past.last()
    path = svc.past.dir / e["scene"]
    d = json.loads(path.read_text(encoding="utf-8"))
    assert "relations" in d and d["objects"]
    d["objects"].append({"label": "cup", "name": "컵", "x": 0.7, "y": -0.2, "z": 0.05})
    path.write_text(json.dumps(d), encoding="utf-8")
    st = do(svc, svc.undo)
    assert st["result"] == "returned" and "그 사이 컵이 안 보여요" in st["message"]


def test_stop_during_undo_keeps_it_on_the_list():
    svc, b = service()
    do(svc, lambda: svc.fetch("충전기"))
    svc.backend.run = None
    say, u = svc._say, svc.status.get()["undo"]
    svc._say = lambda s: (say(s), svc.stop() if "원래 자리로 옮겨요" in s else None)
    st = do(svc, svc.undo)
    assert st["result"] == "recovered" and svc.status.get()["done"]["result"] == "halted" and svc.status.get()["undo"] == u


# ───────── 테이블 저장과 되돌리기 ─────────

def table_service(by_hand=()):
    return service(table={**CFG["fetch"]["table"], "by_hand": list(by_hand)})


def desk(b):
    return {k: (b.at.get(k) or v)[:2] for k, v in CFG["fetch"]["mock"]["desk"].items()}


def saved(svc, name=""):
    st = do(svc, lambda: svc.save_table(name, "robot"), "robot")
    assert st["result"] == "saved", st["message"]
    return svc.tables.all()[-1]


def test_save_table_measures_everything_without_moving():
    svc, b = table_service()
    n = b.commands()
    e = saved(svc, "아침 먹을 때")
    assert b.commands() == n and e["name"] == "아침 먹을 때" and svc.status.get()["tables"] == f"1:{e['id']}"
    got = {o["label"]: o for o in e["objects"]}
    for k, at in desk(b).items():
        assert [got[k]["spot"]["x"], got[k]["spot"]["y"]] == pytest.approx(at, abs=0.01), k
    assert "저장했어요" in svc.status.get()["message"] and svc.save_table("", "")[0] == 403 and svc.restore(e["id"], "")[0] == 403 and svc.restore("없음", "robot")[0] == 400


def test_restore_moves_only_what_changed_and_asks_people_for_the_rest():
    svc, b = table_service(by_hand=("bottle", "cup"))
    e, was = saved(svc), desk(b)
    b.at.update(charger=[0.45, -0.22, 1.2], cup=[0.55, 0.28])
    st = do(svc, lambda: svc.restore(e["id"], "robot"), "robot")
    assert st["result"] == "restored" and "컵은 제가 옮기지 않아요. 직접 옮겨 주세요" in st["message"], st["message"]
    assert desk(b)["charger"] == pytest.approx(was["charger"], abs=0.02) and desk(b)["cup"] == [0.55, 0.28] and desk(b)["bottle"] == was["bottle"]
    n = b.commands()
    st = do(svc, lambda: svc.restore(e["id"], "robot"), "robot")
    assert st["result"] == "refused" and b.commands() == n                       # 남은 것은 사람이 옮길 컵뿐이다


def test_restore_swaps_two_things():
    svc, b = table_service()
    e, was = saved(svc), desk(b)
    b.at.update(charger=[*was["cup"], 0.4], cup=[*was["charger"]])
    st = do(svc, lambda: svc.restore(e["id"], "robot"), "robot")
    assert st["result"] == "restored" and "3번 옮겨서" in st["message"], st["message"]
    for k in was:
        assert desk(b)[k] == pytest.approx(was[k], abs=0.02), k


@pytest.mark.parametrize("label, at", [("bottle", [0.56, -0.10, 0.4]), ("cup", [0.516, 0.167])])
def test_bottle_and_cup_go_back_too(label, at):
    """컵으로 가는 손은 충전기에 걸린다. 충전기를 비켜 두었다가 다시 놓는다. 그래서 컵은 1분쯤 걸린다."""
    svc, b = table_service()
    assert CFG["fetch"]["table"]["by_hand"] == []                               # 2026-12-28 사용자 승인
    e, was = saved(svc), desk(b)
    b.at[label] = at
    st = do(svc, lambda: svc.restore(e["id"], "robot"), "robot", wait=200)
    assert st["result"] == "restored" and f"{3 if label == 'cup' else 1}번 옮겨서 그때처럼 해 두었어요" in st["message"], st["message"]
    for k in was:
        assert desk(b)[k] == pytest.approx(was[k], abs=0.02), k


def test_restore_when_nothing_changed_does_not_move():
    svc, b = table_service()
    e, n = saved(svc), b.commands()
    assert do(svc, lambda: svc.restore(e["id"], "robot"), "robot")["result"] == "already" and b.commands() == n


def test_stop_during_restore_stops_there():
    svc, b = table_service()
    e = saved(svc)
    b.at.update(charger=[0.45, -0.22, 1.2], cup=[0.55, 0.28])
    say = svc._say
    svc._say = lambda s: (say(s), svc.stop() if "원래 자리로 옮겨요" in s else None)
    do(svc, lambda: svc.restore(e["id"], "robot"), "robot")
    assert svc.status.get()["done"]["result"] == "halted" and b.at["cup"][:2] == [0.55, 0.28]


def test_an_older_job_is_not_undone_after_a_restore():
    svc, b = table_service()
    e = saved(svc)
    do(svc, lambda: svc.fetch("충전기"))
    assert svc.status.get()["undo"]
    b.at["charger"] = [0.45, -0.22, 1.2]             # 다 쓰고 내려놓은 자리
    assert do(svc, lambda: svc.restore(e["id"], "robot"), "robot")["result"] == "restored" and svc.status.get()["undo"] is None


def test_stop_right_after_a_move_is_not_told_as_done():
    svc, b = table_service()
    e = saved(svc)
    b.at.update(charger=[0.45, -0.22, 1.2], cup=[0.55, 0.28])
    undo = b.undo
    b.undo = lambda *a, **k: (undo(*a, **k), svc.stop())[0]
    do(svc, lambda: svc.restore(e["id"], "robot"), "robot")
    assert svc.status.get()["done"]["result"] == "halted" and "원래" not in svc.status.get()["done"]["message"]


def fake_moves(b, result):
    """재는 것은 그대로, 옮기는 것만 정해 둔 결과로."""
    got = []
    b.undo = lambda label, goal, *a, **k: (got.append(goal), result)[1]
    return got


def test_a_thing_is_not_carried_home_again_and_again():
    svc, b = table_service()
    e = saved(svc)
    b.at.update(charger=[0.45, -0.22, 1.2])
    got = fake_moves(b, ("returned", "제자리에 돌려놓았어요"))                     # 놓았다는데 다시 재면 그대로다
    st = do(svc, lambda: svc.restore(e["id"], "robot"), "robot")
    assert len(got) == 1 and st["result"] == "restored" and "충전기는 옮기지 못했어요" in st["message"]


def test_a_dropped_thing_ends_the_restore():
    svc, b = table_service()
    e = saved(svc)
    b.at.update(charger=[0.45, -0.22, 1.2], cup=[0.55, 0.28])
    got = fake_moves(b, ("missed", "충전기를 놓쳤어요. 직원을 불러 주세요"))
    st = do(svc, lambda: svc.restore(e["id"], "robot"), "robot")
    assert len(got) == 1 and st["result"] == "missed" and "직원" in st["message"]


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
    why = {t: svc.gate.refuse(t) for t in set(CFG["fetch"]["items"].values())}
    assert why.pop("snack") in ("", "물건의 성분이 확인되지 않았어요")          # 과자는 성분을 적기 전까지(items.yaml) 거부한다. 모르는 물건은 아니다
    assert set(why.values()) == {""}


def test_no_card_or_fasting_is_refused_and_the_nurse_is_told(ward):
    svc, b, book, form = ward
    assert svc.fetch("물통")[0] == 403 and b.commands() == 0
    book.save({**form, "npo": True}, "A", "")
    code, body = svc.fetch("물통")
    assert code == 403 and "금식" in body["error"] and "알렸어요" in body["error"] and "금식" in svc.told[-1]
    assert b.commands() == 0 and svc.status.get()["state"] == "idle"
    assert do(svc, lambda: svc.fetch("휴지"))["result"] == "handed"                  # 마실 것이 아니면 된다


def test_stop_pressed_while_the_request_is_being_checked_is_not_lost():
    svc, b = service()
    ask = svc.gate.refuse
    svc.gate.refuse = lambda task: svc.stop() and "" or ask(task)        # 카드를 보는 사이에 중지를 눌렀다
    code, body = svc.fetch("휴지")
    assert code == 409 and "중지" in body["error"] and b.commands() == 0 and svc.status.get()["state"] == "idle"
    svc.gate.refuse = ask
    assert svc.fetch("휴지")[0] == 202                                    # 앞서 누른 중지는 다음 일을 막지 않는다
    svc.stop()
    svc.thread.join(20)


def test_stop_after_letting_go_still_counts_as_given():
    svc, b = service()
    done = threading.Event()
    keep_polling(svc, done)
    assert svc.fetch("휴지")[0] == 202
    end = time.monotonic() + 30
    while "open" not in b.arm.grips and time.monotonic() < end:
        time.sleep(0.002)
    svc.stop()
    svc.thread.join(20)
    done.set()
    assert svc.status.get()["done"]["result"] == "gone" and svc.gate.given == ["tissue"], svc.status.get()


def test_without_a_gate_only_the_robot_node_is_served():
    svc, b = service()
    svc.gate = None
    assert svc.fetch("휴지")[0] == 403 and b.commands() == 0
    done = threading.Event()
    keep_polling(svc, done, "robot")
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


# ───────── 게이트 2·3 ─────────

def test_zones_of_the_ward_are_added_to_the_arm(monkeypatch):
    """common.yaml에 적은 환자 몸·줄·기기 자리는 티슈와 다른 물건 모두에 쓰인다."""
    box, load = {"name": "링거 줄", "min": [0.3, 0.3, 0.0], "max": [0.32, 0.32, 1.0]}, fs.load_config
    monkeypatch.setattr(fs, "load_config", lambda *p: {**load(*p), "forbidden_boxes": [box]} if p[0].name == "common.yaml" else load(*p))
    for cfg in (fs.zones(load(fs.config_path(fs.ROOT, "act.yaml")), "real"), fs.thing_config("bottle", moves=False)):
        assert box in cfg["limits"]["forbidden_boxes"] and len(cfg["limits"]["forbidden_boxes"]) > 1


@pytest.mark.parametrize("item", ["휴지", "물통"])
def test_a_zone_across_the_way_means_no_movement_into_it(item, monkeypatch):
    """길을 막는 금지 구역이 있으면 피해 가거나 멈춘다. 팔의 어느 부분도 그 안에 들어가지 않는다."""
    svc, b = service()
    box = {"name": "링거 줄", "min": [0.25, -0.02, 0.0], "max": [0.27, 0.02, 1.0]}
    old, seen, stop = fs.thing_config, [], threading.Event()

    def tight(label, moves):
        cfg = old(label, moves)
        cfg["limits"]["forbidden_boxes"].append(box)
        return cfg
    b.cfg["limits"]["forbidden_boxes"].append(box)
    monkeypatch.setattr(fs, "thing_config", tight)
    keep_polling(svc, stop)
    assert svc.fetch(item)[0] == 202
    while svc.status.get()["state"] != "idle":
        seen += b.where()["arm"][:1]
        time.sleep(0.01)
    stop.set()
    print(item, svc.status.get()["done"])
    assert seen and not any(seg_hits_box(p, q, box["min"], box["max"]) for bones in seen for p, q in zip(bones, bones[1:]))


def test_wrist_camera_loss_stops_the_picking():
    svc, b = service()
    stop = threading.Event()
    keep_polling(svc, stop)
    svc.fetch("물통")
    time.sleep(0.2)
    b.blind = lambda: "손목 카메라가 끊겼어요"
    st = wait_idle(svc)
    stop.set()
    assert st["done"]["result"] in ("halted", "refused") and "카메라" in st["done"]["message"]


def test_real_backend_knows_when_the_camera_is_gone():
    b = fs.RealBackend.__new__(fs.RealBackend)
    b.cfg, now = CFG, time.monotonic()
    for t, bad in ((now, False), (now - 5, True), (0.0, True)):
        b.cam = lambda t=t: (None, t)
        assert bool(b.blind()) is bad


class Seen:
    """HumanState 모양."""
    def __init__(self, *hands, valid=True):
        from types import SimpleNamespace as N
        t = time.time()
        self.valid, self.heads, self.bodies = valid, [], []
        self.hands = [N(x=x, y=y, z=z) for x, y, z in hands]
        self.header = N(frame_id="base_link", stamp=N(sec=int(t), nanosec=int(t % 1 * 1e9)))


def test_people_guard_for_screen_requests():
    cfg = fs.load_config(fs.config_path(fs.ROOT, "common.yaml"), fs.config_path(fs.ROOT, "mock.yaml"))
    svc, b = service()
    now = [100.0]
    g = fs.RosHuman(cfg, b.where, 0.08, lambda: now[0])
    assert "끊김" in g() and g.near()                              # 아직 아무것도 못 받음
    g.take(Seen((2.0, 2.0, 1.0)))
    assert g() == "" and not g.near()
    tip = b.where()["tip"]
    g.take(Seen(tip))
    assert "사람" in g() and g(waiting=True) == "" and g.near()    # 들고 기다리는 중에는 손이 와도 된다
    now[0] += 1.0
    assert "끊김" in g(waiting=True)
    g.take(Seen(valid=False))
    assert "끊김" in g()


def test_people_guard_stops_the_arm_and_blind_monitoring_refuses():
    cfg = fs.load_config(fs.config_path(fs.ROOT, "common.yaml"), fs.config_path(fs.ROOT, "mock.yaml"))
    svc, b = service()
    svc.human, stop, hand = fs.RosHuman(cfg, b.where, 0.08), threading.Event(), [(2.0, 2.0, 1.0)]

    def feed():
        while not stop.is_set():
            svc.human.take(Seen(*hand))
            time.sleep(0.02)
    threading.Thread(target=feed, daemon=True).start()
    keep_polling(svc, stop)
    svc.fetch("물통")
    time.sleep(0.2)
    hand[:] = [b.where()["tip"]]
    st = wait_idle(svc)
    stop.set()
    assert st["done"]["result"] in ("halted", "refused") and "사람" in st["done"]["message"]


def test_stop_goes_out_even_while_the_job_is_waiting_for_the_driver():
    """드라이버가 답하지 않아 작업 스레드가 묶여 있어도 정지는 요청을 받은 스레드에서 바로 나간다."""
    svc, b = service()
    stuck, sent = threading.Event(), []
    b.halt = lambda: sent.append(time.monotonic())
    b.run = lambda *a, **k: (stuck.wait(5), ("halted", "멈춤", None))[1]
    assert svc.fetch("휴지")[0] == 202
    t0 = time.monotonic()
    svc.stop()
    assert sent and sent[0] - t0 < 0.05 and svc.watch()
    stuck.set()

    def broken():
        raise RuntimeError("정지 서비스 없음")
    b.halt = broken
    assert svc.stop()["ok"] and svc.stop_ev.is_set()          # 바로 보내지 못해도 작업 스레드는 멈춘다


# ── 시선 쪽으로 카메라 돌리기 ──
SPOT = [0.55, -0.05, 0.001]                              # 시선이 테이블에 닿은 점 (로봇 좌표 m)


def turn(svc, point=SPOT, who="robot"):
    code, body = svc.look(point, who)
    return code, body, (wait_idle(svc) if code == 202 else svc.status.get())


def polled(**kw):
    svc, b = service(**kw)
    done = threading.Event()
    keep_polling(svc, done, "robot")
    return svc, b, done


def at_start(b):
    return max(abs(b.arm.joints() - b.cfg["start_joints"])) <= b.cfg["loop"]["start_tol"]


def test_look_turns_the_camera_and_stays():
    svc, b, done = polled()
    code, _, st = turn(svc)
    done.set()
    assert code == 202 and st["result"] == "looked" and st["turned"], st
    assert not at_start(b) and b.arm.grips == []


@pytest.mark.parametrize("item", ["휴지", "물통"])
def test_a_fetch_after_a_look_goes_home_first_and_hands_over(item):
    svc, b, done = polled()
    turn(svc)
    assert svc.fetch(item, "robot")[0] == 202
    st = wait_idle(svc, 120.0)
    done.set()
    assert st["result"] == "handed" and not st["turned"], st


def test_home_after_a_look_goes_back_the_same_way():
    svc, b, done = polled()
    turn(svc)
    assert svc.home("robot")[0] == 202
    st = wait_idle(svc)
    done.set()
    assert st["result"] == "looked" and not st["turned"] and at_start(b)


def test_a_point_out_of_reach_moves_nothing():
    svc, b, done = polled()
    _, _, st = turn(svc, [0.1, 0.9, 0.001])
    done.set()
    assert st["result"] == "refused" and not st["turned"] and b.commands() == 0, st


@pytest.mark.parametrize("point", [None, [1, 2], ["a", 0, 0], [float("nan"), 0, 0]])
def test_a_bad_point_is_refused(point):
    svc, b = service()
    assert svc.look(point, "robot")[0] == 400 and b.commands() == 0


def test_only_the_robot_node_may_turn_the_camera():
    svc, b = service()
    assert svc.look(SPOT, "")[0] == 403 and svc.home("")[0] == 403 and b.commands() == 0


def test_stop_during_the_turn_is_not_a_success():
    svc, b, done = polled()
    b.arm.fast = 0.2                                     # 도는 도중에 멈출 수 있게 느리게
    svc.look(SPOT, "robot")
    end = time.monotonic() + 5
    while not b.arm.log and time.monotonic() < end:
        time.sleep(0.01)
    svc.stop()
    st = wait_idle(svc)
    done.set()
    assert st["result"] == "recovered" and not st["turned"], st


@pytest.mark.parametrize("looked", [True, False])
def test_an_arm_moved_by_hand_is_not_driven_home_by_a_fetch(looked):
    svc, b, done = polled()
    if looked:
        turn(svc)
    b.arm.q = b.arm.joints() + [0.15, 0, 0, 0, 0, 0]
    before = b.commands()
    svc.fetch("휴지", "robot")
    end = time.monotonic() + 10
    while svc.status.get()["state"] != "idle" and time.monotonic() < end:
        time.sleep(0.01)
    done.set()
    assert svc.status.get()["done"]["result"] in ("refused", "halted") and b.commands() == before


def test_a_failure_while_getting_ready_again_does_not_freeze_the_server():
    """실물 2026-12-27: 멈춘 뒤 그리퍼가 안 열리자 일하는 스레드가 죽어, 다시 켜기 전에는 아무것도 못 했다."""
    svc, b = service()
    svc.ask, b.mode, tries = (lambda text: True), "real", []

    def recover(ask, stopped):
        tries.append(1)
        if len(tries) == 1:
            raise RuntimeError("그리퍼 안전 오류")
        return True
    b.recover = recover
    svc._recover()
    assert len(tries) == 2 and svc.status.get()["state"] == "idle"


def test_after_a_restart_the_arm_still_knows_the_way_home_from_the_handing_place():
    """실물 2026-12-27: 병을 건네던 자세에서 프로그램을 다시 켜자 "여기서는 위로 올라갈 수 없어요"로 홈에 못 갔다."""
    import types
    import real_trial as rt
    act = copy.deepcopy(CFG)
    fs.zones(act, "real")
    links, legs = act["limits"]["links"], []
    arm = types.SimpleNamespace(q=np.array([-0.95301, 0.70658, 0.95501, 1.17325, 1.86808, -0.21412]))      # 그때의 관절값
    arm.joints = lambda: arm.q.copy()
    assert fs.lying_config(arm.q, act)["side"]["tilt"][0] == pytest.approx(0.3491)                          # 20도면 병

    def go(arm, cfg, leg, watch):
        legs.append((cfg["speed"]["tip"], leg))
        assert not fs.joint_path.check(arm.q, leg, cfg["limits"])
        arm.q = np.array(leg[-1])
        return ""
    me = types.SimpleNamespace(rt=types.SimpleNamespace(pick_speed=rt.pick_speed, at_home=rt.at_home, go=go, go_home=rt.go_home), arm=arm, cfg=act, now=act, st=None)
    start = fs.joint_path.pose(arm.q, links)[0]
    assert fs.RealBackend._home(me, None) == "" and rt.at_home(arm, act)
    assert np.linalg.norm(fs.joint_path.pose(legs[0][1][-1], links)[0] - start) == pytest.approx(0.11, abs=0.01)      # 먼저 뒤로 물러난다
    assert all(v == act["speed"]["slow"]["tip"] for v, _ in legs)


def test_save_says_when_something_is_close_to_the_cup():
    """컵 옆 물건이 가까우면 저장할 때 떨어뜨려 달라고 말한다. 멀면 아무 말도 붙지 않는다."""
    svc, b = table_service()
    b.at.update(bottle=[0.60, 0.285, 0.0])                       # 컵 (0.58, 0.20)에서 약 9cm: 가깝지만 컵을 잴 수 있을 만큼 떨어져 있다
    st = do(svc, lambda: svc.save_table("", "robot"), "robot")
    assert st["result"] == "saved" and "가까워요" in st["message"] and "병" in st["message"], st["message"]
    svc2, b2 = table_service()
    st2 = do(svc2, lambda: svc2.save_table("", "robot"), "robot")
    assert st2["result"] == "saved" and "가까워요" not in st2["message"], st2["message"]
