"""시선 화면 → 로봇 서버 (fetch_server.py) 모의: 가짜 팔만 쓴다. 장비를 안 움직인다."""
import copy
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import fetch_server as fs  # noqa: E402

CFG = fs.load_config(fs.config_path(fs.ROOT, "act.yaml"))
CFG["fetch"]["mock"].update(fast=400.0, lift_s=0.05)
CFG["give"].update(after_open_s=0.01)
CFG["loop"].update(start_wait_s=0.02)


def service(**kw):
    c = copy.deepcopy(CFG)
    for k, v in kw.items():
        c["fetch"][k] = v
    b = fs.MockBackend(c)
    return fs.FetchService(c, b), b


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
    code, body = svc.fetch("컵")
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
