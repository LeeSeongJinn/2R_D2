"""로봇 서버의 '물 따르기'. 모의 팔과, 드라이버만 가짜로 바꾼 실제 팔 코드(RealBackend). 장비를 안 움직인다."""
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_fetch_server import CFG, keep_polling, service, wait_idle  # noqa: E402

ITEM = "물 따르기"


def test_mock_pours_and_puts_the_bottle_back():
    svc, b = service()
    done = threading.Event()
    keep_polling(svc, done)
    assert svc.fetch(ITEM)[0] == 202
    st = wait_idle(svc, 60)
    done.set()
    assert st["result"] == "poured" and st["state"] == "idle", st
    w = b.world
    assert w.grips == ["close", "open"] and np.abs(w.joints() - CFG["start_joints"]).max() < 0.01
    assert np.hypot(w.bodies[0].x - 0.60, w.bodies[0].y) < 0.006 and (w.bodies[1].x, w.bodies[1].y) == (0.60, 0.20)      # 병은 제자리, 컵은 그대로


def test_mock_stop_keeps_the_grip():
    svc, b = service()
    done = threading.Event()
    keep_polling(svc, done)
    svc.fetch(ITEM)
    end = time.monotonic() + 30
    while "close" not in b.arm.grips and time.monotonic() < end:
        time.sleep(0.01)
    svc.stop()
    st = wait_idle(svc, 20)
    done.set()
    assert st["result"] == "recovered" and b.arm.grips == ["close"]      # 물이 든 병을 놓지 않는다


@pytest.fixture
def real(monkeypatch, tmp_path):
    pytest.importorskip("rclpy")
    import fake_scene as sc
    import pour_trial as pt
    from fake_pour_model import FakeModel
    from test_real_backend import Rig
    made, trial, config = [], pt.Trial, pt.config

    class WithFakeModel(trial):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            FakeModel(self).use()
            self.model = None

    def make(model=True, **over):
        r = Rig(monkeypatch, tmp_path, "bottle", **over)
        r.w.bodies[:] = [sc.bottle_open(0.60, 0.0, 0.3), sc.cup(0.60, 0.20)]

        def cfg(*a, **k):
            c = config(*a, **k)
            c["record"]["pour"]["cup_off"] = 0.0          # 만들어 낸 사진은 컵을 제자리에 잰다
            return c
        monkeypatch.setattr(pt, "config", cfg)
        if model:
            monkeypatch.setattr(pt, "Trial", WithFakeModel)
            monkeypatch.setattr(pt, "model", lambda c: type("T", (), {"at": lambda s, n: None, "close": lambda s: None})())
        else:
            def off(c):
                raise SystemExit("모델 서버가 꺼져 있어요")
            monkeypatch.setattr(pt, "model", off)
        made.append(r)
        return r
    yield make
    for r in made:
        r.close()


def test_real_arm_does_not_pour_before_a_person_approves(real):
    r = real()
    assert r.svc.fetch(ITEM)[0] == 202
    d = r.done(20)
    assert d["result"] == "refused" and "승인 전" in d["message"] and not r.w.moves


def test_real_arm_does_not_start_without_the_model_server(real):
    r = real(model=False, smolvla_pour={"approved": True})
    r.svc.fetch(ITEM)
    d = r.done(20)
    assert d["result"] == "refused" and "모델 서버" in d["message"] and not r.w.moves


def test_real_arm_pours_through_the_real_driver_code(real):
    r = real(smolvla_pour={"approved": True})
    r.svc.fetch(ITEM)
    d = r.done(500)
    assert d["result"] == "poured", d
    assert np.abs(r.w.joints() - r.cfg["start_joints"]).max() < 0.01 and r.w.w == 0.1 and r.bus.force[0] == 40 and not r.stop.at
    assert np.hypot(r.w.bodies[0].x - 0.60, r.w.bodies[0].y) < 0.01


def test_real_arm_stopped_with_the_bottle_puts_it_back_when_the_staff_agrees(real):
    r = real(smolvla_pour={"approved": True})
    asked, go = [], threading.Event()

    def ask(q):
        asked.append(q)
        go.wait()
        return True
    r.svc.ask = ask
    r.svc.fetch(ITEM)
    end = time.monotonic() + 200
    while time.monotonic() < end and not (r.b.trial and r.b.trial.run and r.b.trial.run.held and r.w.running()):
        time.sleep(0.02)
    r.svc.stop()
    assert r.done(20)["state"] == "stopped" and r.w.w < 0.09            # 병을 쥔 채 선다
    go.set()
    end = time.monotonic() + 200
    while r.svc.status.get()["state"] != "idle" and time.monotonic() < end:
        time.sleep(0.05)
    assert r.svc.status.get()["result"] == "recovered" and any("병을 든 채" in q for q in asked) and not any("그리퍼를 열까요" in q for q in asked)
    assert np.hypot(r.w.bodies[0].x - 0.60, r.w.bodies[0].y) < 0.01 and r.w.w == 0.1
