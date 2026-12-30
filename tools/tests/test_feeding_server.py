"""먹여주기를 로봇 서버(fetch_server.py)로 시킨다. 가짜 팔만 쓴다. 장비를 안 움직인다."""
import json
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import fetch_server as fs  # noqa: E402
from test_fetch_server import keep_polling, service, wait_idle  # noqa: E402

from bedside_robot.feeding import path as feed  # noqa: E402


@pytest.fixture
def svc(monkeypatch):
    real = feed.settings

    def quick(*a):
        c = real(*a)
        c["mock"]["bite_s"] = 30.0                               # 시험이 끝낼 때까지 물지 않는다
        return c
    monkeypatch.setattr(feed, "settings", quick)
    s, b = service()
    over = threading.Event()
    keep_polling(s, over)
    yield s, b
    over.set()


def until(s, what, limit=20.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        d = s.status.get()
        if what(d):
            return d
        time.sleep(0.005)
    raise AssertionError(d)


def test_done_puts_the_snack_back(svc):
    """입 앞에서 '됐어'(물지 않음): 과자를 그릇에 도로 꽂고 홈으로."""
    s, b = svc
    assert s.finish()[0] == 409                                   # 먹여주는 중이 아니면 받지 않는다
    assert s.fetch("과자")[0] == 202
    d = until(s, lambda d: d["feeding"])
    assert d["waiting"] and d["state"] == "handover"
    assert s.finish()[0] == 202
    d = wait_idle(s)
    assert d["result"] == "missed" and not d["feeding"] and not d["undo"]
    assert b.arm.grips == ["close", "open"] and np.abs(b.arm.joints() - b.cfg["start_joints"]).max() < 0.02
    assert b.arm.held < 0.01                                      # 다음에 티슈를 집을 때의 폭으로 되돌렸다


def test_bite_releases_and_goes_home(monkeypatch):
    """물고 당기면 그리퍼를 열고 홈으로. 그릇에 들르지 않는다."""
    real = feed.settings
    monkeypatch.setattr(feed, "settings", lambda *a: (c := real(*a), c["mock"].update(bite_s=0.1))[0])
    s, b = service()
    over = threading.Event()
    keep_polling(s, over)
    s.fetch("막대과자")
    d = wait_idle(s, 20.0)
    over.set()
    assert d["result"] == "handed"
    assert b.arm.grips == ["close", "open"] and np.abs(b.arm.joints() - b.cfg["start_joints"]).max() < 0.02
    assert s.gate.given == ["snack"]


def test_old_done_does_not_end_the_next_job(svc):
    s, _ = svc
    s.done_ev.set()
    s.fetch("과자")
    d = until(s, lambda d: d["feeding"])
    time.sleep(0.1)
    assert s.status.get()["feeding"]
    s.finish()
    wait_idle(s)


def test_stop_while_waiting(svc):
    s, b = svc
    s.fetch("과자")
    until(s, lambda d: d["feeding"])
    s.stop()
    d = until(s, lambda d: d["done"])
    assert d["done"]["result"] == "halted" and "open" not in b.arm.grips    # 든 채로 그 자리에 선다
    wait_idle(s)


def test_card_can_refuse(svc):
    s, b = svc
    s.gate.refuse = lambda task: "지금은 금식 중이에요"
    assert s.fetch("과자")[0] == 403 and not b.commands()


def test_http_done():
    s, _ = service()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), fs.make_handler(s, ""))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/done", b"{}")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 409 and "먹여" in json.loads(e.value.read())["error"]
    srv.shutdown()


def test_real_backend_refuses_before_approval(monkeypatch):
    """승인을 false로 되돌리면 카메라도 팔도 건드리지 않는다."""
    from bedside_robot.feeding import path as feed
    real = feed.settings
    monkeypatch.setattr(feed, "settings", lambda *a: {**real(*a), "approved": False})
    b = SimpleNamespace(cfg=fs.load_config(fs.config_path(fs.ROOT, "act.yaml")))
    res, msg = fs.RealBackend._snack(b, lambda: "", print, print, None)
    assert res == "refused" and "승인" in msg


def test_heads_come_only_from_a_live_guard():
    cfg = fs.load_config(fs.config_path(fs.ROOT, "common.yaml"), fs.config_path(fs.ROOT, "real.yaml"))
    now = [100.0]
    h = fs.RosHuman(cfg, lambda: {"tip": None, "ahead": [], "arm": []}, 0.08, lambda: now[0])
    assert h.heads() == []
    p = SimpleNamespace(x=0.7, y=-0.7, z=0.5)
    m = SimpleNamespace(valid=True, header=SimpleNamespace(frame_id="base_link", stamp=SimpleNamespace(sec=1, nanosec=0)), heads=[p], bodies=[p], hands=[])
    h.take(m)
    assert h.heads() == [(0.7, -0.7, 0.5)]
    now[0] += 5.0
    assert h.heads() == []


def test_leaves_only_after_the_person_stays_away(monkeypatch):
    """막 비켜나는 순간에 물러나기 시작하면 바로 다시 가깝다고 멈춘다 (2026-12-27 시뮬)."""
    now, near = [10.0], [True]
    monkeypatch.setattr(fs.time, "monotonic", lambda: now[0])
    hold = fs.Hold(fs.Status([], "mock"), lambda: near[0])
    hold.begin(feeding=True, settle=1.0)
    assert hold()
    near[0] = False
    assert hold()
    now[0] += 0.9
    assert hold() and hold.status.get()["waiting"]
    near[0] = True
    assert hold()                                      # 다시 가까워지면 처음부터 센다
    near[0] = False
    assert hold()
    now[0] += 1.1
    assert hold() == "" and not hold.status.get()["waiting"]


@pytest.mark.skipif(not (fs.ROOT / "venvs/sim/bin/python").exists(), reason="venvs/sim이 없음 (venvs/sim.requirements.txt)")
def test_physics_run_ends_cleanly(tmp_path):
    """물리 시뮬로 처음부터 끝까지 한 번씩. 여러 자리는 tools/sim/feed.py로 본다."""
    import os
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"OMP_NUM_THREADS": "1"}
    out = tmp_path / "r.jsonl"
    r = subprocess.run([fs.ROOT / "venvs/sim/bin/python", fs.ROOT / "tools/sim/feed.py", "--n", "1", "--workers", "3", "--kind", "plain", "stay", "moved", "--out", out],
                       env=env, cwd=tmp_path, capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stderr[-1500:]
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3 and not [x["bad"] for x in rows if x["bad"]]
