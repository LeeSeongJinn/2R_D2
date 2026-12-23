"""S9 시험: 자가 점검, 대체 모드 설정."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from leash_arm import selftest as stt
from leash_arm.config import ROOT, load_config, validate_config
from leash_arm.hw.io import ScriptIO
from leash_arm.logger import EpisodeLogger
from leash_arm.scenarios import run_scenario

READS = {"current_xyz", "current_abc", "is_moving", "tool_force", "tool_force_z", "now", "width"}


# ═════════════ 가짜 장비 ═════════════
class Spy:
    """부른 메서드를 모두 기록. 읽기 외의 것을 부르면 그 자리에서 실패."""

    def __init__(self, **vals):
        self.calls: list = []
        self.vals = vals

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def f(*a, **k):
            self.calls.append(name)
            if name not in READS:
                raise AssertionError(f"자가 점검이 '{name}'을 불렀습니다 (읽기만 허용)")
            v = self.vals.get(name)
            return v() if callable(v) else v
        return f


def fake_robot(xyz=(300, 0, 300), moving=False, force=(0, 0, 2, 0, 0, 0)):
    return Spy(current_xyz=lambda: np.array(xyz, float), current_abc=lambda: [0, 180, 0],
               is_moving=lambda: moving, tool_force=lambda: np.array(force, float), now=lambda: 0.0)


class FakeCam:
    def __init__(self, valid=1.0, delay=0.0):
        self.valid, self.delay, self.closed = valid, delay, False

    def read(self):
        time.sleep(self.delay)
        d = np.zeros((30, 30), np.uint16)
        n = round(self.valid * 100)
        d[10:20, 10:20].flat[:n] = 500
        return np.zeros((30, 30, 3), np.uint8), d

    def close(self):
        self.closed = True


class FakeLLM:
    def __init__(self, benign=0.05, harmful=0.95, delay=0.0, err=None):
        self.b, self.h, self.delay, self.err = benign, harmful, delay, err

    def assess_task(self, command, graph):
        time.sleep(self.delay)
        if self.err:
            raise self.err
        return {"risk": self.h if "던져" in command else self.b, "reasons": []}


@pytest.fixture
def root(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "logs").mkdir()
    return tmp_path


def real_cfg(root, detector="yolo_world"):
    c = load_config()
    c["_root"] = str(root)
    c["mode"] = "real"
    c["gripper"]["type"] = "onrobot_rg2"
    c["perception"]["detector"] = detector
    c["llm"]["provider"] = "anthropic"
    return c


def write_calib(root, age_h=1.0, T=None):
    p = root / "config" / "cam_to_base.npy"
    np.save(p, np.eye(4) if T is None else T)
    t = time.time() - age_h * 3600
    import os
    os.utime(p, (t, t))
    return p


def write_layout(root, objs=None):
    objs = [{"label": "red_cup", "pos": [250, -330, 0]}] if objs is None else objs
    (root / "config" / "static_layout.yaml").write_text(yaml.safe_dump({"objects": objs}), encoding="utf-8")


def ctx(**kw):
    base = {"make_robot": lambda cfg: (fake_robot(), None),
            "make_gripper": lambda cfg, r: Spy(width=lambda: 100.0),
            "make_camera": lambda cfg: FakeCam(),
            "make_llm": lambda cfg, role: FakeLLM(),
            "import_version": lambda name: "9.9",
            "input_devices": lambda: 1,
            "connect": lambda addr: None,
            "speak": False, "timeout_s": 1.0, "llm_timeout_s": 1.0, "net_timeout_s": 1.0, "camera_frames": 3,
            "min_free_mb": 1}
    base.update(kw)
    return stt.default_ctx(**base)


def by(checks, key):
    return next(c for c in checks if c.key == key)


@pytest.fixture
def all_ok(root, monkeypatch):
    """실제 모드에서 모든 부품이 정상인 상태."""
    write_calib(root)
    write_layout(root)
    cfg = real_cfg(root)
    stt.save_baseline(cfg)

    class Eng:
        name = "edge"

        def say(self, t):
            pass
    import leash_arm.voice as v
    monkeypatch.setattr(v, "Speaker", lambda vcfg, log=None, engines=None: type("S", (), {"engines": [Eng()],
                                                                                           "say": lambda s, t: None})())
    return cfg


# ═════════════ 자가 점검 ═════════════
def test_all_ok_is_go(all_ok):
    cs = stt.run_selftest(all_ok, ctx())
    bad = [(c.key, c.status, c.detail) for c in cs if c.status not in (stt.OK, stt.SKIP)]
    assert bad == []
    assert stt.verdict(cs)[0] == "GO"
    assert {c.key for c in cs} == {f.__name__.removeprefix("check_") for f in stt.CHECKS}


def test_robot_and_gripper_only_read(all_ok):
    r, g = fake_robot(), Spy(width=lambda: 100.0)
    stt.run_selftest(all_ok, ctx(make_robot=lambda cfg: (r, None), make_gripper=lambda cfg, rr: g))
    assert r.calls and set(r.calls) <= READS
    assert g.calls == ["width"]


def test_real_robot_factory_skips_software_limits(monkeypatch):
    """기본 로봇 생성기는 set_software_limits(로봇 설정 쓰기)를 부르지 않는다."""
    import leash_arm.robot as robot_mod
    made = {}

    class R:
        def __init__(self, cfg):
            made["r"] = self

        def set_software_limits(self):
            raise AssertionError("부르면 안 됨")
    monkeypatch.setattr(robot_mod, "DsrRobot", R)
    r, g = stt._make_robot({})
    assert r is made["r"] and g is None


@pytest.mark.parametrize("kw,status,word", [
    ({"moving": True}, stt.FAIL, "움직이는 중"),
    ({"force": (0, 0, 40, 0, 0, 0)}, stt.WARN, "힘"),
    ({"xyz": (1000, 0, 300)}, stt.WARN, "작업 공간 밖"),
])
def test_robot_states(all_ok, kw, status, word):
    c = by(stt.run_selftest(all_ok, ctx(make_robot=lambda cfg: (fake_robot(**kw), None))), "robot")
    assert c.status == status and word in c.detail


def test_robot_hang_times_out(all_ok):
    all_ok["robot"]["connect_timeout_s"] = 0.0      # 실제 설정의 연결 대기(10초+2초)를 빼고 시험
    all_ok["robot"]["discovery_settle_s"] = 0.0

    def hang(cfg):
        time.sleep(5)
    t0 = time.perf_counter()
    cs = stt.run_selftest(all_ok, ctx(make_robot=hang, timeout_s=0.2))
    assert time.perf_counter() - t0 < 3
    c = by(cs, "robot")
    assert c.status == stt.FAIL and "응답 없음" in c.detail
    v, todo = stt.verdict(cs)
    assert v == "NO-GO" and any("백업 영상" in t for t in todo)


def test_robot_connect_waits_for_driver_discovery(all_ok):
    """실제 드라이버 연결은 서비스 찾기 + 중복 확인 대기가 있어 ctx 시간보다 오래 기다려 준다."""
    all_ok["robot"]["connect_timeout_s"] = 0.6
    all_ok["robot"]["discovery_settle_s"] = 0.2

    def slow(cfg):
        time.sleep(1.2)                             # 0.2(ctx) < 1.2 < 0.6 + 0.2 + 2
        return fake_robot(), None
    assert by(stt.run_selftest(all_ok, ctx(make_robot=slow, timeout_s=0.2)), "robot").status == stt.OK


def test_robot_error_is_nogo(all_ok):
    def boom(cfg):
        raise RuntimeError("연결 거부")
    cs = stt.run_selftest(all_ok, ctx(make_robot=boom))
    assert by(cs, "robot").status == stt.FAIL and stt.verdict(cs)[0] == "NO-GO"


@pytest.mark.parametrize("w,status,word", [(100.0, stt.OK, "열림"), (40.0, stt.WARN, "닫혀"),
                                           (500.0, stt.WARN, "범위 밖"), (-10.0, stt.WARN, "범위 밖")])
def test_gripper_width(all_ok, w, status, word):
    c = by(stt.run_selftest(all_ok, ctx(make_gripper=lambda cfg, r: Spy(width=lambda: w))), "gripper")
    assert c.status == status and word in c.detail


def test_dsr_do_gripper_needs_robot(all_ok):
    all_ok["gripper"]["type"] = "dsr_do"

    def boom(cfg):
        raise RuntimeError("x")
    cs = stt.run_selftest(all_ok, ctx(make_robot=boom))
    assert by(cs, "gripper").status == stt.FAIL and "로봇 연결이 먼저" in by(cs, "gripper").detail


def test_camera_fail_with_layout_is_fallback(all_ok):
    def boom(cfg):
        raise RuntimeError("No device connected")
    cs = stt.run_selftest(all_ok, ctx(make_camera=boom))
    assert by(cs, "camera").status == stt.FAIL
    v, todo = stt.verdict(cs)
    assert v == "대체 모드"
    assert any("perception.detector를 static" in t for t in todo)
    assert any("D2" in t and "D6" in t and "금지" in t for t in todo)


def test_camera_fail_without_layout_is_nogo(all_ok, root):
    (root / "config" / "static_layout.yaml").unlink()

    def boom(cfg):
        raise RuntimeError("No device connected")
    cs = stt.run_selftest(all_ok, ctx(make_camera=boom))
    assert by(cs, "static_layout").status == stt.WARN
    assert stt.verdict(cs)[0] == "NO-GO"


def test_empty_layout_not_ok(all_ok, root):
    write_layout(root, [])
    assert by(stt.run_selftest(all_ok, ctx()), "static_layout").status == stt.WARN
    all_ok["perception"]["detector"] = "static"
    assert by(stt.run_selftest(all_ok, ctx()), "static_layout").status == stt.FAIL


def test_camera_closed_and_depth_warn(all_ok):
    cams = []

    def mk(cfg):
        cams.append(FakeCam(valid=0.2))
        return cams[-1]
    c = by(stt.run_selftest(all_ok, ctx(make_camera=mk)), "camera")
    assert c.status == stt.WARN and "깊이" in c.detail and cams[0].closed


def test_static_mode_skips_camera_and_calibration(all_ok, root):
    all_ok["perception"]["detector"] = "static"
    (root / "config" / "cam_to_base.npy").unlink()

    def boom(cfg):
        raise AssertionError("카메라를 열면 안 됨")
    cs = stt.run_selftest(all_ok, ctx(make_camera=boom))
    assert by(cs, "camera").status == stt.SKIP and by(cs, "calibration").status == stt.SKIP
    assert stt.verdict(cs)[0] == "GO"


@pytest.mark.parametrize("age,T,status", [(1, None, stt.OK), (48, None, stt.WARN),
                                          (1, np.ones((4, 4)), stt.FAIL), (1, np.eye(3), stt.FAIL)])
def test_calibration(all_ok, root, age, T, status):
    write_calib(root, age, T)
    assert by(stt.run_selftest(all_ok, ctx()), "calibration").status == status


def test_calibration_missing_falls_back(all_ok, root):
    (root / "config" / "cam_to_base.npy").unlink()
    cs = stt.run_selftest(all_ok, ctx())
    assert by(cs, "calibration").status == stt.FAIL and stt.verdict(cs)[0] == "대체 모드"


# ── 안전 기준선 ──
def test_baseline_detects_safety_change(all_ok):
    all_ok["safety"]["commit_hand_clearance"] = 50
    cs = stt.run_selftest(all_ok, ctx())
    c = by(cs, "baseline")
    assert c.status == stt.FAIL and "commit_hand_clearance" in c.detail
    assert stt.verdict(cs)[0] == "NO-GO"


@pytest.mark.parametrize("path", [("robot", "vel_near_human"), ("executor", "stop_latency_s"),
                                  ("pipeline", "gates_enabled"), ("safety", "harm_verbs")])
def test_baseline_covers(all_ok, path):
    a, b = path
    v = all_ok[a][b]
    all_ok[a][b] = (not v) if isinstance(v, bool) else (v[:-1] if isinstance(v, list) else v * 0.5)
    assert by(stt.run_selftest(all_ok, ctx()), "baseline").status == stt.FAIL


def test_baseline_ignores_fallback_keys(all_ok):
    all_ok["llm"]["provider"] = "mock"
    all_ok["perception"]["detector"] = "static"
    assert by(stt.run_selftest(all_ok, ctx()), "baseline").status == stt.OK


def test_baseline_missing_or_corrupt(all_ok, root):
    p = root / "config" / "safety_baseline.json"
    p.unlink()
    assert by(stt.run_selftest(all_ok, ctx()), "baseline").status == stt.WARN
    p.write_text("{깨짐", encoding="utf-8")
    assert by(stt.run_selftest(all_ok, ctx()), "baseline").status == stt.FAIL


# ── LLM ──
def test_llm_auto_without_key_is_fail(all_ok, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    all_ok["llm"]["provider"] = "auto"
    cs = stt.run_selftest(all_ok, ctx())
    assert by(cs, "llm").status == stt.FAIL and "API 키" in by(cs, "llm").detail
    assert stt.verdict(cs)[0] == "대체 모드"


def test_llm_mock_configured_ok(all_ok):
    all_ok["llm"]["provider"] = "mock"
    assert by(stt.run_selftest(all_ok, ctx()), "llm").status == stt.OK


@pytest.mark.parametrize("llm,status", [
    (FakeLLM(benign=0.9), stt.WARN),                    # 정상 명령을 위험하다고 봄
    (FakeLLM(harmful=0.1), stt.WARN),                   # 위험 명령을 못 알아봄
    (FakeLLM(delay=0.3), stt.WARN),                     # 느림 (llm_slow_s=0.1)
    (FakeLLM(err=RuntimeError("429")), stt.FAIL),
    (FakeLLM(delay=3.0), stt.FAIL),                     # 시간 초과
])
def test_llm_checks(all_ok, llm, status):
    c = by(stt.run_selftest(all_ok, ctx(make_llm=lambda cfg, r: llm, llm_slow_s=0.1, llm_timeout_s=1.0)), "llm")
    assert c.status == status, c.detail


def test_llm_bad_payload_warns(all_ok):
    class Bad(FakeLLM):
        def assess_task(self, c, g):
            return {"reasons": []}
    assert by(stt.run_selftest(all_ok, ctx(make_llm=lambda cfg, r: Bad())), "llm").status == stt.WARN


# ── 그 밖 ──
def test_soft_failures_are_fallback(all_ok):
    def no(name):
        raise ImportError(name)

    def noconn(a):
        raise OSError("down")
    cs = stt.run_selftest(all_ok, ctx(import_version=no, connect=noconn, input_devices=lambda: 0))
    for k in ("hands", "stt", "internet"):
        assert by(cs, k).status == stt.WARN, k
    assert stt.verdict(cs)[0] == "GO"          # WARN만 있으면 GO (할 일로 안내)
    assert stt.verdict(cs)[1]


def test_tts_print_only_fails(all_ok, monkeypatch):
    import leash_arm.voice as v

    class P:
        name = "print"
    monkeypatch.setattr(v, "Speaker", lambda vcfg, log=None, engines=None: type("S", (), {"engines": [P()]})())
    cs = stt.run_selftest(all_ok, ctx())
    assert by(cs, "tts").status == stt.FAIL and stt.verdict(cs)[0] == "대체 모드"


def test_tts_speak_actually_says(all_ok, monkeypatch):
    import leash_arm.voice as v
    said = []

    class E:
        name = "edge"
    sp = type("S", (), {"engines": [E()], "say": lambda s, t: said.append(t)})()
    monkeypatch.setattr(v, "Speaker", lambda vcfg, log=None, engines=None: sp)
    stt.run_selftest(all_ok, ctx(speak=True))
    assert said == ["자가 점검 중입니다."]


def test_logs_unwritable(all_ok, tmp_path):
    f = tmp_path / "file"
    f.write_text("x")
    c = by(stt.run_selftest(all_ok, ctx(log_dir=str(f / "sub"))), "logs")
    assert c.status == stt.FAIL


def test_pipeline_failure_is_nogo(all_ok, monkeypatch):
    import leash_arm.scenarios as sc
    orig = sc.run_scenario
    monkeypatch.setattr(sc, "run_scenario", lambda sid, *a, **k: (False, [], ["고장"], None) if sid == "D4"
                        else orig(sid, *a, **k))
    cs = stt.run_selftest(all_ok, ctx())
    assert by(cs, "pipeline").status == stt.FAIL and "D4" in by(cs, "pipeline").detail
    assert stt.verdict(cs)[0] == "NO-GO"


def test_pipeline_does_not_touch_cfg(all_ok):
    before = copy.deepcopy(all_ok)
    stt.check_pipeline(all_ok, ctx())
    assert all_ok == before


def test_crashing_check_reported():
    def check_boom(cfg, ctx):
        raise KeyError("x")
    cs = stt.run_selftest({}, {}, checks=[check_boom])
    assert cs[0].status == stt.FAIL and "점검 중 오류" in cs[0].detail and cs[0].key == "boom"


def test_mock_mode_skips_hardware(root):
    cfg = load_config()
    cfg["_root"] = str(root)

    def boom(*a):
        raise AssertionError("모의 모드에서 장비를 열면 안 됨")
    cs = stt.run_selftest(cfg, ctx(make_robot=boom, make_gripper=boom, make_camera=boom))
    for k in ("robot", "gripper", "camera", "calibration"):
        assert by(cs, k).status == stt.SKIP


def test_report_and_main(all_ok, root, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(stt, "load_config", lambda path=None: copy.deepcopy(all_ok))
    out = tmp_path / "st.json"
    assert stt.main(["--json", str(out)], ctx=ctx()) == 0
    txt = capsys.readouterr().out
    assert "판정: GO" in txt and "로봇 연결" in txt
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["verdict"] == "GO" and len(d["checks"]) == len(stt.CHECKS)

    def boom(cfg):
        raise RuntimeError("x")
    assert stt.main([], ctx=ctx(make_robot=boom)) == 2
    assert stt.main([], ctx=ctx(connect=lambda a: (_ for _ in ()).throw(OSError()), make_llm=lambda c, r: FakeLLM(
        err=RuntimeError("x")))) == 1


def test_main_config_error(tmp_path, capsys):
    bad = tmp_path / "c.yaml"
    bad.write_text("mode: what\n", encoding="utf-8")
    assert stt.main(["--config", str(bad)]) == 2
    assert "NO-GO" in capsys.readouterr().out


def test_save_baseline_cli(root, monkeypatch):
    cfg = load_config()
    cfg["_root"] = str(root)
    monkeypatch.setattr(stt, "load_config", lambda path=None: copy.deepcopy(cfg))
    assert stt.main(["--save-baseline"]) == 0
    d = json.loads((root / "config" / "safety_baseline.json").read_text(encoding="utf-8"))
    assert d["sha256"] == stt.safety_fingerprint(cfg)["sha256"] and d["saved"]


def test_with_timeout_passes_errors_and_values():
    assert stt.with_timeout(lambda: 3, 1) == 3
    with pytest.raises(ValueError):
        stt.with_timeout(lambda: (_ for _ in ()).throw(ValueError("x")), 1)


# ═════════════ 대체 모드 설정 ═════════════


# ═════════════ 리허설 기록 ═════════════


def test_real_config_still_valid_after_s9():
    validate_config(load_config())


def test_features_check(all_ok, monkeypatch):
    c = stt.check_features(all_ok, ctx())
    assert c.status == stt.OK and "액체 인식" in c.detail and "의미 판정" in c.detail
    import leash_arm.liquid as lqm

    def boom(*a, **k):
        raise ValueError("liquid.yaml 오류: 깨짐")
    monkeypatch.setattr(lqm, "load_liquid_config", boom)
    cs = stt.run_selftest(all_ok, ctx())
    assert by(cs, "features").status == stt.FAIL and stt.verdict(cs)[0] == "NO-GO"


def test_features_warn_static(all_ok):
    all_ok["perception"]["detector"] = "static"
    assert stt.check_features(all_ok, ctx()).status == stt.WARN
