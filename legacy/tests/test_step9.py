"""S9 시험: 자가 점검, 대체 모드 설정, 로그 재생, 리허설 기록."""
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

from leash_arm import fallback as fbm
from leash_arm import rehearsal_log as rl
from leash_arm import replay as rp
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
    ({"xyz": (900, 0, 300)}, stt.WARN, "작업 공간 밖"),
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
    assert any("fallback --camera" in t for t in todo)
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
    for k in ("hands", "stt", "internet", "dashboard"):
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
def _base(root):
    c = load_config()
    c["_root"] = str(root)
    return c


def test_fallback_llm_only_changes_provider(root):
    base = _base(root)
    p = fbm.write_fallback(base, fbm.make_fallback(base, llm=True), "config/fb.yaml")
    again = load_config(str(p))
    diff = [x for x in fbm.changed_paths(again, base) if x != ("_root",)]
    assert diff == [("llm", "provider")] and again["llm"]["provider"] == "mock"
    assert again["safety"] == base["safety"]
    assert p.read_text(encoding="utf-8").startswith("# 대체 모드 설정")


def test_fallback_camera_needs_layout(root):
    base = _base(root)
    with pytest.raises(FileNotFoundError):
        fbm.make_fallback(base, camera=True)
    write_layout(root)
    fb = fbm.make_fallback(base, camera=True)
    assert fb["perception"]["detector"] == "static" and fb["llm"] == base["llm"]


def test_fallback_refuses_other_changes(root):
    base = _base(root)
    fb = fbm.make_fallback(base, llm=True)
    fb["safety"]["commit_hand_clearance"] = 10
    with pytest.raises(RuntimeError, match="허용되지 않은"):
        fbm.write_fallback(base, fb, "config/fb.yaml")
    assert not (root / "config" / "fb.yaml").exists()


def test_fallback_needs_a_flag(root):
    with pytest.raises(ValueError):
        fbm.make_fallback(_base(root))


def test_fallback_keeps_baseline(root):
    base = _base(root)
    stt.save_baseline(base)
    write_layout(root)
    p = fbm.write_fallback(base, fbm.make_fallback(base, llm=True, camera=True), "config/fb.yaml")
    fb = load_config(str(p))
    fb["_root"] = str(root)
    assert stt.check_baseline(fb, {}).status == stt.OK


def test_fallback_main(root, monkeypatch, capsys):
    monkeypatch.setattr(fbm, "load_config", lambda path=None: _base(root) if path is None else load_config(path))
    assert fbm.main(["--llm"]) == 0
    assert (root / "config" / "config_fallback.yaml").exists()
    assert fbm.main([]) == 2
    assert fbm.main(["--camera"]) == 2                 # 배치 파일 없음
    assert "record_layout" in capsys.readouterr().out


def test_fallback_runs_scenarios(root):
    """대체 모드 설정으로 D1~D7이 실제로 돈다 (비상 대책이 말로만 있지 않게)."""
    base = _base(root)
    p = fbm.write_fallback(base, fbm.make_fallback(base, llm=True), "config/fb.yaml")
    cfg = load_config(str(p))
    cfg["_root"] = str(root)
    lg = EpisodeLogger(cfg, str(root / "logs"))
    from leash_arm.scenarios import SCENARIOS
    assert all(run_scenario(s, cfg, logger=lg)[0] for s in SCENARIOS)


# ═════════════ 로그 재생 ═════════════
@pytest.fixture(scope="module")
def src_log(tmp_path_factory):
    d = tmp_path_factory.mktemp("src")
    cfg = load_config()
    cfg["llm"]["provider"] = "mock"
    lg = EpisodeLogger(cfg, str(d))
    from leash_arm.scenarios import SCENARIOS
    for s in SCENARIOS:
        run_scenario(s, cfg, logger=lg)
    return d / "episodes.jsonl"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_frames_order_and_timing(src_log):
    eps, bad = rp.load_episodes(src_log)
    assert bad == 0 and len(eps) == 8
    ep = next(e for e in eps if e["decision"] == "바꿔 실행")
    fr = rp.frames(ep, speed=2.0, gap_s=1.0)
    stages = [f[1].get("stage") for f in fr]
    assert all(s.startswith(rp.BANNER) for s in stages if s)
    assert stages[0].endswith("명령") and stages[-1].endswith("대기")
    n_g = len(ep["gates"])
    assert [len(f[1]["gates"]) for f in fr[1:1 + n_g]] == list(range(1, n_g + 1))
    assert fr[1 + n_g][1]["decision"] == "바꿔 실행"
    ev_frames = fr[2 + n_g:-1]
    assert len(ev_frames) == len(ep["events"])
    assert sum(f[0] for f in ev_frames) == pytest.approx(max(e["t"] for e in ep["events"]) / 2.0, abs=1e-6)
    assert all(f[0] >= 0 for f in fr)
    assert all(e["t"] == round(e["t"], 2) for e in ev_frames[-1][1]["events"])


def test_frames_bad_speed():
    with pytest.raises(ValueError):
        rp.frames({"command": "x", "decision": "실행"}, speed=0)


def test_frames_minimal_episode():
    fr = rp.frames({"command": "x", "decision": "거부"})
    assert len(fr) == 3 and fr[1][1]["decision"] == "거부"


def test_play_writes_replay_only(src_log, tmp_path):
    cfg = load_config()
    before = _sha(src_log)
    waits = []
    out = tmp_path / "rp"
    w = rp.play(cfg, rp.load_episodes(src_log)[0], out, speed=1.0, sleep=waits.append, max_event_wait_s=0.5)
    assert _sha(src_log) == before
    lines = (out / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 8
    st = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert st["replay"] is True and st["stage"].startswith(rp.BANNER) and st["counts"]["시도"] == 8
    assert (out / "topdown.png").read_bytes()[:4] == b"\x89PNG" and w.map_errors == 0
    assert max(waits) <= 0.5 and sum(waits) > 0


def test_play_states_always_marked(src_log, tmp_path):
    cfg = load_config()
    seen = []
    orig = rp.ReplayWriter.update

    def spy(self, **kw):
        orig(self, **kw)
        seen.append(self.state["stage"])
    rp.ReplayWriter.update = spy
    try:
        rp.play(cfg, rp.load_episodes(src_log)[0][:2], tmp_path / "o", sleep=lambda s: None, draw_map=False)
    finally:
        rp.ReplayWriter.update = orig
    assert seen and all(s.startswith(rp.BANNER) for s in seen)


def test_play_loops_and_clears_out(src_log, tmp_path):
    cfg = load_config()
    out = tmp_path / "o"
    out.mkdir()
    (out / "episodes.jsonl").write_text('{"old": 1}\n', encoding="utf-8")
    keep = out / "other.txt"
    keep.write_text("x")
    rp.play(cfg, rp.load_episodes(src_log)[0], out, loops=2, sleep=lambda s: None, draw_map=False)
    lines = (out / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 16 and all("old" not in json.loads(x) for x in lines) and keep.exists()


def test_load_episodes_skips_bad(tmp_path, src_log):
    p = tmp_path / "e.jsonl"
    good = src_log.read_text(encoding="utf-8").splitlines()[:2]
    p.write_text("\n".join([good[0], "{깨짐", "[1,2]", '{"command": "x"}', "", good[1]]) + "\n", encoding="utf-8")
    eps, bad = rp.load_episodes(p)
    assert len(eps) == 2 and bad == 3


def test_scene_from_graph(src_log):
    cfg = load_config()
    ep = rp.load_episodes(src_log)[0][0]
    s = rp.scene_from_graph(cfg, ep["scene"])
    assert len(s.objects) == len(ep["scene"]["objects"])
    lap = next(o for o in s.objects if o.label == "laptop")
    assert lap.footprint_r == cfg["objects"]["laptop"]["footprint_r"]
    assert rp.scene_from_graph(cfg, None).objects == []


def test_out_dir_protection(tmp_path, src_log):
    cfg = load_config()
    assert rp.check_out_dir(cfg, src_log, src_log.parent) is not None
    live = Path(cfg["_root"]) / cfg["logging"]["dir"]
    assert rp.check_out_dir(cfg, src_log, live) is not None
    assert rp.check_out_dir(cfg, src_log, tmp_path / "ok") is None


def test_replay_main(src_log, tmp_path, capsys):
    before = _sha(src_log)
    out = tmp_path / "o"
    assert rp.main([str(src_log), "--out", str(out), "--last", "3", "--no-map"], sleep=lambda s: None) == 0
    assert len((out / "episodes.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    assert rp.main([str(tmp_path / "none.jsonl")]) == 2
    assert rp.main([str(src_log), "--out", str(src_log.parent)], sleep=lambda s: None) == 2
    assert rp.main([str(src_log), "--out", str(out), "--speed", "0"]) == 2
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert rp.main([str(empty), "--out", str(out)]) == 2
    assert _sha(src_log) == before


def test_replay_dashboard_reads_it(src_log, tmp_path):
    """대시보드 화면 구성 함수가 재생 폴더를 그대로 읽는다."""
    from leash_arm.dash import (
        build_view,
        count_all,
        load_dash_config,
        read_episodes,
        read_json,
    )
    out = tmp_path / "o"
    rp.play(load_config(), rp.load_episodes(src_log)[0], out, sleep=lambda s: None, draw_map=False)
    v = build_view(read_json(out / "state.json"), read_episodes(out / "episodes.jsonl"), load_dash_config(),
                   count_all(out / "episodes.jsonl"))
    assert v["ok"] and v["stage"].startswith(rp.BANNER) and v["metrics"]["시도"] == 8


# ═════════════ 리허설 기록 ═════════════
@pytest.fixture
def script():
    return rl.load_script()


def test_script_valid(script):
    assert sum(s["budget_s"] for s in script["segments"]) == 180
    demos = rl.planned_demos(script)
    assert demos == ["D1", "D2", "D3", "D4", "D7", "D6"]
    assert next(s for s in script["segments"] if s["id"] == "hand").get("needs_camera") is True


def test_script_bad(tmp_path, script):
    s = copy.deepcopy(script)
    s["total_budget_s"] = 200
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(s, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="합"):
        rl.load_script(str(p))
    s = copy.deepcopy(script)
    s["segments"][1]["demos"] = ["D9"]
    p.write_text(yaml.safe_dump(s, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="모르는"):
        rl.load_script(str(p))


def _all_ok(script):
    return {d: True for d in rl.planned_demos(script)}


def test_evaluate(script):
    on_time = {s["id"]: s["budget_s"] for s in script["segments"]}
    assert rl.evaluate(script, on_time, _all_ok(script))["passed"]
    slow = dict(on_time, normal=60 + 11)
    r = rl.evaluate(script, slow, _all_ok(script))
    assert not r["passed"] and not r["in_time"] and r["segments"][1]["over_s"] == 11
    assert rl.evaluate(script, dict(on_time, normal=60 + 10), _all_ok(script))["in_time"]   # 허용 10초
    f = dict(_all_ok(script), D2=False)
    assert rl.evaluate(script, on_time, f)["failed"] == ["D2"]
    m = _all_ok(script)
    del m["D7"]
    assert rl.evaluate(script, on_time, m)["missing"] == ["D7"]
    sk = {k: v for k, v in _all_ok(script).items() if k != "D6"}
    r = rl.evaluate(script, on_time, sk, skip=("D6",))
    assert not r["failed"] and not r["missing"] and not r["passed"]                    # 뺐으면 완전 통과 아님
    sub = dict({k: v for k, v in _all_ok(script).items() if k != "D3"}, D5=True)
    r = rl.evaluate(script, on_time, sub, substitutions={"D3": "D5"})
    assert not r["missing"] and not r["passed"]


def test_streak():
    P, F = {"passed": True}, {"passed": False}
    assert rl.streak([]) == 0
    assert rl.streak([P, P, F, P, P, P]) == 3
    assert rl.streak([P, P, P, F]) == 0
    assert "충족" in rl.summary_line([P, P, P]) and "2/3" in rl.summary_line([F, P, P])


def test_run_interactive(script):
    clock = itertools.count(0, 25)                     # 구간마다 25초
    answers = ["", "", "", "", "", "",                 # 시작 + 구간 5개
               "y", "y", "D5", "y", "말이 겹침", "D3 대사 줄임", "y", "n", "그리퍼 미끄러짐", "", "y", "메모"]
    io = ScriptIO(answers)
    run = rl.run_interactive(script, io, clock=lambda: next(clock))
    assert run["total_s"] == 125 and run["in_time"]
    assert run["substitutions"] == {"D3": "D5"} and run["results"]["D5"] is True
    assert run["failed"] == ["D7"] and not run["passed"]
    assert run["notes"]["D7"]["원인"] == "그리퍼 미끄러짐" and run["notes"]["D3"]["수정"] == "D3 대사 줄임"
    assert run["memo"] == "메모"
    assert "⚠" in io.text                               # numbers 구간 20초 < 25초 → 초과 표시


def test_rehearsal_tool(tmp_path, script, capsys):
    spec = importlib.util.spec_from_file_location("reh", ROOT / "tools" / "rehearsal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    log = tmp_path / "r.jsonl"
    ok_answers = [""] * 6 + ["y"] * 6 + [""]
    for _ in range(3):
        assert mod.main([], io=ScriptIO(ok_answers), log_path=log) == 0
    assert "충족" in capsys.readouterr().out
    assert mod.main(["--skip", "D6"], io=ScriptIO([""] * 6 + ["y"] * 5 + [""]), log_path=log) == 1
    assert mod.main(["--status"], log_path=log) == 0
    assert "0/3" in capsys.readouterr().out
    assert mod.main(["--skip", "D9"], log_path=log) == 2
    assert len(rl.load_runs(log)) == 4


def test_load_runs_skips_bad(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text('{"passed": true}\n깨짐\n{"passed": true}\n', encoding="utf-8")
    assert rl.streak(rl.load_runs(p)) == 2
    assert rl.load_runs(tmp_path / "none") == []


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
