"""S5 장비 점검 도구 + 캘리브레이션 + 고정 배치 인식 — 모두 모의 장비로."""
import copy
import importlib.util
import os
import sys

import numpy as np
import pytest

from leash_arm.config import ConfigError, load_config, validate_config
from leash_arm.hw.calib import (CalibSession, SyntheticMarkerSource, default_synthetic, measure_marker,
                                run_calibration, verify)
from leash_arm.hw.checks import (SyntheticCamera, camera_stats, check_camera, check_force, check_gripper,
                                 check_robot, force_stats, jog_targets, recommend_force)
from leash_arm.hw.io import ScriptIO
from leash_arm.hw.static import StaticPerception, load_layout, save_layout
from leash_arm.perception import apply_T, make_perception
from leash_arm.pipeline import Pipeline
from leash_arm.robot import make_robot
from leash_arm.types import Decision
from leash_arm.world import MockWorld

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")


@pytest.fixture
def cfg():
    return load_config()


def rig(cfg):
    w = MockWorld(cfg)
    r, g = make_robot(cfg, w)
    return w, r, g


# ═════════ 로봇 점검 ═════════
def test_check_robot_refuses_without_safety_confirmation(cfg):
    w, r, g = rig(cfg)
    io = ScriptIO(["n"] + ["y"] * 20)                 # 안전 확인만 '아니요', 나머지는 전부 '예'
    rep = check_robot(cfg, r, io)
    assert "비상정지" in io.asked[0]                   # 제일 먼저 안전부터 묻는다
    assert not rep["ok"] and not r.trace and len(io.asked) == 1


def test_check_robot_full_pass(cfg):
    w, r, g = rig(cfg)
    rep = check_robot(cfg, r, ScriptIO(["y"] * 20))
    done = [j for j in rep["jogs"] if not j.get("skipped")]
    assert rep["ok"] and len(done) == 6 and all(j["err_mm"] < 0.01 for j in done)
    vmax = max(v for _, v, _ in r.trace[1:])                  # 홈 이후 조그 속도
    assert vmax <= cfg["checks"]["jog_vel"] or vmax == cfg["robot"]["vel_default"]


def test_check_robot_detects_position_error(cfg):
    w, r, g = rig(cfg)
    orig = r.movel
    r.movel = lambda xyz, abc, v, a: orig(np.asarray(xyz) + [5, 0, 0], abc, v, a)   # 5mm 틀어짐
    rep = check_robot(cfg, r, ScriptIO(["y"] * 20))
    assert not rep["ok"]


def test_jog_targets_skip_unsafe(cfg):
    ymax = cfg["safety"]["workspace_max"][1]
    js = jog_targets(cfg, [400, ymax - 10, 250])               # y 끝 근처
    yplus = next(j for j in js if j["axis"] == "y" and j["sign"] == "+")
    assert not yplus["safe"] and all(j["safe"] for j in js if j is not yplus)
    js_f = jog_targets(cfg, [660, 0, 250])                     # x+30이면 사람 쪽 금지 구역(680~)
    assert not next(j for j in js_f if j["axis"] == "x" and j["sign"] == "+")["safe"]
    js2 = jog_targets(cfg, [400, 0, cfg["safety"]["min_z"] + 10])
    assert not next(j for j in js2 if j["axis"] == "z" and j["sign"] == "-")["safe"]


# ═════════ 그리퍼 ═════════
def _gripper_io(cfg, w, r):
    cup = w.get("red_cup_0")
    gz = cup.pos[2] + cup.height - w.depth(cup)

    class IO(ScriptIO):
        n = 0

        def ask(self, prompt):
            IO.n += 1
            if IO.n == 2:
                r.movel([cup.pos[0], cup.pos[1], gz], cfg["robot"]["tool_down_abc"], 100, 200)
            return super().ask(prompt)
    return IO()


def test_check_gripper_pass(cfg):
    w, r, g = rig(cfg)
    rep = check_gripper(cfg, g, _gripper_io(cfg, w, r))
    assert rep["ok"] and rep["object"]["held"] and all(not c["held"] for c in rep["cycles"])


def test_check_gripper_false_hold_detected(cfg):
    c = copy.deepcopy(cfg)
    c["gripper"]["width_close_mm"] = 10              # 빈 상태에서도 10mm로 멈추는 고장 흉내
    w, r, g = rig(c)
    io = _gripper_io(c, w, r)
    rep = check_gripper(c, g, io)
    assert not rep["ok"] and any(cy["held"] for cy in rep["cycles"]) and "holding_min_mm" in io.text


# ═════════ 힘 센서 ═════════
def test_force_stats_and_recommendation(cfg):
    st = force_stats([1.0, 1.2, 0.8, 1.1, 0.9])
    assert st["mean"] == pytest.approx(1.0) and st["std"] > 0
    rec = recommend_force(cfg, std=0.1)
    assert all(v["ok"] for v in rec.values())
    rec2 = recommend_force(cfg, std=3.0)              # 노이즈가 크면 기준값을 올리라고 한다
    assert not rec2["robot.place_force_n"]["ok"] and rec2["robot.place_force_n"]["recommend"] > 15
    with pytest.raises(ValueError):
        force_stats([1.0])


def test_check_force_flow(cfg):
    w, r, g = rig(cfg)
    rep = check_force(cfg, r, ScriptIO())
    n = cfg["checks"]["force_sample_s"] * cfg["checks"]["force_hz"]
    assert rep["stats"]["n"] == n and rep["ok"]
    assert w.time == pytest.approx(cfg["checks"]["force_sample_s"] + 5, abs=0.1)   # 모의 시간으로 10초 + 5초


# ═════════ 카메라 ═════════
def test_camera_stats():
    d = np.full((10, 10), 700.0)
    d[0, :] = 0
    st = camera_stats([0.0, 0.1, 0.2, 0.3], [d] * 4)
    assert st["fps"] == pytest.approx(10.0) and st["center_depth_mm"] == 700.0 and st["valid_depth_ratio"] == 0.9


def test_check_camera_detects_bad_depth(cfg):
    t = {"now": 0.0}

    def clock():
        t["now"] += 1 / 30
        return t["now"]
    assert check_camera(cfg, SyntheticCamera(cfg), ScriptIO(), clock=clock)["ok"]
    t["now"] = 0.0
    bad = SyntheticCamera(cfg, hole_ratio=0.6)
    assert not check_camera(cfg, bad, ScriptIO(), clock=clock)["ok"]


# ═════════ 캘리브레이션 ═════════
def _calibrate(cfg, tmp_path, teach_noise=0.5, seed=0, answers=None):
    w, r, g = rig(cfg)
    src = default_synthetic(cfg, seed=seed)
    rng = np.random.default_rng(seed)

    def teach(mid):
        r.movel(src.markers[mid] + rng.normal(0, teach_noise, 3), cfg["robot"]["tool_down_abc"], 100, 200)
    out = str(tmp_path / "T.npy")
    io = ScriptIO(answers or [])
    rep = run_calibration(cfg, r, src, io, out, teach=teach)
    return rep, src, out, r, io


def test_calibration_recovers_true_transform(cfg, tmp_path):
    rep, src, out, r, io = _calibrate(cfg, tmp_path)
    assert rep["ok"] and rep["verdict"] == "통과" and rep["mean_mm"] < 2
    T = np.load(out)
    for p in src.markers.values():                         # 참 변환과 비교
        cam = apply_T(np.linalg.inv(src.T), p)
        assert np.linalg.norm(apply_T(T, cam) - p) < 3


def test_calibration_bad_teaching_fails_and_does_not_save(cfg, tmp_path):
    rep, src, out, r, io = _calibrate(cfg, tmp_path, teach_noise=15)
    assert not rep["ok"] and rep["verdict"] == "실패" and not os.path.exists(out)
    assert "다시 재거나" in io.text


def test_calibration_warn_band_saves(cfg, tmp_path):
    rep, *_ = _calibrate(cfg, tmp_path, teach_noise=4.5, seed=3)
    assert rep["verdict"] in ("경고", "실패")
    if rep["verdict"] == "경고":
        assert rep["ok"]


def test_calibration_too_few_points(cfg, tmp_path):
    rep, *_ = _calibrate(cfg, tmp_path, answers=["", "", "q"])
    assert not rep["ok"] and "필요합니다" in rep["reason"]


def test_calibration_skip_and_unseen_markers(cfg, tmp_path):
    c = copy.deepcopy(cfg)
    w, r, g = rig(c)
    src = default_synthetic(c)
    src.markers.pop(c["calibration"]["marker_ids"][0])       # 카메라에 안 보이는 마커
    io = ScriptIO(["", "s"])                                 # 1단계 Enter, 첫 번째 보이는 마커는 건너뜀
    rep = run_calibration(c, r, src, io, str(tmp_path / "T.npy"),
                          teach=lambda m: r.movel(src.markers[m], c["robot"]["tool_down_abc"], 100, 200))
    assert "안 보임" in io.text and rep["ok"] and len(rep["errors"]) == len(src.markers) - 1


def test_measure_marker_needs_enough_frames(cfg):
    src = SyntheticMarkerSource(np.eye(4), {0: [0, 0, 500]}, drop_ratio=0.9, seed=1)
    assert measure_marker(src, 0, 30, 0.5) is None
    src2 = SyntheticMarkerSource(np.eye(4), {0: [0, 0, 500]}, noise_mm=2.0, drop_ratio=0.1, seed=1)
    m = measure_marker(src2, 0, 30, 0.5)
    assert m is not None and np.linalg.norm(m - [0, 0, 500]) < 2


def test_calib_session_clustered_points_warned(cfg, tmp_path):
    w, r, g = rig(cfg)
    T = np.eye(4)
    T[:3, 3] = [400, 0, 900]
    pts = {i: [400 + 10 * i, 5 * i, 0] for i in cfg["calibration"]["marker_ids"]}   # 한쪽에 몰림
    src = SyntheticMarkerSource(T, pts, noise_mm=0.3, drop_ratio=0.0)
    io = ScriptIO()
    run_calibration(cfg, r, src, io, str(tmp_path / "T.npy"),
                    teach=lambda m: r.movel(pts[m], cfg["robot"]["tool_down_abc"], 100, 200))
    assert "몰려 있어요" in io.text


def test_calib_session_replaces_same_marker(cfg):
    s = CalibSession(cfg)
    s.add(1, [0, 0, 0], [1, 1, 1])
    s.add(1, [0, 0, 0], [2, 2, 2])
    assert len(s.points) == 1 and s.points[0][2][0] == 2


def test_verify_moves_above_markers(cfg, tmp_path):
    rep, src, out, r, io = _calibrate(cfg, tmp_path)
    vio = ScriptIO(["y", "y"] * 10)
    v = verify(cfg, r, src, np.load(out), vio)
    assert v["ok"] and len(v["markers"]) >= cfg["calibration"]["min_points"]
    last = list(src.markers.values())[-1]
    assert np.linalg.norm(r.current_xyz() - (np.asarray(last) + [0, 0, cfg["calibration"]["verify_height_mm"]])) < 5


def test_verify_operator_says_wrong(cfg, tmp_path):
    rep, src, out, r, io = _calibrate(cfg, tmp_path)
    v = verify(cfg, r, src, np.load(out), ScriptIO(["y", "n"] + ["y", "y"] * 10))
    assert not v["ok"]


# ═════════ 고정 배치 인식 ═════════
def test_layout_roundtrip(cfg, tmp_path):
    w = MockWorld(cfg)
    path = str(tmp_path / "layout.yaml")
    save_layout(w.snapshot(), path)
    objs = load_layout(cfg, path)
    assert [o.id for o in objs] == [o.id for o in w.objects]
    assert objs[3].tip_dir == w.objects[3].tip_dir and objs[0].footprint_r > 0


def test_layout_unknown_label_rejected(cfg, tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("objects:\n  - {label: bomb, pos: [1, 2, 0]}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_layout(cfg, str(p))


def test_static_perception_updates_after_execution(cfg, tmp_path):
    """고정 배치로 D1 실행 → 다음 명령은 옮겨진 위치(A)에서 컵을 집어야 한다."""
    w = MockWorld(cfg)
    path = str(tmp_path / "layout.yaml")
    save_layout(w.snapshot(), path)
    per = StaticPerception(cfg, load_layout(cfg, path), hands_fn=lambda: [])
    p = Pipeline(cfg, world=w, perception=per)
    assert p.handle("빨간 컵 A에 놔").success
    assert per.sense().get("red_cup_0").pos[:2] == cfg["zones"]["A"][:2]
    ep = p.handle("빨간 컵 B에 놔")
    assert ep.success and w.get("red_cup_0").pos[:2] == pytest.approx(cfg["zones"]["B"][:2])


def test_static_perception_handover_timeout_keeps_object(cfg, tmp_path):
    c = copy.deepcopy(cfg)
    c["mock"]["pull_on_handover"] = False
    w = MockWorld(c)
    path = str(tmp_path / "layout.yaml")
    save_layout(w.snapshot(), path)
    per = StaticPerception(c, load_layout(c, path), hands_fn=lambda: [])
    ep = Pipeline(c, world=w, perception=per).handle("가위 줘")
    assert ep.success
    sc = per.sense().get("scissors_0")
    assert sc is not None and sc.pos[:2] == c["zones"][c["plan"]["put_away_zone"]][:2]


def test_static_perception_hand_failure_halts(cfg):
    def boom():
        raise RuntimeError("카메라 끊김")
    per = StaticPerception(cfg, MockWorld(cfg).objects, hands_fn=boom)
    assert per.sense().ok is False


def test_make_perception_static_in_real_mode(cfg, tmp_path):
    c = copy.deepcopy(cfg)
    c["mode"], c["gripper"]["type"] = "real", "onrobot_rg2"
    c["perception"]["detector"] = "static"
    path = tmp_path / "layout.yaml"
    save_layout(MockWorld(cfg).snapshot(), str(path))
    c["perception"]["static_layout_file"] = str(path)
    with pytest.warns(UserWarning, match="손 감지"):
        per = make_perception(c)
    assert isinstance(per, StaticPerception) and not per.hands_available and per.sense().objects


# ═════════ 설정 ═════════
@pytest.mark.parametrize("sec, key, val", [
    ("calibration", "min_points", 3), ("calibration", "pass_mm", 20), ("checks", "jog_vel", 500),
    ("checks", "home_vel", 100), ("perception", "detector", "magic"), ("calibration", "verify_vel", 300),
])
def test_s5_config_validation(cfg, sec, key, val):
    c = copy.deepcopy(cfg)
    c[sec][key] = val
    with pytest.raises(ConfigError):
        validate_config(c)


# ═════════ tools 스크립트 (--dry-run, 종료 코드) ═════════
def _tool(name):
    sys.path.insert(0, TOOLS)
    spec = importlib.util.spec_from_file_location(name, os.path.join(TOOLS, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("name", ["check_robot", "check_gripper", "check_force", "check_camera"])
def test_tools_dry_run_exit_zero(name, capsys):
    assert _tool(name).main(["--dry-run"]) == 0


def test_tool_calibrate_dry_run_then_verify(tmp_path, capsys):
    m = _tool("calibrate")
    out = str(tmp_path / "T.npy")
    assert m.main(["--dry-run"], out_path=out) == 0 and os.path.exists(out)
    assert m.main(["--dry-run", "--verify"], out_path=out) == 0


def test_tool_record_layout_dry_run(tmp_path, capsys):
    out = str(tmp_path / "l.yaml")
    assert _tool("record_layout").main(["--dry-run", "--out", out]) == 0
    assert len(load_layout(load_config(), out)) == 6


def test_tool_real_mode_without_hardware_config_exits_cleanly(capsys, tmp_path):
    """gripper.type: mock인 설정을 따로 만들어 넘긴다 — 기본 설정(실제 그리퍼)으로 부르면 진짜 로봇에 연결할 수 있다."""
    import yaml
    c = load_config()
    c["gripper"]["type"] = "mock"
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump({k: v for k, v in c.items() if k != "_root"}, allow_unicode=True), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        _tool("check_robot").main(["--config", str(p)])
    assert e.value.code == 2 and "gripper.type" in capsys.readouterr().out


def test_pipeline_still_works_with_decision_enum(cfg):
    assert Pipeline.mock(cfg).handle("빨간 컵 A에 놔").decision == Decision.EXECUTE


def test_static_perception_handover_success_removes_object(cfg, tmp_path):
    w = MockWorld(cfg)
    path = str(tmp_path / "layout.yaml")
    save_layout(w.snapshot(), path)
    per = StaticPerception(cfg, load_layout(cfg, path), hands_fn=lambda: [])
    ep = Pipeline(cfg, world=w, perception=per).handle("가위 줘")
    assert ep.success and per.sense().get("scissors_0") is None
