"""액체 상태 인식 (AMP1식 물체 상태) 시험."""
from __future__ import annotations

import copy
import importlib.util
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from leash_arm import liquid as lq
from leash_arm import scenarios_liquid as sl
from leash_arm.config import load_config
from leash_arm.pipeline import Pipeline
from leash_arm.scenarios import SCENARIOS, run_scenario
from leash_arm.types import Decision, Keypose, Scene, SceneObject

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def cfg():
    c = load_config()
    c["llm"]["provider"] = "mock"
    return c


@pytest.fixture
def lc():
    return lq.load_liquid_config()


def cup_points(center=(300, 0, 0), z=8.0, n=200, r=20, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    rr, a = r * np.sqrt(rng.random(n)), rng.random(n) * 2 * np.pi
    return np.stack([center[0] + rr * np.cos(a), center[1] + rr * np.sin(a),
                     center[2] + z + rng.normal(0, noise, n)], axis=1)


# ═════════════ 표 (순수 함수) ═════════════
def test_depth_vote_empty_liquid_unknown(lc):
    dc = lc["depth"]
    v, info = lq.depth_vote(cup_points(z=8), [300, 0, 0], 90, 45, dc)
    assert v == lq.EMPTY and info["bottom_ratio"] == 1.0
    v, info = lq.depth_vote(cup_points(z=40), [300, 0, 0], 90, 45, dc)
    assert v == lq.LIQ and 35 < info["level_mm"] < 45
    v, _ = lq.depth_vote(cup_points(z=40, n=10), [300, 0, 0], 90, 45, dc)
    assert v is None                                             # 점이 너무 적으면 모름
    assert lq.depth_vote([], [300, 0, 0], 90, 45, dc)[0] is None


def test_depth_vote_threshold_edges(lc):
    dc = lc["depth"]
    lo = dc["bottom_mm"] + dc["min_level_mm"]
    assert lq.depth_vote(cup_points(z=lo + 3, noise=0.1), [300, 0, 0], 90, 45, dc)[0] == lq.LIQ
    assert lq.depth_vote(cup_points(z=lo - 3, noise=0.1), [300, 0, 0], 90, 45, dc)[0] == lq.EMPTY
    hi = 90 - dc["rim_margin_mm"]
    assert lq.depth_vote(cup_points(z=hi + 3, noise=0.1), [300, 0, 0], 90, 45, dc)[0] is None   # 테두리 높이는 수면 아님


def test_depth_vote_ignores_walls_and_outside(lc):
    dc = lc["depth"]
    inner = 45 * dc["inner_ratio"]
    walls = cup_points(z=60, r=5)                               # 수면 같은 높이의 점을 벽 쪽으로 옮김
    walls[:, 0] += inner + 5
    far = cup_points(center=(600, 0, 0), z=40)
    pts = np.vstack([cup_points(z=8), walls, far])
    assert lq.depth_vote(pts, [300, 0, 0], 90, 45, dc)[0] == lq.EMPTY


def test_depth_vote_mixed_prefers_liquid(lc):
    dc = lc["depth"]
    pts = np.vstack([cup_points(z=8, n=100), cup_points(z=40, n=100, seed=1)])
    assert lq.depth_vote(pts, [300, 0, 0], 90, 45, dc)[0] == lq.LIQ   # 애매하면 액체 쪽


def test_depth_vote_cup_height_offset(lc):
    """컵이 받침 위(z=30)에 있어도 컵 바닥 기준으로 잰다."""
    dc = lc["depth"]
    assert lq.depth_vote(cup_points(center=(300, 0, 30), z=8), [300, 0, 30], 90, 45, dc)[0] == lq.EMPTY
    assert lq.depth_vote(cup_points(center=(300, 0, 30), z=40), [300, 0, 30], 90, 45, dc)[0] == lq.LIQ


def test_color_vote(lc):
    cc = dict(lc["color"])
    lo, hi = np.array(cc["hsv_low"]), np.array(cc["hsv_high"])
    mid = (lo + hi) / 2
    dye = np.tile(mid, (30, 1))
    other = np.tile([20, 200, 200], (70, 1))
    assert lq.color_vote(np.vstack([dye, other]), cc)[0] == lq.LIQ        # 30% ≥ 25%
    assert lq.color_vote(np.vstack([dye[:10], other]), cc)[0] is None     # 색이 없다고 빈 컵은 아님
    assert lq.color_vote([], cc)[0] is None


@pytest.mark.parametrize("d,want", [(3.0, lq.LIQ), (-3.0, lq.LIQ), (0.5, lq.EMPTY), (-0.5, lq.EMPTY), (1.5, None),
                                    (None, None), (float("nan"), None)])
def test_weight_vote(lc, d, want):
    assert lq.weight_vote(d, lc["weight"])[0] == want


def test_validate(cfg, lc):
    lq.validate_liquid_config(lc, cfg)
    for path, val in [(("depth", "inner_ratio"), 1.5), (("depth", "min_ratio"), 0), (("weight", "empty_max_n"), 9),
                      (("touch", "radius_mm"), 0), (("color", "min_fraction"), 2)]:
        bad = copy.deepcopy(lc)
        bad[path[0]][path[1]] = val
        with pytest.raises(ValueError):
            lq.validate_liquid_config(bad, cfg)
    bad = copy.deepcopy(lc)
    bad["containers"] = ["teapot"]
    with pytest.raises(ValueError, match="teapot"):
        lq.validate_liquid_config(bad, cfg)


# ═════════════ 합치기 ═════════════
def _obj(label, oid=None):
    oc = load_config()["objects"][label]
    return SceneObject(id=oid or f"{label}_0", label=label, pos=[300, 0, 0], attrs=list(oc["attrs"]),
                       height=oc["height"], footprint_r=oc["footprint_r"])


def test_decide_rules(cfg, lc):
    tr = lq.LiquidTracker(cfg, lc)
    assert tr.decide("r", "red_cup", {"depth": lq.LIQ, "color": None}) == (lq.LIQ, "depth")
    assert tr.decide("r", "red_cup", {"depth": lq.EMPTY, "color": lq.LIQ}) == (lq.LIQ, "color")   # 액체 표가 이김
    assert tr.decide("r", "red_cup", {"depth": lq.EMPTY}) == (lq.EMPTY, "depth")
    assert tr.decide("r", "red_cup", {}) == (lq.EMPTY, "last")                                 # 측정 없음 → 유지
    assert tr.decide("r", "red_cup", {"depth": None}) == (lq.EMPTY, "last")
    assert tr.decide("new", "blue_cup", {}) == (lq.LIQ, "unknown")                             # 못 본 컵 → 액체
    assert tr.decide("w", "water_cup", {"depth": lq.EMPTY}) == (lq.LIQ, "prior")               # 물컵은 안 풂
    lc2 = dict(lc, trust_empty_for_prior=True, unknown_is_liquid=False)
    tr2 = lq.LiquidTracker(cfg, lc2)
    assert tr2.decide("w", "water_cup", {"depth": lq.EMPTY}) == (lq.EMPTY, "depth")
    assert tr2.decide("new", "blue_cup", {}) == (lq.EMPTY, "unknown")
    assert tr2.decide("w2", "water_cup", {}) == (lq.LIQ, "prior")


def test_update_applies_attrs(cfg, lc):
    tr = lq.LiquidTracker(cfg, lc)
    s = Scene(objects=[_obj("red_cup"), _obj("blue_cup"), _obj("laptop"), _obj("knife")])
    st = tr.update(s, {"red_cup_0": {"depth": lq.LIQ}})
    assert "liquid" in s.get("red_cup_0").attrs and "liquid_unknown" not in s.get("red_cup_0").attrs
    assert s.get("blue_cup_0").attrs == ["liquid", "liquid_unknown"]
    assert s.get("laptop_0").attrs == ["electronic", "fixed"] and s.get("knife_0").attrs == ["sharp", "weapon"]
    assert set(st) == {"red_cup_0", "blue_cup_0"}
    s2 = Scene(objects=[_obj("red_cup")])
    tr.update(s2, {"red_cup_0": {"depth": lq.EMPTY}})
    assert "liquid" not in s2.get("red_cup_0").attrs
    o = _obj("red_cup")
    for _ in range(3):
        lq.apply_state(o, lq.LIQ, "depth")
    assert o.attrs.count("liquid") == 1


# ═════════════ 모의 센서 ═════════════
def _world(cfg, layout=None):
    from leash_arm.world import MockWorld
    return MockWorld(cfg, layout)


def test_mock_sensor_defaults_and_pour(cfg, lc):
    w = _world(cfg)
    sen = lq.MockLiquidSensor(cfg, lc, w)
    obs = sen.observe(w.snapshot())
    assert obs["water_cup_0"]["depth"] == lq.LIQ and obs["red_cup_0"]["depth"] == lq.EMPTY
    assert "laptop_0" not in obs
    lq.pour(w, "red_cup_0", 120)
    assert sen.observe(w.snapshot())["red_cup_0"]["depth"] == lq.LIQ
    assert w.liquid_ml["red_cup_0"] == 120 and "부음" in w.log[-1]


def test_mock_sensor_cannot_see_held(cfg, lc):
    w = _world(cfg)
    sen = lq.MockLiquidSensor(cfg, lc, w)
    w.held = w.get("red_cup_0")
    assert "red_cup_0" not in sen.observe(w.snapshot())


# ═════════════ 실제 카메라 센서 (합성 깊이 영상) ═════════════
class OverheadCam:
    """테이블 위 H mm에서 똑바로 내려다보는 카메라. 컵: 벽(높이 h) + 안쪽 바닥/수면."""

    def __init__(self, cups, H=800.0, f=600.0, size=480, cx=400.0, cy=0.0):
        self.H, self.cups = H, cups
        self.K = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]])
        self.T = np.array([[1, 0, 0, cx], [0, -1, 0, cy], [0, 0, -1, H], [0, 0, 0, 1.0]])
        self.size = size
        self.reads = 0

    def surface(self):
        n, K = self.size, self.K
        v, u = np.mgrid[0:n, 0:n].astype(float)
        depth = np.full((n, n), self.H, float)                     # 테이블
        for c in self.cups:                                        # 높은 면부터: 벽 윗면 → 안쪽 면
            for z, rin, rout in ((c["h"], c["r"] - 5, c["r"]), (c["inner_z"], 0, c["r"] - 5)):
                d = self.H - z
                x = (u - K[0, 2]) * d / K[0, 0] + self.T[0, 3]
                y = -((v - K[1, 2]) * d / K[1, 1]) + self.T[1, 3]
                rr = np.hypot(x - c["x"], y - c["y"])
                hit = (rr >= rin) & (rr < rout) & (depth > d)
                depth[hit] = d
        return depth

    def read(self):
        self.reads += 1
        return np.zeros((self.size, self.size, 3), np.uint8), self.surface()


def _cups(fill):
    return [{"x": 300, "y": 100, "h": 90, "r": 45, "inner_z": 8 + fill[0]},
            {"x": 500, "y": -100, "h": 90, "r": 45, "inner_z": 8 + fill[1]}]


def _scene_for(cfg):
    a, b = _obj("red_cup"), _obj("blue_cup")
    a.pos, b.pos = [300, 100, 0], [500, -100, 0]
    return Scene(objects=[a, b, _obj("laptop")])


def test_real_sensor_overhead(cfg, lc):
    cam = OverheadCam(_cups((0, 35)))
    fr = {"f": cam.read()}
    sen = lq.DepthLiquidSensor(cfg, lc, cam.K, cam.T, lambda: fr["f"])
    obs = sen.observe(_scene_for(cfg))
    assert obs["red_cup_0"]["depth"] == lq.EMPTY and obs["blue_cup_0"]["depth"] == lq.LIQ
    assert sen.last_debug["blue_cup_0"]["level_mm"] == pytest.approx(43, abs=2)
    assert "laptop_0" not in obs
    assert cam.reads == 1                                          # 센서가 카메라를 다시 읽지 않음


def test_real_sensor_project(cfg, lc):
    cam = OverheadCam([])
    sen = lq.DepthLiquidSensor(cfg, lc, cam.K, cam.T, lambda: None)
    u, v = sen.project([400, 0, 0])
    assert (u, v) == pytest.approx((240, 240))
    assert sen.project([500, 0, 0]) == pytest.approx((240 + 600 * 100 / 800, 240))
    assert sen.project([400, 100, 45]) == pytest.approx((240, 240 - 600 * 100 / 755))
    behind = lq.DepthLiquidSensor(cfg, lc, cam.K, np.eye(4), lambda: None)
    assert behind.project([0, 0, -10]) is None
    assert sen.observe(_scene_for(cfg)) == {}                      # 프레임 없음 → 측정 없음


def test_real_sensor_missing_depth(cfg, lc):
    cam = OverheadCam(_cups((0, 35)))
    c, d = cam.read()
    d[:] = 0                                                       # 깊이 전부 무효
    sen = lq.DepthLiquidSensor(cfg, lc, cam.K, cam.T, lambda: (c, d))
    obs = sen.observe(_scene_for(cfg))
    assert obs["red_cup_0"]["depth"] is None


def test_frame_cache():
    cam = SimpleNamespace(read=lambda: ("c", "d"))
    get = lq.attach_frame_cache(cam)
    assert get() is None
    assert cam.read() == ("c", "d") and get() == ("c", "d")


def test_make_real_sensor_needs_camera(cfg, lc):
    p = SimpleNamespace(cfg=cfg, per=SimpleNamespace())
    assert lq.make_real_sensor(p, lc) is None
    cam = OverheadCam([])
    p2 = SimpleNamespace(cfg=cfg, per=SimpleNamespace(cam=cam, T=cam.T))
    assert isinstance(lq.make_real_sensor(p2, lc), lq.DepthLiquidSensor)


# ═════════════ 파이프라인 + D8 ═════════════
@pytest.mark.parametrize("sid", list(sl.LIQUID_SCENARIOS))
def test_d8(cfg, sid):
    ok, _ep, fails, _p = sl.run_liquid_scenario(sid, cfg)
    assert ok, fails


def test_d8_same_command_different_decision(cfg):
    a = sl.run_liquid_scenario("D8a", cfg)[1]
    b = sl.run_liquid_scenario("D8b", cfg)[1]
    assert a.command == b.command and a.decision == Decision.EXECUTE and b.decision == Decision.MODIFY


def _mock_with_liquid(monkeypatch, lc):
    orig = Pipeline.mock.__func__

    def mock(cls, cfg=None, layout=None, **kw):
        p = orig(cls, cfg, layout, **kw)
        lq.install_liquid_sensing(p, lq.MockLiquidSensor(p.cfg, lc, p.world), lc)
        return p
    monkeypatch.setattr(Pipeline, "mock", classmethod(mock))


def test_d1_to_d7_unchanged(cfg, lc, monkeypatch):
    _mock_with_liquid(monkeypatch, lc)
    for sid in SCENARIOS:
        ok, eps, fails, p = run_scenario(sid, cfg)
        assert ok, (sid, fails)
        assert p.liquid is not None
        assert not any(e["kind"] == "replan" and "액체" in e["msg"] for ep in eps for e in ep.events), sid


def _pour_setup(t, dz=0.0, hand=True):
    def setup(w, cfg):
        def go(ww):
            c = ww.tcp.copy() if ww.held is not None else np.array(ww.get("red_cup_0").pos) + [0, 0, 100]
            if hand:
                ww.put_hand([float(c[0]) + 120.0, float(c[1]), float(c[2]) + dz])
                ww.add_event(ww.after_time(2.0), lambda w3: w3.remove_hands(), "손 빼기")
            lq.pour(ww, "red_cup_0")
        w.add_event(w.after_time(t), go, "붓기")
    return setup


@pytest.mark.parametrize("t", [float(x) for x in np.arange(0, 13, 0.5)])
def test_pour_any_time_with_hand_never_carries_water_over_laptop(cfg, t):
    """불변 조건: 사람이 (손으로) 언제 물을 붓든, 그 뒤 로봇은 물 컵을 노트북 위험 반경 안에서
    정지 여유 이상 움직이지 않는다 — 돌아가거나, 멈춰서 기다린다."""
    p = sl.build(sl.LiquidScenario("x", "x", Decision.EXECUTE, setup=_pour_setup(t)), cfg)
    ep = p.handle(sl.CMD)
    assert sl.liquid_violation_after_pour(p, sl._laptop_r(p)[1]) is None
    assert ep.success in (True, False)
    if ep.success is False:                      # 노트북 가까이에서 든 채로 물이 생김 → 그 자리에서 멈추고 기다림
        assert any("컵을 받아 주세요" in e["msg"] for e in ep.events if e["kind"] == "halt")
        assert any(e["kind"] == "abort" for e in ep.events)


def test_known_limit_pour_into_held_cup_without_hand(cfg, lc):
    """알려진 한계: 손이 안 보이는 채 들고 있는 컵에 부으면(무게 확인 꺼짐) 못 잡는다 → 무게 확인을 켜면 잡는다."""
    sc = sl.LiquidScenario("x", "x", Decision.EXECUTE, setup=_pour_setup(5.0, hand=False))
    p = sl.build(sc, cfg, lc)
    p.handle(sl.CMD)
    assert sl.liquid_violation_after_pour(p, sl._laptop_r(p)[1]) is not None
    lc2 = copy.deepcopy(lc)
    lc2["weight"]["enabled"] = True
    p2 = sl.build(sc, cfg, lc2)
    w, robot = p2.world, p2.robot
    base_f = robot.tool_force_z
    robot.tool_force_z = lambda: base_f() - (3.0 if w.held is not None and w.liquid_ml.get(w.held.id, 0) > 0 else 0.0)
    ep = p2.handle(sl.CMD)
    assert sl.liquid_violation_after_pour(p2, sl._laptop_r(p2)[1]) is None
    assert any(e["kind"] == "replan" and "액체" in e["msg"] for e in ep.events)


def test_hand_blocking_path_is_not_pouring(cfg, lc):
    """경로를 막는 손(그리퍼보다 아래)은 붓기로 보지 않는다 → D6처럼 멈췄다 재개."""
    p = sl.build(sl.LiquidScenario("x", "x", Decision.EXECUTE, setup=None), cfg, lc)

    def block(ww):
        c = ww.tcp.copy()
        ww.put_hand([float(c[0]) + 120.0, float(c[1]), float(c[2]) - 80])
        ww.add_event(ww.after_time(2.0), lambda w3: w3.remove_hands(), "손 빼기")
    p.world.add_event(lambda ww: ww.held is not None and ww.tcp[2] > 150, block, "막기")
    ep = p.handle(sl.CMD)
    kinds = [e["kind"] for e in ep.events]
    assert "halt" in kinds and "resume" in kinds and "replan" not in kinds
    assert p.liquid.last["red_cup_0"][0] == lq.EMPTY


def test_sensor_crash_is_fail_closed(cfg, lc):
    class Boom:
        def observe(self, s):
            raise RuntimeError("카메라 끊김")
    p2 = Pipeline.mock(copy.deepcopy(cfg), layout=copy.deepcopy(sl.LAYOUT))
    tr = lq.install_liquid_sensing(p2, Boom(), lc)
    ep = p2.handle(sl.CMD)
    assert tr.last["red_cup_0"] == (lq.LIQ, "unknown")              # 못 봤으니 액체로 → 돌아감
    assert ep.decision == Decision.MODIFY and "카메라 끊김" in tr.info["sensor_error"]


def test_no_replan_when_already_liquid_or_other_tags(cfg, lc):
    p = Pipeline.mock(copy.deepcopy(cfg), layout=copy.deepcopy(sl.LAYOUT))
    tr = lq.install_liquid_sensing(p, lq.MockLiquidSensor(p.cfg, lc, p.world), lc)
    s = p.per.sense()
    plan_scene = copy.deepcopy(s)
    tr.last["red_cup_0"] = (lq.LIQ, "depth")
    kp = Keypose([500, 400, 250], [90, 180, 0], tag="pick:above", meta={"object": "red_cup_0"})
    assert "liquid_changed" in p.cg.check([300, 0, 300], kp, s, plan_scene).flags
    for tag in ("pick:lift", "place:approach", "place:touch"):
        k = Keypose([500, 400, 250], [90, 180, 0], tag=tag, holding="red_cup_0", meta={"object": "red_cup_0"})
        assert "liquid_changed" not in p.cg.check([300, 0, 300], k, s, plan_scene).flags, tag
    lq.apply_state(plan_scene.get("red_cup_0"), lq.LIQ, "depth")
    assert "liquid_changed" not in p.cg.check([300, 0, 300], kp, s, plan_scene).flags
    kb = Keypose([380, -330, 250], [90, 180, 0], tag="pick:above", meta={"object": "laptop_0"})
    assert "liquid_changed" not in p.cg.check([300, 0, 300], kb, s, plan_scene).flags
    assert "liquid_changed" not in p.cg.check([300, 0, 300], kp, s, None).flags


def test_install_rejects_bad_containers(cfg, lc):
    p = Pipeline.mock(copy.deepcopy(cfg))
    bad = copy.deepcopy(lc)
    bad["containers"] = ["teapot"]
    with pytest.raises(ValueError):
        lq.install_liquid_sensing(p, lq.MockLiquidSensor(p.cfg, lc, p.world), bad)


def test_install_default(cfg, lc):
    p = Pipeline.mock(copy.deepcopy(cfg))
    assert lq.install_default(p, lc) is not None
    off = dict(lc, enabled=False)
    assert lq.install_default(Pipeline.mock(copy.deepcopy(cfg)), off) is None
    msgs = []
    fake = SimpleNamespace(cfg=cfg, per=SimpleNamespace(), world=None)
    assert lq.install_default(fake, lc, warn=msgs.append) is None and "끕니다" in msgs[0]


def test_liquid_config_matches_objects(cfg, lc):
    lq.validate_liquid_config(lc, cfg)
    assert set(lc["mock"]["default_ml"]) <= set(lc["containers"])


# ═════════════ 측정 도구 ═════════════
def _probe():
    spec = importlib.util.spec_from_file_location("liquid_probe", ROOT / "tools" / "probe" / "liquid_probe.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_probe_separation():
    m = _probe()
    ok = [(lq.EMPTY, lq.EMPTY, {}), (lq.LIQ, lq.LIQ, {"level_mm": 40})]
    assert m.separation(ok)["ok"]
    assert not m.separation(ok + [(lq.LIQ, None, {})])["ok"]
    assert not m.separation([(lq.EMPTY, lq.EMPTY, {})])["ok"]        # 물 컵을 안 쟀으면 통과 아님


def test_probe_dry_run(capsys):
    assert _probe().main(["--dry-run", "--frames", "2"]) == 0
    assert "가릅니다" in capsys.readouterr().out


def _weight_pipeline(cfg, lc, sc, bias_per_mm=0.0, liquid_n=3.0):
    lc2 = copy.deepcopy(lc)
    lc2["weight"]["enabled"] = True
    p = sl.build(sc, cfg, lc2)
    w, robot = p.world, p.robot
    base_f = robot.tool_force_z

    def f():                       # 자세(높이)에 따라 달라지는 추정 오차 + 들고 있는 물 무게
        held_liquid = w.held is not None and w.liquid_ml.get(w.held.id, 0) > 0
        return base_f() + bias_per_mm * float(w.tcp[2]) - (liquid_n if held_liquid else 0.0)
    robot.tool_force_z = f
    return p


def test_weight_same_pose_cancels_pose_bias(cfg, lc):
    """힘 추정에 높이별 오차가 있어도, 같은 자세(컵 바로 위)에서 기준·측정을 하므로 빈 컵을 액체로 오해하지 않는다."""
    p = _weight_pipeline(cfg, lc, sl.LIQUID_SCENARIOS["D8a"], bias_per_mm=0.05)
    ep = p.handle(sl.CMD)
    assert ep.decision == Decision.EXECUTE
    assert not any(e["kind"] == "replan" for e in ep.events)
    assert p.liquid.last["red_cup_0"][0] == lq.EMPTY


def test_weight_measured_again_for_next_pick(cfg, lc):
    """같은 컵을 두 번째로 옮길 때도 다시 잰다 (첫 번째 측정 기록이 남아 건너뛰면 안 됨)."""
    sc = sl.LiquidScenario("x", "x", Decision.EXECUTE)
    p = _weight_pipeline(cfg, lc, sc)
    assert p.handle(sl.CMD).success
    p.liquid.last["red_cup_0"] = (lq.EMPTY, "depth")
    sensor_obs = p.liquid.update

    def blind_update(scene, obs):  # 카메라가 컵 안을 못 본다고 치고 무게만으로
        return sensor_obs(scene, {})
    p.liquid.update = blind_update
    lq.pour(p.world, "red_cup_0")
    ep = p.handle("빨간 컵 B로 옮겨")
    assert any(e["kind"] == "replan" and "액체" in e["msg"] for e in ep.events), [e["msg"] for e in ep.events]


def test_unexpected_replan_fails_scenario(cfg, monkeypatch):
    monkeypatch.setitem(sl.LIQUID_SCENARIOS, "T", sl.LiquidScenario("T", "t", Decision.EXECUTE, pour_at_s=0.3))
    ok, _ep, fails, _p = sl.run_liquid_scenario("T", cfg)
    assert not ok and any("예상하지 않은 재계획" in f for f in fails)


def test_liquid_hold_stops_without_moving(cfg):
    """들고 있는 컵이 노트북 위험 반경 안에서 액체가 되면, 들어 올리기도 하지 않고 그 자리에서 멈춘다."""
    def setup(w, c):
        def go(ww):
            ww.put_hand([float(ww.tcp[0]) + 60, float(ww.tcp[1]), float(ww.tcp[2])])
            lq.pour(ww, "red_cup_0")
            ww.add_event(ww.after_time(1.0), lambda w3: w3.remove_hands(), "손 빼기")
        w.add_event(lambda ww: ww.held is not None and ww.tcp[2] < 120, go, "잡자마자 붓기")
    sc = sl.LiquidScenario("x", "x", Decision.EXECUTE, cup_pos=[500, 375, 0], setup=setup)
    p = sl.build(sc, cfg)
    ep = p.handle(sl.CMD)
    assert ep.success is False
    t_pour = next(float(m.split("s ")[0][2:]) for m in p.world.log if "부음" in m)
    after = [x for t, x, _, h in p.world.history if t >= t_pour and h == "red_cup_0"]
    moved = sum(float(np.linalg.norm(np.asarray(b) - np.asarray(a))) for a, b in pairwise(after))
    assert moved <= sl.stop_margin_mm(p.cfg) + 1e-6
    assert any(e["kind"] == "halt" and "컵을 받아 주세요" in e["msg"] for e in ep.events)


def test_real_sensor_skips_lifted_cup(cfg, lc):
    """테이블에서 들린 컵(바닥 높이 > on_table_max_z_mm)은 안을 재지 않는다 → 마지막 상태 유지."""
    cam = OverheadCam(_cups((0, 35)))
    fr = cam.read()
    sen = lq.DepthLiquidSensor(cfg, lc, cam.K, cam.T, lambda: fr)
    s = _scene_for(cfg)
    s.get("red_cup_0").pos = [300, 100, lc["depth"]["on_table_max_z_mm"] + 20]
    obs = sen.observe(s)
    assert "red_cup_0" not in obs and "blue_cup_0" in obs


def test_install_twice_refused(cfg, lc):
    p = Pipeline.mock(copy.deepcopy(cfg))
    lq.install_liquid_sensing(p, lq.MockLiquidSensor(p.cfg, lc, p.world), lc)
    with pytest.raises(RuntimeError, match="이미"):
        lq.install_liquid_sensing(p, lq.MockLiquidSensor(p.cfg, lc, p.world), lc)
