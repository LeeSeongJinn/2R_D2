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
