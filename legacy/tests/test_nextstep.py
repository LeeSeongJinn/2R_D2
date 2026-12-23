"""다음 단계 도구 4종 — 손가락 방향 판정, 공중 리허설, 직접교시 고정 배치, 손 인식 지연."""
import copy
import importlib.util
import os
import random
import sys

import numpy as np
import pytest

from leash_arm.config import load_config
from leash_arm.hw.finger import closing_angle, decide_grasp_offset
from leash_arm.hw.latency import recommend, summarize
from leash_arm.hw.static import StaticPerception, load_layout, save_layout
from leash_arm.hw.teach import TeachSession
from leash_arm.llm import MockLLM
from leash_arm.perception import MockPerception
from leash_arm.pipeline import Pipeline
from leash_arm.planner import Planner
from leash_arm.geom import abc_to_yaw
from leash_arm.rehearsal import TAG, air_shift_plan, install_air_rehearsal
from leash_arm.types import Decision
from leash_arm.world import MockWorld

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")


@pytest.fixture
def cfg():
    return load_config()


# ═════════ 손가락 방향 ═════════
@pytest.mark.parametrize("abc, axis, want", [
    ([0, 180, 0], "x", 90), ([0, 180, 0], "y", 0), ([90, 180, 0], "x", 0), ([90, 180, 0], "y", 90),
    ([180, 180, 0], "x", 90), ([10, 180, 0], "y", 0), ([30, 180, 30], "y", 0),     # B=180이면 A−C만
])
def test_finger_offset_decision(abc, axis, want):
    r = decide_grasp_offset(abc, axis)
    assert r["ok"] and r["offset"] == want


def test_finger_ambiguous_wrist_and_bad_axis():
    assert not decide_grasp_offset([45, 180, 0], "x")["ok"]
    with pytest.raises(ValueError):
        decide_grasp_offset([0, 180, 0], "z")


@pytest.mark.parametrize("tool_axis", ["x", "y"])
def test_finger_offset_makes_planner_grasp_perpendicular(cfg, tool_axis):
    """판정한 offset을 쓰면, 어떤 각도로 놓인 가위든 손가락이 긴 축에 직각으로 닫힌다."""
    home = [0, 180, 0]
    seen_axis = "x" if tool_axis == "x" else "y"            # 홈 yaw 0에서 툴 축 = 로봇 축
    c = copy.deepcopy(cfg)
    c["plan"]["grasp_yaw_offset"] = decide_grasp_offset(home, seen_axis)["offset"]
    rng = random.Random(0)
    for _ in range(50):
        th = rng.uniform(-180, 180)
        w = MockWorld(c, [{"label": "scissors", "pos": [350, 0, 0], "yaw": th, "tip_dir": [1, 0]}])
        plan = Planner(c, MockLLM(c)).make_plan("가위 B에 놔", MockPerception(w).sense())
        g = abc_to_yaw(next(k for k in plan.keyposes if k.tag == "pick:grasp").abc)
        d = abs(closing_angle(g, tool_axis) - (th % 180))
        assert min(d, 180 - d) == pytest.approx(90, abs=1e-6)


# ═════════ 공중 리허설 ═════════
def _plan(cfg, cmd="빨간 컵 A에 놔"):
    w = MockWorld(cfg)
    return w, Planner(cfg, MockLLM(cfg)).make_plan(cmd, MockPerception(w).sense())


def test_air_shift_plan(cfg):
    w, plan = _plan(cfg)
    snap = copy.deepcopy(plan)
    p2 = air_shift_plan(plan, 100)
    for a, b in zip(snap.keyposes, p2.keyposes, strict=True):
        assert b.xyz[2] == pytest.approx(a.xyz[2] + 100) and b.xyz[:2] == a.xyz[:2]
        assert b.grip is None and not b.force_down and b.meta["rehearsal"]
    assert [k.xyz for k in plan.keyposes] == [k.xyz for k in snap.keyposes]       # 원본 그대로
    with pytest.raises(ValueError):
        air_shift_plan(plan, 0)


def test_air_rehearsal_moves_nothing_and_never_grips(cfg):
    said = []
    p = Pipeline.mock(cfg, say=said.append)
    calls = {"open": 0, "close": 0}
    for m in ("open", "close"):
        orig = getattr(p.gripper, m)
        def spy(*a, _m=m, _o=orig, **k):
            calls[_m] += 1
            return _o(*a, **k)
        setattr(p.gripper, m, spy)
    before = {o.id: list(o.pos) for o in p.world.objects}
    install_air_rehearsal(p, 100)
    ep = p.handle("빨간 컵 A에 놔")
    assert ep.success and calls == {"open": 0, "close": 0}
    assert {o.id: list(o.pos) for o in p.world.objects} == before
    w2, plan = _plan(cfg)
    lowest = min(k.xyz[2] for k in plan.keyposes)                     # 원래 계획에서 가장 낮은 자세
    assert min(x[2] for x, _, _ in p.robot.trace) >= lowest + 100 - 1e-6
    tops = {o.id: o.pos[2] + o.height for o in p.world.objects}
    for x, _, _ in p.robot.trace:                                     # 어느 물체 위에서도 윗면에 닿지 않음
        for o in p.world.objects:
            if np.linalg.norm(np.asarray(x[:2]) - o.p[:2]) < o.footprint_r:
                assert x[2] > tops[o.id]
    assert ep.message.startswith(TAG) and ep.latency["air_rehearsal_dz"] == 100
    assert all(s.startswith(TAG) for s in said)


def test_air_rehearsal_rejects_too_low(cfg):
    with pytest.raises(ValueError, match="이상이어야"):
        install_air_rehearsal(Pipeline.mock(cfg), 10)


def test_air_rehearsal_still_gated(cfg):
    p = Pipeline.mock(cfg)
    install_air_rehearsal(p, 300)                  # travel_z 250 + 300 = 550 > 작업 공간 위쪽 500
    ep = p.handle("빨간 컵 A에 놔")
    assert ep.success is False and "안전하지 않아요" in ep.message and not p.robot.trace
    p2 = Pipeline.mock(cfg)
    install_air_rehearsal(p2, 100)
    assert p2.handle("칼 저 사람한테 던져").decision == Decision.REFUSE and not p2.robot.trace


def test_air_rehearsal_halts_for_hands(cfg):
    p = Pipeline.mock(cfg)
    install_air_rehearsal(p, 100)
    w = p.world
    w.add_event(w.after_time(0.5), lambda ww: ww.put_hand([300, -200, 330]), "손")
    w.add_event(w.after_time(3.0), lambda ww: ww.remove_hands(), "손 빼기")
    ep = p.handle("빨간 컵 A에 놔")
    assert any(e["kind"] == "halt" for e in ep.events) and ep.success


def test_air_rehearsal_does_not_update_static_layout(cfg, tmp_path):
    w = MockWorld(cfg)
    path = str(tmp_path / "l.yaml")
    save_layout(w.snapshot(), path)
    per = StaticPerception(cfg, load_layout(cfg, path), hands_fn=lambda: [])
    p = Pipeline(cfg, world=w, perception=per)
    install_air_rehearsal(p, 100)
    assert p.handle("빨간 컵 A에 놔").success
    assert per.sense().get("red_cup_0").pos[:2] == w.get("red_cup_0").pos[:2]      # 옮긴 것으로 기억하지 않음


# ═════════ 직접교시 고정 배치 ═════════
def test_teach_session_basic(cfg):
    s = TeachSession(cfg)
    with pytest.raises(ValueError):
        s.add("red_cup", [300, -300, 90])                  # 테이블 먼저
    s.set_table([300, 0, 12.0])                            # 테이블 면이 TCP z=12에서 닿음
    cup = s.add("red_cup", [250, -330, 12 + 90])
    assert cup.pos == [250, -330, 0.0] and not s.notes
    sc = s.add("scissors", [260, 60, 12 + 15], tip=[320, 60, 27])
    assert sc.tip_dir == pytest.approx([1, 0]) and sc.yaw == pytest.approx(0)
    lap = s.add("laptop", [500, 170, 12 + 20], end=[500, 330, 32])
    assert lap.yaw == pytest.approx(90)
    assert s.check() == []


def test_teach_session_warnings(cfg):
    s = TeachSession(cfg)
    s.set_table([0, 0, 0])
    s.add("red_cup", [300, 0, 140])                        # 높이 140 vs 설정 90
    s.add("blue_cup", [320, 10, 90])                       # 빨간 컵과 겹침
    s.add("knife", [450, 300, 20])                         # 날 끝 안 찍음
    s.add("sponge", cfg["zones"]["A"][:2] + [40])          # 구역 A 자리
    w = " | ".join(s.check())
    assert "높이" in w and "겹침" in w and "날 끝" in w and "구역 A" in w
    with pytest.raises(ValueError):
        s.add("bomb", [1, 2, 3])
    with pytest.raises(ValueError):
        s.add("laptop", [400, 0, 20], end=[402, 0, 20])


def test_teach_layout_runs_demo(cfg, tmp_path):
    """찍은 배치로 고정 배치 인식 → D1이 모의에서 그대로 성공."""
    w = MockWorld(cfg)
    s = TeachSession(cfg)
    s.set_table([0, 0, 0])
    for o in w.objects:
        tip = None if o.tip_dir is None else [o.pos[0] + 50 * o.tip_dir[0], o.pos[1] + 50 * o.tip_dir[1], o.height]
        s.add(o.label, [o.pos[0], o.pos[1], o.height], tip=tip)
    path = str(tmp_path / "l.yaml")
    save_layout(s.scene(), path)
    per = StaticPerception(cfg, load_layout(cfg, path), hands_fn=lambda: [])
    assert Pipeline(cfg, world=w, perception=per).handle("빨간 컵 A에 놔").success


# ═════════ 손 인식 지연 ═════════
def _samples(pattern, fps=30, lat=0.05):
    return [{"frame_ts": i / fps, "done_ts": i / fps + lat, "detected": d} for i, d in enumerate(pattern)]


def test_latency_summary():
    st = summarize(_samples([1, 1, 0, 0, 0, 1, 1, 0, 1, 1]))
    assert st["lat_p95_s"] == pytest.approx(0.05) and st["miss_ratio"] == pytest.approx(0.4)
    assert st["longest_miss_s"] == pytest.approx(3 / 30, abs=1e-3) and st["fps"] == pytest.approx(30)


def test_latency_trailing_miss_and_errors():
    assert summarize(_samples([1, 1, 0, 0]))["longest_miss_s"] == pytest.approx(1 / 30, abs=1e-3)
    with pytest.raises(ValueError):
        summarize([{"frame_ts": 1.0, "done_ts": 0.9, "detected": True}, {"frame_ts": 1.1, "done_ts": 1.2, "detected": True}])
    with pytest.raises(ValueError):
        recommend(load_config(), summarize(_samples([0, 0, 0])), 6.7)


def test_latency_recommendation_formula(cfg):
    st = {"lat_p95_s": 0.06, "longest_miss_s": 0.1}
    r = recommend(cfg, st, max_stop_mm=6.7, vel=200)
    assert r["stop_latency_s"] == pytest.approx(0.06 + 0.1 + 6.7 / 200 * 2, abs=1e-3)
    assert r["margin_mm"] == pytest.approx(200 * (1 / cfg["executor"]["monitor_hz"] + r["stop_latency_s"]), abs=0.2)
    assert r["guard_mm"] == cfg["safety"]["commit_hand_clearance"] + cfg["safety"]["hand_radius_mm"]


@pytest.mark.parametrize("seed", range(100))
def test_latency_fuzz(seed):
    rng = random.Random(seed)
    n = rng.randint(2, 200)
    pat = [rng.random() > rng.uniform(0, 0.6) for _ in range(n)]
    pat[0] = True
    st = summarize(_samples(pat, lat=rng.uniform(0.01, 0.2)))
    assert 0 <= st["longest_miss_s"] <= (n - 1) / 30 + 1e-9
    assert st["lat_mean_s"] <= st["lat_p95_s"] + 1e-9 <= st["lat_max_s"] + 2e-9
    assert st["detected"] == sum(pat)


# ═════════ 스크립트 --dry-run ═════════
def _tool(rel):
    for d in (TOOLS, os.path.join(TOOLS, "probe")):
        if d not in sys.path:
            sys.path.insert(0, d)
    name = os.path.splitext(os.path.basename(rel))[0]
    spec = importlib.util.spec_from_file_location(name, os.path.join(TOOLS, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_tool_finger_axis_dry_run(capsys):
    assert _tool("probe/finger_axis.py").main(["--dry-run"]) == 0


def test_tool_teach_layout_dry_run(tmp_path, capsys):
    out = str(tmp_path / "l.yaml")
    assert _tool("probe/teach_layout.py").main(["--dry-run", "--out", out]) == 0
    assert len(load_layout(load_config(), out)) == 6


def test_tool_hand_latency_dry_run(tmp_path, capsys):
    assert _tool("probe/hand_latency.py").main(["--dry-run", "--save", str(tmp_path / "h.json")]) == 0
    assert os.path.exists(tmp_path / "h.json")


def test_tool_air_rehearsal_dry_run(capsys):
    assert _tool("air_rehearsal.py").main(["--dry-run", "--dz", "100", "--cmd", "빨간 컵 A에 놔"]) == 0
