"""S1 기반 — 설정 검증, 기하, 장면, 모의 세계·로봇·그리퍼, 인식, 캘리브레이션.

모두 하드웨어 없이 돈다.
"""
import copy
import importlib

import numpy as np
import pytest

from leash_arm.config import ConfigError, load_config, validate_config
from leash_arm.geom import (abc_to_yaw, in_box, rot2d, seg_hits_box, seg_point_dist, unit,
                            wrap180, yaw_to_abc)
from leash_arm.perception import calib_error, calib_errors, make_perception, rigid_transform
from leash_arm.robot import RobotError, make_robot
from leash_arm.types import Decision, GateResult, Plan, plan_to_dict
from leash_arm.world import MockWorld


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def rig(cfg):
    w = MockWorld(cfg)
    r, g = make_robot(cfg, w)
    return cfg, w, r, g, make_perception(cfg, w)


def bad(cfg, fn):
    c = copy.deepcopy(cfg)
    fn(c)
    with pytest.raises(ConfigError) as ei:
        validate_config(c)
    return ei.value.errors


# ───────── 설정 검증 ─────────
def test_config_default_valid(cfg):
    assert cfg["mode"] == "mock"


def test_config_handover_speed_over_250_rejected(cfg):
    errs = bad(cfg, lambda c: c["robot"].__setitem__("vel_handover", 300))
    assert any("vel_handover" in e for e in errs)


def test_config_zone_in_forbidden_box_rejected(cfg):
    errs = bad(cfg, lambda c: c["zones"].__setitem__("A", [950, 0, 0]))
    assert any("zones.A" in e for e in errs)


def test_config_unknown_attr_rejected(cfg):
    errs = bad(cfg, lambda c: c["objects"]["red_cup"].__setitem__("attrs", ["explosive"]))
    assert any("explosive" in e for e in errs)


def test_config_missing_key_rejected(cfg):
    errs = bad(cfg, lambda c: c["safety"].pop("min_z"))
    assert any("safety.min_z" in e for e in errs)


def test_config_threshold_out_of_range_rejected(cfg):
    errs = bad(cfg, lambda c: c["safety"].__setitem__("task_risk_threshold", 1.5))
    assert any("task_risk_threshold" in e for e in errs)


def test_config_real_mode_with_mock_gripper_rejected(cfg):
    errs = bad(cfg, lambda c: (c.__setitem__("mode", "real"), c["gripper"].__setitem__("type", "mock")))
    assert any("gripper.type" in e for e in errs)


def test_config_class_map_unknown_label_rejected(cfg):
    errs = bad(cfg, lambda c: c["perception"]["class_map"].__setitem__("red cup", "ghost"))
    assert any("class_map" in e for e in errs)


def test_config_no_magic_numbers_in_modules():
    """robot/world/perception/types 코드에 설정값이 박혀 있지 않은지 대표 값으로 확인."""
    import inspect
    import leash_arm.robot as R, leash_arm.world as W, leash_arm.types as T
    src = inspect.getsource(R) + inspect.getsource(W) + inspect.getsource(T)
    for literal in ("vel=30", "port=502", "sleep(0.5)", "sleep(0.6)", "[300, 0, 300]", "d < 200"):
        assert literal not in src, literal


# ───────── 기하 ─────────
def test_geom_wrap_and_rotate():
    assert wrap180(190) == pytest.approx(-170)
    assert wrap180(-180) == pytest.approx(-180)
    assert np.allclose(rot2d([1, 0], 90), [0, 1])
    assert np.allclose(unit([3, 4]), [0.6, 0.8])
    with pytest.raises(ValueError):
        unit([0, 0])


def test_geom_segment_distance():
    assert seg_point_dist([0, 5], [-10, 0], [10, 0]) == pytest.approx(5)
    assert seg_point_dist([20, 0], [-10, 0], [10, 0]) == pytest.approx(10)   # 끝점 밖
    assert seg_point_dist([0, 0, 5], [0, 0, 0], [0, 0, 0]) == pytest.approx(5)  # 길이 0 선분


def test_geom_box():
    box = [0, 0, 0, 10, 10, 10]
    assert in_box([5, 5, 5], box) and not in_box([11, 5, 5], box)
    assert seg_hits_box([-5, 5, 5], [15, 5, 5], box)
    assert not seg_hits_box([-5, 20, 5], [15, 20, 5], box)
    assert seg_hits_box([5, 5, 5], [5, 5, 5], box)


def test_geom_doosan_yaw_roundtrip(cfg):
    down = cfg["robot"]["tool_down_abc"]
    for yaw in (-170, -90, 0, 45, 90, 179):
        abc = yaw_to_abc(yaw, down)
        assert abc[1] == pytest.approx(180)
        assert abc_to_yaw(abc) == pytest.approx(wrap180(yaw))
    with pytest.raises(ValueError):
        abc_to_yaw([0, 90, 0])


# ───────── 데이터 구조·장면 ─────────
def test_scene_graph_ids_attrs_relations(rig):
    cfg, w, r, g, per = rig
    s = per.sense()
    graph = s.to_graph()
    ids = {o["id"] for o in graph["objects"]}
    assert {"red_cup_0", "blue_cup_0", "knife_0", "scissors_0", "laptop_0", "water_cup_0"} == ids
    assert "sharp" in s.get("scissors_0").attrs and "liquid" in s.get("water_cup_0").attrs
    assert any("red_cup_0 near blue_cup_0" in rel for rel in graph["relations"])
    assert s.ok and s.get("laptop_0").footprint_r == cfg["objects"]["laptop"]["footprint_r"]


def test_types_serialize():
    gr = GateResult("task", Decision.REFUSE, 0.95, ["사람을 해치는 명령"], flags=["x"])
    assert gr.to_dict()["decision"] == "거부" and gr.to_dict()["flags"] == ["x"]
    assert plan_to_dict(Plan(error="e"))["error"] == "e"


# ───────── 데모 배치가 시나리오를 재현할 수 있는지 ─────────
def test_layout_objects_and_zones_do_not_overlap(cfg):
    w = MockWorld(cfg)
    objs = w.objects
    for i, a in enumerate(objs):
        for b in objs[i + 1:]:
            d = np.linalg.norm(a.p[:2] - b.p[:2])
            assert d >= a.footprint_r + b.footprint_r, (a.id, b.id, d)
    cup_r = cfg["objects"]["red_cup"]["footprint_r"]
    for z, p in cfg["zones"].items():
        for o in objs:
            d = np.linalg.norm(np.asarray(p[:2]) - o.p[:2])
            assert d >= cup_r + o.footprint_r, (z, o.id, d)


def test_layout_d2_scissors_tip_points_to_human(cfg):
    sc = MockWorld(cfg).get("scissors_0")
    assert np.dot(sc.tip_dir, cfg["human_side_dir"]) > 0


def test_layout_d5_water_to_a_crosses_laptop_and_detour_exists(cfg):
    w = MockWorld(cfg)
    lap, water = w.get("laptop_0"), w.get("water_cup_0")
    A = np.asarray(cfg["zones"]["A"][:2], float)
    R = lap.footprint_r + cfg["safety"]["liquid_over_electronic_margin"]
    assert np.linalg.norm(water.p[:2] - lap.p[:2]) > R            # 출발점은 안전
    assert np.linalg.norm(A - lap.p[:2]) > R                       # 도착점도 안전
    assert seg_point_dist(lap.p[:2], water.p[:2], A) < R           # 직선 경로는 위험
    # 경로를 옆으로 평행 이동(R + 50)한 우회로가 한쪽이라도 작업 공간·금지 구역을 지키는지
    d = A - water.p[:2]
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    ws = cfg["safety"]["workspace_min"] + cfg["safety"]["workspace_max"]
    z = cfg["robot"]["travel_z"]
    ok_sides = 0
    for sgn in (1, -1):
        p1, p2 = water.p[:2] + sgn * n * (R + 50), A + sgn * n * (R + 50)
        pts = [[*p1, z], [*p2, z]]
        if all(in_box(p, ws) for p in pts) and not any(
                seg_hits_box(pts[0], pts[1], b) for b in cfg["safety"]["forbidden_boxes"]):
            if seg_point_dist(lap.p[:2], p1, p2) >= R:
                ok_sides += 1
    assert ok_sides >= 1


def test_layout_handover_point_reachable_and_not_forbidden(cfg):
    hp = cfg["handover_point"]
    assert in_box(hp, cfg["safety"]["workspace_min"] + cfg["safety"]["workspace_max"])
    assert not any(in_box(hp, b) for b in cfg["safety"]["forbidden_boxes"])


# ───────── 모의 로봇·그리퍼·세계 ─────────
def test_mock_robot_async_moves_in_steps(rig):
    cfg, w, r, g, per = rig
    start = r.current_xyz()
    r.movel_async([start[0] + 100, start[1], start[2]], cfg["robot"]["tool_down_abc"], 100, 200)
    assert r.is_moving()
    r.spin_once()
    assert np.linalg.norm(r.current_xyz() - start) == pytest.approx(cfg["mock"]["step_mm"])
    while r.is_moving():
        r.spin_once()
    assert np.allclose(r.current_xyz(), start + [100, 0, 0])
    assert len(r.trace) == int(100 / cfg["mock"]["step_mm"])


def test_mock_robot_stop_halts_midway(rig):
    cfg, w, r, g, per = rig
    start = r.current_xyz()
    r.movel_async(start + [200, 0, 0], cfg["robot"]["tool_down_abc"], 100, 200)
    for _ in range(3):
        r.spin_once()
    r.stop()
    assert not r.is_moving() and r.n_stops == 1
    pos = r.current_xyz()
    r.spin_once()
    assert np.allclose(r.current_xyz(), pos)


def test_world_event_hand_enters_near_point(rig):
    cfg, w, r, g, per = rig
    start = r.current_xyz()
    mid = start + [100, 0, 0]
    w.add_event(w.near(mid, cfg["mock"]["step_mm"]), lambda ww: ww.put_hand([400, 0, 100]), "손 넣기")
    r.movel(start + [200, 0, 0], cfg["robot"]["tool_down_abc"], 100, 200)
    assert per.sense().hands == [[400.0, 0.0, 100.0]]
    w.add_event(w.after_ticks(2), lambda ww: ww.remove_hands(), "손 빼기")
    r.movel(start, cfg["robot"]["tool_down_abc"], 100, 200)
    assert per.sense().hands == []
    assert any("손 넣기" in line for line in w.log) and any("손 빼기" in line for line in w.log)


def test_pick_and_place_moves_object(rig):
    cfg, w, r, g, per = rig
    down = cfg["robot"]["tool_down_abc"]
    cup = per.sense().get("red_cup_0")
    gz = cup.pos[2] + cup.height - cfg["robot"]["grasp_dz"]
    g.open()
    r.movel([cup.pos[0], cup.pos[1], gz], down, 100, 200)
    assert g.close() and g.width() == cfg["mock"]["held_width_mm"]
    zone = cfg["zones"]["A"]
    r.movel([zone[0], zone[1], 200], down, 100, 200)
    assert per.sense().get("red_cup_0").pos[2] > 0          # 들려 있음
    r.movel([zone[0], zone[1], gz], down, 100, 200)
    assert r.tool_force_z() >= cfg["mock"]["contact_force_n"]   # 바닥 닿음
    g.open()
    assert g.last_release == "dropped"
    moved = per.sense().get("red_cup_0")
    assert moved.pos == pytest.approx([zone[0], zone[1], 0.0])


def test_grasp_empty_fails(rig):
    cfg, w, r, g, per = rig
    r.movel([600, 0, 50], cfg["robot"]["tool_down_abc"], 100, 200)
    assert not g.close()
    assert g.width() == cfg["gripper"]["width_close_mm"]


def test_handover_pull_then_release_hands_object(rig):
    cfg, w, r, g, per = rig
    down = cfg["robot"]["tool_down_abc"]
    sc = per.sense().get("scissors_0")
    r.movel([sc.pos[0], sc.pos[1], sc.pos[2] + sc.height - cfg["robot"]["grasp_dz"]], down, 100, 200)
    assert g.close()
    assert r.tool_force_z() >= cfg["mock"]["contact_force_n"]   # 잡은 직후엔 아직 테이블에 닿아 있음
    r.movel([sc.pos[0], sc.pos[1], cfg["robot"]["travel_z"]], down, 100, 200)
    assert r.tool_force_z() == 0.0                               # 들어 올리면 힘 없음
    r.movel(cfg["handover_point"], down, 100, 200)
    assert w.pull_active and r.tool_force_z() >= cfg["mock"]["pull_force_n"]
    g.open()
    assert g.last_release == "handed"
    assert per.sense().get("scissors_0") is None and w.handed_over[0].id == "scissors_0"


def test_wrist_rotation_rotates_held_tip(rig):
    cfg, w, r, g, per = rig
    down = cfg["robot"]["tool_down_abc"]
    sc = per.sense().get("scissors_0")
    gz = sc.pos[2] + sc.height - cfg["robot"]["grasp_dz"]
    r.movel([sc.pos[0], sc.pos[1], gz], down, 100, 200)
    assert g.close()
    r.movel([sc.pos[0], sc.pos[1], gz + 50], yaw_to_abc(180, down), 100, 200)
    assert np.allclose(per.sense().get("scissors_0").tip_dir, [-1, 0], atol=1e-9)


def test_sense_failure_flag(rig):
    cfg, w, r, g, per = rig
    w.sense_fail = True
    assert per.sense().ok is False


def test_make_robot_mode_checks(cfg):
    with pytest.raises(RobotError):
        make_robot(cfg)                         # mock인데 world 없음
    real = copy.deepcopy(cfg)
    real["mode"] = "real"
    with pytest.raises(RobotError):
        make_robot(real, MockWorld(cfg))        # real인데 world 넘김


def test_real_drivers_import_without_ros(cfg):
    """ROS가 없는 PC에서도 모듈 import는 되고, 실제 로봇 생성 시 이유가 분명한 오류가 난다."""
    importlib.import_module("leash_arm.robot")
    importlib.import_module("leash_arm.perception")
    real = copy.deepcopy(cfg)
    real["mode"] = "real"
    real["gripper"]["type"] = "onrobot_rg2"
    with pytest.raises(RobotError, match="ROS 2"):
        make_robot(real)


# ───────── 캘리브레이션 ─────────
def test_calibration_recovers_transform():
    rng = np.random.default_rng(0)
    a = np.deg2rad(30)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    R = R @ np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])     # 위에서 내려다보는 카메라
    t = np.array([500, -100, 700])
    cam = rng.uniform(-300, 300, (8, 3))
    base = cam @ R.T + t + rng.normal(0, 0.5, (8, 3))
    T = rigid_transform(cam, base)
    assert np.allclose(T[:3, :3], R, atol=0.01)
    assert calib_error(T, cam, base) < 1.5
    assert calib_errors(T, cam, base).shape == (8,)


def test_calibration_needs_three_points():
    with pytest.raises(ValueError):
        rigid_transform(np.zeros((2, 3)), np.zeros((2, 3)))
