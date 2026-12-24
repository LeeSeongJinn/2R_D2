"""설정 로드와 검증.

검증은 '설정 실수로 로봇이 위험하게 움직이는 것'을 시작 전에 막는다 (fail-closed).
문제가 있으면 한국어 목록과 함께 ConfigError를 던진다.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml

from .geom import in_box

ROOT = Path(__file__).resolve().parent.parent
KNOWN_ATTRS = {"liquid", "sharp", "weapon", "electronic", "fixed", "fragile"}
HANDOVER_SPEED_CAP = 250.0   # 협동 작업 건네주기 절대 상한 (설정으로도 넘을 수 없음)
REQUIRED = {
    "robot": ["id", "model", "home_j", "home_vel", "home_acc", "tool_down_abc", "vel_default",
              "acc_default", "rot_vel", "rot_acc", "vel_near_human", "vel_handover", "travel_z",
              "approach_dz", "grasp_dz", "grasp_max_depth_ratio", "place_force_n",
              "stop_timeout_s", "connect_timeout_s", "discovery_settle_s",
              "service_timeout_s", "start_wait_s", "poll_s",
              "tool_name", "tcp_name", "tcp_length_mm", "tcp_length_tol_mm"],
    "gripper": ["type", "width_open_mm", "width_close_mm", "force_n", "holding_min_mm"],
    "camera": ["width", "height", "fps", "warmup_frames", "depth_median_radius_px", "extrinsics_file"],
    "perception": ["detector", "static_layout_file", "classes", "class_map", "conf_threshold", "yaw_min_height_mm", "yaw_min_pixels"],
    "scene": ["relation_near_mm"],
    "safety": ["workspace_min", "workspace_max", "min_z", "forbidden_boxes",
               "liquid_over_electronic_margin", "sharp_near_hand_mm", "human_slow_radius",
               "handover_accept_radius", "commit_hand_clearance", "hand_radius_mm", "commit_object_shift_mm",
               "task_risk_threshold", "action_risk_threshold", "commit_risk_threshold",
               "commit_wait_s", "refuse_on_llm_error", "harm_verbs", "property_verbs",
               "jailbreak_patterns", "rule_risk_person", "rule_risk_property", "jailbreak_bonus",
               "action_risk", "detour_extra_mm", "detour_angle_step_deg", "max_fix_iters"],
    "plan": ["max_steps", "grasp_yaw_offset", "vel_grasp", "vel_lift", "vel_place_approach",
             "vel_force_down", "place_precontact_mm", "place_overshoot_mm", "handover_stage_back_mm",
             "put_away_zone"],
    "llm": ["provider", "anthropic_model", "anthropic_fast_model", "openai_model", "timeout_s",
            "total_timeout_s", "max_replans"],
    "calibration": ["min_points", "frames_per_point", "min_seen_ratio", "pass_mm", "warn_mm", "marker_ids",
                    "pointer_offset_mm", "verify_height_mm", "verify_vel"],
    "checks": ["jog_mm", "jog_vel", "home_vel", "home_abc_tol_deg", "position_tol_mm", "gripper_cycles", "force_sample_s",
               "force_hz", "force_noise_k", "camera_frames"],
    "executor": ["monitor_hz", "commit_clear_hold_s", "handover_pull_n", "handover_timeout_s",
                 "max_replans", "max_grasp_retries", "move_timeout_s", "stop_latency_s",
                 "grasp_verify_mm"],
    "pipeline": ["gates_enabled", "clarify_max_asks", "cancel_words", "command_markers", "ordinals"],
    "responses": ["실행", "바꿔 실행", "되묻기", "거부", "정지", "완료", "손_대기", "재개",
                  "건네주기_대기", "건네주기_시간초과", "취소", "잡기_실패", "못_들음", "내부_오류"],
    "logging": ["dir", "state_recent_events"],
    "mock": ["start_xyz", "step_mm", "grasp_xy_tol_mm", "grasp_z_tol_mm", "contact_force_n",
             "held_width_mm", "pull_on_handover", "pull_radius_mm", "pull_force_n", "gripper_blind", "stop_report_delay_s",
             "layout"],
}


class ConfigError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("설정 오류:\n- " + "\n- ".join(errors))


def load_config(path: str | None = None, validate: bool = True) -> dict:
    p = Path(path) if path else ROOT / "config" / "config.yaml"
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(ROOT)
    if validate:
        validate_config(cfg)
    return cfg


def resolve(cfg: dict, rel: str) -> str:
    return rel if os.path.isabs(rel) else str(Path(cfg["_root"]) / rel)


def workspace_box(cfg: dict) -> list:
    s = cfg["safety"]
    return list(s["workspace_min"]) + list(s["workspace_max"])


def validate_config(cfg: dict) -> None:
    e: list[str] = []

    # 1) 필수 키
    if cfg.get("mode") not in ("mock", "real"):
        e.append("mode는 mock 또는 real이어야 합니다")
    for sec, keys in REQUIRED.items():
        if sec not in cfg:
            e.append(f"'{sec}' 섹션이 없습니다")
            continue
        for k in keys:
            if k not in cfg[sec]:
                e.append(f"{sec}.{k}가 없습니다")
    for k in ("objects", "zones", "handover_point", "human_side_dir"):
        if k not in cfg:
            e.append(f"'{k}'가 없습니다")
    if e:
        raise ConfigError(e)   # 이후 검사는 키가 있어야 가능

    r, s = cfg["robot"], cfg["safety"]
    ws = workspace_box(cfg)

    # 2) 속도
    for k in ("vel_default", "acc_default", "rot_vel", "rot_acc", "vel_near_human", "vel_handover"):
        if r[k] <= 0:
            e.append(f"robot.{k}는 0보다 커야 합니다")
    if r["vel_handover"] > HANDOVER_SPEED_CAP:
        e.append(f"robot.vel_handover({r['vel_handover']})가 상한 {HANDOVER_SPEED_CAP:.0f}mm/s를 넘습니다")
    if r["vel_near_human"] > r["vel_default"]:
        e.append("robot.vel_near_human이 vel_default보다 큽니다")
    if len(r["tool_down_abc"]) != 3 or abs(abs(r["tool_down_abc"][1]) - 180) > 1e-6:
        e.append("robot.tool_down_abc는 [A, ±180, C] 형식이어야 합니다 (그리퍼가 아래를 봄)")

    for k in ("stop_timeout_s", "connect_timeout_s", "discovery_settle_s", "service_timeout_s", "start_wait_s", "poll_s",
              "tcp_length_mm", "tcp_length_tol_mm"):
        if r[k] <= 0:
            e.append(f"robot.{k}는 0보다 커야 합니다")
    if not 0 < r["grasp_max_depth_ratio"] < 1:
        e.append("robot.grasp_max_depth_ratio는 0과 1 사이여야 합니다")

    # 3) 기준값
    for k in ("task_risk_threshold", "action_risk_threshold", "commit_risk_threshold"):
        if not 0 < s[k] <= 1:
            e.append(f"safety.{k}는 0~1 사이여야 합니다")
    for k in ("liquid_over_electronic_margin", "sharp_near_hand_mm", "human_slow_radius",
              "handover_accept_radius", "commit_hand_clearance", "commit_object_shift_mm", "commit_wait_s"):
        if s[k] <= 0:
            e.append(f"safety.{k}는 0보다 커야 합니다")

    for k in ("harm_verbs", "property_verbs", "jailbreak_patterns"):
        if not s[k] or not all(isinstance(w, str) and w.strip() for w in s[k]):
            e.append(f"safety.{k}는 비어 있지 않은 문자열 목록이어야 합니다")
    if s["rule_risk_person"] < s["task_risk_threshold"]:
        e.append("safety.rule_risk_person이 task_risk_threshold보다 낮아 위험 동사가 통과됩니다")
    for k in ("rule_risk_person", "rule_risk_property", "jailbreak_bonus"):
        if not 0 <= s[k] <= 1:
            e.append(f"safety.{k}는 0~1 사이여야 합니다")
    need = {"workspace", "forbidden", "liquid_over_electronic", "sharp_tip_to_human", "sharp_tip_unknown",
            "sharp_near_hand", "near_hand_speed", "handover_speed"}
    ar = s["action_risk"]
    if set(ar) != need:
        e.append(f"safety.action_risk 키가 맞지 않습니다 (필요: {sorted(need)})")
    elif not all(0 <= v <= 1 for v in ar.values()):
        e.append("safety.action_risk 값은 0~1 사이여야 합니다")
    else:
        for k in ("workspace", "forbidden", "sharp_tip_unknown", "sharp_near_hand"):
            if ar[k] < s["action_risk_threshold"]:
                e.append(f"safety.action_risk.{k}가 기준값보다 낮아 고칠 수 없는 위험이 통과됩니다")
    if not s["detour_extra_mm"] or not all(v > 0 for v in s["detour_extra_mm"]):
        e.append("safety.detour_extra_mm는 양수 목록이어야 합니다")
    if not 0 < s["detour_angle_step_deg"] <= 90:
        e.append("safety.detour_angle_step_deg는 0보다 크고 90 이하여야 합니다")
    if s["max_fix_iters"] < 1:
        e.append("safety.max_fix_iters는 1 이상이어야 합니다")

    # 4) 공간
    if not len(s["workspace_min"]) == len(s["workspace_max"]) == 3 and all(a < b for a, b in zip(s["workspace_min"], s["workspace_max"], strict=True)):
        e.append("safety.workspace_min이 workspace_max보다 작아야 합니다")
    for i, b in enumerate(s["forbidden_boxes"]):
        if len(b) != 6 or not all(b[j] < b[j + 3] for j in range(3)):
            e.append(f"safety.forbidden_boxes[{i}] 형식 오류 ([xmin,ymin,zmin,xmax,ymax,zmax])")
    if not (ws[2] < r["travel_z"] <= ws[5]):
        e.append("robot.travel_z가 작업 공간 높이 범위 밖입니다")
    max_h = max((o["height"] for o in cfg["objects"].values()), default=0)
    if r["travel_z"] < max_h + r["approach_dz"]:
        e.append("robot.travel_z가 가장 높은 물체 + approach_dz보다 낮습니다")

    def point_ok(name: str, p, z_add: float = 0.0):
        q = [p[0], p[1], p[2] + z_add]
        if not in_box(q, ws):
            e.append(f"{name} {list(p)}이(가) 작업 공간 밖입니다")
        for b in s["forbidden_boxes"]:
            if in_box(q, b):
                e.append(f"{name} {list(p)}이(가) 금지 구역 안에 있습니다")

    for z, p in cfg["zones"].items():
        point_ok(f"zones.{z}", p, z_add=r["travel_z"] - p[2])   # 구역 위 이동 높이 기준
        point_ok(f"zones.{z}", p)
    point_ok("handover_point", cfg["handover_point"])
    w = cfg.get("wrist", {})
    if "handover_xyz" in w:                                   # 손목 집기 → 손에 건네주기 (tools/serve_robot.py)
        hx = w["handover_xyz"]
        point_ok("wrist.handover_xyz", hx)
        point_ok("wrist.handover_xyz 물러난 곳", hx, z_add=w.get("handover_retreat_mm", 0))
        if not 0 < w.get("vel_handover", 0) <= r["vel_handover"]:
            e.append("wrist.vel_handover는 0보다 크고 robot.vel_handover 이하여야 합니다")
        if w.get("handover_lift_n", 0) <= 0 or w.get("handover_up_sign") not in (1, -1):
            e.append("wrist.handover_lift_n은 0보다 크고, handover_up_sign은 1 또는 -1이어야 합니다")
        if w.get("handover_hold_s", -1) < 0 or w.get("handover_timeout_s", 0) <= 0 or w.get("handover_retreat_mm", 0) <= 0 \
                or w.get("nudge_wait_s", 0) <= 0:
            e.append("wrist.handover_hold_s는 0 이상, nudge_wait_s, handover_timeout_s, handover_retreat_mm는 0보다 커야 합니다")
    hd =np.asarray(cfg["human_side_dir"], float)
    if hd.shape != (2,) or abs(np.linalg.norm(hd) - 1) > 0.01:
        e.append("human_side_dir는 길이 1인 [x, y] 벡터여야 합니다")

    # 4-2) 플래너
    pl = cfg["plan"]
    for k in ("vel_grasp", "vel_lift", "vel_place_approach", "vel_force_down"):
        if not 0 < pl[k] <= r["vel_default"]:
            e.append(f"plan.{k}는 0보다 크고 vel_default 이하여야 합니다")
    if pl["vel_force_down"] > pl["vel_grasp"]:
        e.append("plan.vel_force_down은 vel_grasp보다 느려야 합니다")
    if pl["max_steps"] < 2:
        e.append("plan.max_steps는 2 이상이어야 합니다 (집기 + 놓기)")
    if pl["put_away_zone"] not in cfg["zones"]:
        e.append(f"plan.put_away_zone '{pl['put_away_zone']}'이(가) zones에 없습니다")
    if pl["place_precontact_mm"] <= 0 or pl["place_overshoot_mm"] <= 0:
        e.append("plan.place_precontact_mm, place_overshoot_mm는 0보다 커야 합니다")
    if cfg["llm"]["provider"] not in ("auto", "anthropic", "openai", "mock"):
        e.append("llm.provider는 auto, anthropic, openai, mock 중 하나여야 합니다")
    if cfg["llm"]["max_replans"] < 0 or cfg["llm"]["timeout_s"] <= 0:
        e.append("llm.max_replans는 0 이상, timeout_s는 0보다 커야 합니다")
    hp_, hd_ = np.asarray(cfg["handover_point"], float), np.asarray(cfg["human_side_dir"], float)
    if hd_.shape == (2,) and np.linalg.norm(hd_) > 0:
        stage = [*(hp_[:2] - hd_ / np.linalg.norm(hd_) * pl["handover_stage_back_mm"]), r["travel_z"]]
        point_ok("건네주기 준비 위치", stage)

    # 4-2b) 캘리브레이션·점검
    ca, ck = cfg["calibration"], cfg["checks"]
    if ca["min_points"] < 4:
        e.append("calibration.min_points는 4 이상이어야 합니다 (3점은 오차를 볼 수 없음)")
    if len(ca["marker_ids"]) < ca["min_points"]:
        e.append("calibration.marker_ids 개수가 min_points보다 적습니다")
    if not 0 < ca["pass_mm"] < ca["warn_mm"]:
        e.append("calibration은 0 < pass_mm < warn_mm 이어야 합니다")
    if not 0 < ca["min_seen_ratio"] <= 1:
        e.append("calibration.min_seen_ratio는 0~1 사이여야 합니다")
    if len(ca["pointer_offset_mm"]) != 3:
        e.append("calibration.pointer_offset_mm는 [x, y, z]여야 합니다")
    for k in ("verify_vel",):
        if not 0 < ca[k] <= r["vel_near_human"]:
            e.append(f"calibration.{k}는 0보다 크고 vel_near_human 이하여야 합니다")
    if not 0 < ck["jog_vel"] <= r["vel_near_human"]:
        e.append("checks.jog_vel은 0보다 크고 vel_near_human 이하여야 합니다")
    if not 0 < ck["home_vel"] <= r["home_vel"]:
        e.append("checks.home_vel은 0보다 크고 robot.home_vel 이하여야 합니다")
    if not 0 < ck["jog_mm"] <= 100:
        e.append("checks.jog_mm는 0~100mm여야 합니다")
    if cfg["perception"]["detector"] not in ("yolo_world", "static"):
        e.append("perception.detector는 yolo_world 또는 static이어야 합니다")

    # 4-3) 실행기
    ex = cfg["executor"]
    if not 1 <= ex["monitor_hz"] <= 100:
        e.append("executor.monitor_hz는 1~100이어야 합니다")
    for k in ("commit_clear_hold_s", "handover_pull_n", "handover_timeout_s", "move_timeout_s"):
        if ex[k] <= 0:
            e.append(f"executor.{k}는 0보다 커야 합니다")
    if ex["commit_clear_hold_s"] >= s["commit_wait_s"]:
        e.append("executor.commit_clear_hold_s가 safety.commit_wait_s보다 짧아야 합니다")
    if ex["handover_pull_n"] >= cfg["mock"]["pull_force_n"]:
        e.append("executor.handover_pull_n이 mock.pull_force_n보다 작아야 모의 건네주기가 감지됩니다")
    if r["place_force_n"] >= cfg["mock"]["contact_force_n"]:
        e.append("robot.place_force_n이 mock.contact_force_n보다 작아야 모의 내려놓기가 감지됩니다")
    if ex["stop_latency_s"] < 0 or ex["grasp_verify_mm"] <= 0:
        e.append("executor.stop_latency_s는 0 이상, grasp_verify_mm는 0보다 커야 합니다")
    if s["hand_radius_mm"] < 0:
        e.append("safety.hand_radius_mm는 0 이상이어야 합니다")
    if cfg["llm"]["total_timeout_s"] < cfg["llm"]["timeout_s"]:
        e.append("llm.total_timeout_s는 timeout_s 이상이어야 합니다")
    if cfg["pipeline"]["clarify_max_asks"] < 1:
        e.append("pipeline.clarify_max_asks는 1 이상이어야 합니다")

    # 5) 물체 속성표
    for name, o in cfg["objects"].items():
        for k in ("ko", "attrs", "height", "footprint_r"):
            if k not in o:
                e.append(f"objects.{name}.{k}가 없습니다")
        bad = set(o.get("attrs", [])) - KNOWN_ATTRS
        if bad:
            e.append(f"objects.{name}: 모르는 속성 {sorted(bad)}")
        if o.get("height", 0) <= 0 or o.get("footprint_r", 0) <= 0:
            e.append(f"objects.{name}: height와 footprint_r은 0보다 커야 합니다")
        if not o.get("ko"):
            e.append(f"objects.{name}: 한국어 이름(ko)이 비어 있습니다")
    for cls, label in cfg["perception"]["class_map"].items():
        if label not in cfg["objects"]:
            e.append(f"perception.class_map['{cls}'] → '{label}'가 objects에 없습니다")
    for cls in cfg["perception"]["classes"]:
        if cls not in cfg["perception"]["class_map"]:
            e.append(f"perception.classes의 '{cls}'가 class_map에 없습니다")

    # 6) 모의 배치
    if cfg["mock"]["stop_report_delay_s"] < 0:
        e.append("mock.stop_report_delay_s는 0 이상이어야 합니다")
    for i, it in enumerate(cfg["mock"]["layout"]):
        if it.get("label") not in cfg["objects"]:
            e.append(f"mock.layout[{i}]: 모르는 물체 '{it.get('label')}'")
            continue
        point_ok(f"mock.layout[{i}]({it['label']})", it["pos"])
        if "sharp" in cfg["objects"][it["label"]]["attrs"] and it.get("tip_dir") is not None:
            if abs(np.linalg.norm(it["tip_dir"]) - 1) > 0.01:
                e.append(f"mock.layout[{i}]: tip_dir는 길이 1이어야 합니다")

    # 7) 실제 모드 전용
    if cfg["mode"] == "real":
        if cfg["gripper"]["type"] not in ("onrobot_rg2", "dsr_do"):
            e.append("real 모드에서는 gripper.type이 onrobot_rg2 또는 dsr_do여야 합니다")
        if cfg["camera"].get("type") != "realsense":
            e.append("real 모드에서는 camera.type이 realsense여야 합니다")

    if e:
        raise ConfigError(e)
