"""장비 점검 — 로봇, 그리퍼, 힘 센서, 카메라. 각 함수는 보고서(dict)를 돌려주고 ok로 통과 여부를 알린다."""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from ..config import workspace_box
from ..geom import in_box, zyz_to_R
from .io import yes


def confirm_estop(io) -> bool:
    return yes(io.ask("비상정지 버튼이 손 닿는 곳에 있고, 로봇 주변에 사람이 없나요? (y/n)"))


# ───────── 로봇 ─────────
def tool_down_error_deg(cfg: dict, abc) -> float:
    """현재 자세와 config robot.tool_down_abc 사이의 회전 각도 (A·B·C 표기가 달라도 실제 회전으로 비교)."""
    R = zyz_to_R(abc).T @ zyz_to_R(cfg["robot"]["tool_down_abc"])
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def jog_targets(cfg: dict, start) -> list:
    """시작점에서 x, y, z 각각 ±jog_mm. 작업 공간·금지 구역을 벗어나는 목표는 건너뛴다."""
    ws, d = workspace_box(cfg), cfg["checks"]["jog_mm"]
    out = []
    start = np.asarray(start, float)
    for axis, name in enumerate("xyz"):
        for sgn in (1, -1):
            t = start.copy()
            t[axis] += sgn * d
            ok = in_box(t, ws) and t[2] >= cfg["safety"]["min_z"] and not any(
                in_box(t, b) for b in cfg["safety"]["forbidden_boxes"])
            out.append({"axis": name, "sign": "+" if sgn > 0 else "-", "target": t, "safe": ok})
    return out


def check_robot(cfg: dict, robot, io) -> dict:
    rep = {"ok": False, "steps": [], "jogs": []}
    if not confirm_estop(io):
        io.say("안전 확인이 안 돼서 점검을 시작하지 않습니다.")
        rep["steps"].append("안전 확인 거부")
        return rep
    pos = robot.current_xyz()
    io.say(f"현재 TCP 위치: {np.round(pos, 1).tolist()} mm")
    rep["start"] = pos.tolist()
    if not yes(io.ask(f"홈 자세로 천천히({cfg['checks']['home_vel']}deg/s) 이동할까요? (y/n)")):
        rep["steps"].append("홈 이동 생략")
        return rep
    robot.move_home(vel=cfg["checks"]["home_vel"])
    home = robot.current_xyz()
    io.say(f"홈 도착: {np.round(home, 1).tolist()} mm")
    rep["steps"].append("홈 이동")
    abc = cfg["robot"]["tool_down_abc"]                 # 확인함: 2026-12-15, 홈에서 A=29.77 B=-180.00 C=29.77 (아래를 봄, yaw 0)
    now = robot.current_abc()
    off = tool_down_error_deg(cfg, now)
    io.say(f"홈 자세 A·B·C: {np.round(now, 2).tolist()} / 설정 {abc} / 각도 차이 {off:.2f}도")
    rep["home_abc"], rep["home_abc_err_deg"] = [round(float(v), 2) for v in now], round(off, 2)
    if off > cfg["checks"]["home_abc_tol_deg"]:
        io.say("홈 자세가 설정과 달라서 조그하지 않습니다 ❌ — 그대로 조그하면 손목이 돕니다. 이 출력을 먼저 확인하세요")
        rep["steps"].append("홈 자세 각도 불일치")
        return rep
    tol = cfg["checks"]["position_tol_mm"]
    for j in jog_targets(cfg, home):
        label = f"{j['axis']}{j['sign']}{cfg['checks']['jog_mm']}mm"
        if not j["safe"]:
            io.say(f"  {label}: 작업 공간 밖이라 건너뜀")
            rep["jogs"].append({"jog": label, "skipped": True})
            continue
        if not yes(io.ask(f"  {label} 이동할까요? (y/n)")):
            rep["jogs"].append({"jog": label, "skipped": True})
            continue
        robot.movel(j["target"], abc, cfg["checks"]["jog_vel"], cfg["robot"]["acc_default"])
        err = float(np.linalg.norm(robot.current_xyz() - j["target"]))
        robot.movel(home, abc, cfg["checks"]["jog_vel"], cfg["robot"]["acc_default"])
        ok = err <= tol
        io.say(f"  {label}: 오차 {err:.2f}mm {'✅' if ok else '❌'}")
        rep["jogs"].append({"jog": label, "err_mm": round(err, 2), "ok": ok})
    done = [j for j in rep["jogs"] if not j.get("skipped")]
    rep["ok"] = bool(done) and all(j["ok"] for j in done)
    io.say("로봇 점검 " + ("통과 ✅" if rep["ok"] else "실패 ❌ — 펜던트 오류 메시지와 TCP 설정을 확인하세요"))
    return rep


# ───────── 그리퍼 ─────────
def check_gripper(cfg: dict, gripper, io) -> dict:
    g = cfg["gripper"]
    rep = {"ok": False, "cycles": []}
    io.say("그리퍼 사이에 아무것도 없는지 확인하세요.")
    io.ask("준비되면 Enter")
    for k in range(cfg["checks"]["gripper_cycles"]):
        gripper.open()
        w_open = gripper.width()
        held = gripper.close()
        w_close = gripper.width()
        rep["cycles"].append({"open": w_open, "close": w_close, "held": held})
        io.say(f"  {k + 1}회: 열림 {w_open:.1f}mm / 닫힘 {w_close:.1f}mm / 잡음 판정 {held}")
    gripper.open()
    empty_false = all(not c["held"] for c in rep["cycles"])
    measurable = all(c["open"] >= 0 for c in rep["cycles"])
    io.say("이제 컵을 그리퍼 사이에 두세요.")
    io.ask("준비되면 Enter")
    held = gripper.close()
    w_obj = gripper.width()
    gripper.open()
    rep["object"] = {"width": w_obj, "held": held}
    io.say(f"  물체: 폭 {w_obj:.1f}mm / 잡음 판정 {held}")
    if not measurable:
        io.say("  폭을 잴 수 없는 그리퍼입니다 (dsr_do). 잡았는지는 카메라로 확인해야 합니다.")
        rep["ok"] = True
    else:
        rep["ok"] = empty_false and held and w_obj > g["holding_min_mm"]
        if not empty_false:
            io.say("  빈 상태인데 '잡음'으로 판정됨 → gripper.holding_min_mm를 올리세요")
        if not held:
            io.say("  물체를 잡았는데 '못 잡음'으로 판정됨 → 그리퍼 힘·폭 설정 확인")
    io.say("그리퍼 점검 " + ("통과 ✅" if rep["ok"] else "실패 ❌"))
    return rep


# ───────── 힘 센서 ─────────
def force_stats(samples) -> dict:
    a = np.asarray(samples, float)
    if a.size < 2:
        raise ValueError("힘 표본이 너무 적습니다")
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)), "min": float(a.min()), "max": float(a.max()),
            "n": int(a.size)}


def recommend_force(cfg: dict, std: float) -> dict:
    """노이즈의 k배보다 작은 기준값은 오작동한다 → 현재 설정과 비교해 추천."""
    k = cfg["checks"]["force_noise_k"]
    floor = k * std
    out = {}
    for key, cur in (("robot.place_force_n", cfg["robot"]["place_force_n"]),
                     ("executor.handover_pull_n", cfg["executor"]["handover_pull_n"])):
        out[key] = {"current": cur, "min_safe": round(floor, 2), "ok": cur >= floor,
                    "recommend": cur if cur >= floor else round(floor * 1.2, 1)}
    return out


def check_force(cfg: dict, robot, io, sleep=None) -> dict:
    ck = cfg["checks"]
    io.say(f"로봇을 멈춘 채 {ck['force_sample_s']}초 동안 툴 힘을 잽니다. 아무것도 건드리지 마세요.")
    io.ask("준비되면 Enter")
    n = int(ck["force_sample_s"] * ck["force_hz"])
    dt = 1.0 / ck["force_hz"]
    samples = []
    for _ in range(n):
        samples.append(robot.tool_force_z())
        robot.spin_once(dt)
    st = force_stats(samples)
    io.say(f"  기준값 {st['mean']:.2f}N, 노이즈(표준편차) {st['std']:.3f}N, 범위 {st['min']:.2f}~{st['max']:.2f}N")
    rec = recommend_force(cfg, st["std"])
    for key, r in rec.items():
        io.say(f"  {key}: 현재 {r['current']}N, 최소 안전값 {r['min_safe']}N → "
               + ("OK ✅" if r["ok"] else f"{r['recommend']}N 이상으로 올리세요 ❌"))
    io.say("이제 툴 끝을 손으로 아래로 살짝 눌러 보세요 (5초).")
    io.ask("준비되면 Enter")
    peak = 0.0
    for _ in range(int(5 * ck["force_hz"])):
        d = robot.tool_force_z() - st["mean"]
        peak = d if abs(d) > abs(peak) else peak          # 부호를 남긴다 (판단은 크기로)
        robot.spin_once(dt)
    sign = "커짐(+)" if peak > 0 else "작아짐(-)"
    io.say(f"  아래로 눌렀을 때 fz: {sign}")
    signed, peak = peak, abs(peak)
    io.say(f"  누른 힘 최대 변화: {peak:.2f}N " + ("✅ 센서 반응함" if peak > rec["robot.place_force_n"]["current"]
                                              else "⚠ 반응이 작음 (부호·좌표계 ★확인)"))
    return {"ok": all(r["ok"] for r in rec.values()), "stats": st, "recommend": rec, "press_peak": peak, "press_signed": signed}


# ───────── 카메라 ─────────
def camera_stats(stamps, depths) -> dict:
    """프레임 시각들과 깊이 영상들 → FPS, 중앙 깊이, 유효 깊이 비율."""
    t = np.asarray(stamps, float)
    fps = float((len(t) - 1) / (t[-1] - t[0])) if len(t) > 1 and t[-1] > t[0] else 0.0
    centers, valid = [], []
    for d in depths:
        h, w = d.shape
        c = d[h // 2 - 2:h // 2 + 3, w // 2 - 2:w // 2 + 3]
        c = c[c > 0]
        centers.append(float(np.median(c)) if c.size else 0.0)
        valid.append(float((d > 0).mean()))
    return {"fps": round(fps, 1), "center_depth_mm": round(float(np.median(centers)), 1),
            "valid_depth_ratio": round(float(np.mean(valid)), 3), "frames": len(depths)}


def check_camera(cfg: dict, camera, io, clock=time.monotonic, show: Optional[callable] = None) -> dict:
    n = cfg["checks"]["camera_frames"]
    stamps, depths = [], []
    for _ in range(n):
        color, depth = camera.read()
        stamps.append(clock())
        depths.append(depth)
        if show:
            show(color, depth)
    st = camera_stats(stamps, depths)
    want = cfg["camera"]["fps"]
    ok = st["fps"] >= 0.8 * want and st["valid_depth_ratio"] >= 0.7 and st["center_depth_mm"] > 0
    io.say(f"  FPS {st['fps']} (설정 {want}) / 중앙 깊이 {st['center_depth_mm']}mm / 유효 깊이 {st['valid_depth_ratio']:.0%}")
    if st["valid_depth_ratio"] < 0.7:
        io.say("  깊이 구멍이 많음 → 반사 물체·직사광선·카메라 높이 확인")
    io.say("카메라 점검 " + ("통과 ✅" if ok else "실패 ❌"))
    return {"ok": ok, **st}


class SyntheticCamera:
    """--dry-run용 가짜 카메라: 테이블(깊이 일정) + 약간의 노이즈."""

    def __init__(self, cfg: dict, table_mm: float = 700.0, seed: int = 0, hole_ratio: float = 0.02):
        self.w, self.h = cfg["camera"]["width"], cfg["camera"]["height"]
        self.table, self.rng, self.hole = table_mm, np.random.default_rng(seed), hole_ratio

    def read(self):
        depth = (self.table + self.rng.normal(0, 1.0, (self.h, self.w))).astype(np.float32)
        depth[self.rng.random((self.h, self.w)) < self.hole] = 0
        color = np.zeros((self.h, self.w, 3), np.uint8)
        return color, depth
