"""⚠ 이 스크립트는 로봇을 움직인다. 사람이 비상정지 버튼 옆에서 직접 실행한다. (H3: 정지 지연 측정)
  python tools/probe/stop_latency.py --dry-run
  python tools/probe/stop_latency.py                # 출발 0.3초 뒤 정지
  python tools/probe/stop_latency.py --delay 0.6    # 최고 속도에 도달한 뒤 정지 (vel 200, acc 400이면 가속에 0.5초)
  python tools/probe/stop_latency.py --arrival      # 멈추지 않고 끝까지: 도착 판정이 얼마나 늦는지

작업 공간 가운데를 지나는 x 방향 150mm 왕복. 사람 반대쪽(-x)으로 달리다 멈춘다.
정지가 실패해도 목표가 작업 공간 안이라 거기서 선다.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import guarded, load, parser, robot_and_gripper  # noqa: E402

from leash_arm.config import workspace_box  # noqa: E402
from leash_arm.geom import seg_hits_box  # noqa: E402
from leash_arm.hw.checks import confirm_estop, tool_down_error_deg  # noqa: E402
from leash_arm.hw.io import ConsoleIO, ScriptIO, yes  # noqa: E402

ARRIVE_MM, ARRIVE_WAIT_S = 0.5, 10.0
TRAVEL_MM, SETTLE_S, STOP_WAIT_S, START_WAIT_S, SAFETY_K = 150.0, 0.3, 3.0, 0.5, 1.2


def run_path(cfg):
    ws = workspace_box(cfg)
    mid = [(ws[0] + ws[3]) / 2, (ws[1] + ws[4]) / 2, cfg["robot"]["travel_z"]]
    a, b = np.array(mid), np.array(mid)
    a[0] += TRAVEL_MM / 2
    b[0] -= TRAVEL_MM / 2
    return a, b


def one_trial(robot, a, b, abc, vel, acc, delay, dt):
    robot.movel_async(b, abc, vel, acc)
    t_go = robot.now()
    while not robot.is_moving():                         # 출발 명령 뒤 '움직임'으로 바뀔 때까지
        if robot.now() - t_go > START_WAIT_S:
            robot.stop()
            return {"valid": False, "why": "출발 뒤에도 check_motion이 '정지'로 남아 있음"}
    lag = robot.now() - t_go
    while robot.now() - t_go < delay:
        robot.spin_once(min(dt, max(delay - (robot.now() - t_go), 0.001)))
    if not robot.is_moving():
        return {"valid": False, "why": "정지하기 전에 이미 도착함"}
    p0, t0 = robot.current_xyz(), robot.now()
    robot.stop()
    call = robot.now() - t0                              # 정지 서비스가 응답하기까지
    while robot.is_moving():
        if robot.now() - t0 > STOP_WAIT_S:
            raise RuntimeError("정지 명령 뒤에도 계속 움직입니다 — 비상정지 버튼을 누르세요")
    t1 = robot.now()
    p1 = robot.current_xyz()
    robot.spin_once(SETTLE_S)
    p2 = robot.current_xyz()
    return {"valid": True, "start_lag_s": lag, "stop_s": t1 - t0, "call_s": call, "dist_mm": float(np.linalg.norm(p2 - p0)),
            "after_mm": float(np.linalg.norm(p2 - p1)), "run_mm": float(np.linalg.norm(p0 - a))}


def arrival_trial(robot, a, b, abc, vel, acc):
    """멈추지 않고 끝까지 간다: 위치가 목표에 닿은 때와 check_motion이 정지가 된 때의 차이."""
    robot.movel_async(b, abc, vel, acc)
    t_go, t_pos = robot.now(), None
    while robot.is_moving() or robot.now() - t_go < START_WAIT_S / 5:
        if t_pos is None and np.linalg.norm(robot.current_xyz() - b) <= ARRIVE_MM:
            t_pos = robot.now()
        if robot.now() - t_go > ARRIVE_WAIT_S:
            raise RuntimeError("도착 판정이 나지 않습니다")
        robot.spin_once(0.005)
    t_end = robot.now()
    if np.linalg.norm(robot.current_xyz() - b) > ARRIVE_MM:
        return {"valid": False, "why": "목표에 도착하지 못함"}
    return {"valid": True, "total_s": t_end - t_go, "arrive_lag_s": max(0.0, t_end - (t_pos or t_end))}


def measure(cfg, robot, io, delay, n, arrival=False) -> dict:
    rep = {"ok": False, "trials": []}
    r, ck = cfg["robot"], cfg["checks"]
    a, b = run_path(cfg)
    if any(seg_hits_box(a, b, box) for box in cfg["safety"]["forbidden_boxes"]):
        io.say("측정 경로가 금지 구역을 지나서 시작하지 않습니다 ❌")
        return rep
    if not confirm_estop(io):
        io.say("안전 확인이 안 돼서 시작하지 않습니다.")
        return rep
    if not yes(io.ask(f"홈 → {a.round().tolist()}로 천천히 간 뒤, {b.round().tolist()} 쪽으로 {r['vel_default']}mm/s로 "
                      f"{n}번 {'끝까지 갑니다' if arrival else '달리다 멈춥니다'}. 경로와 테이블이 비어 있나요? (y/n)")):
        return rep
    robot.move_home(vel=ck["home_vel"])
    off = tool_down_error_deg(cfg, robot.current_abc())
    if off > ck["home_abc_tol_deg"]:
        io.say(f"홈 자세가 설정과 {off:.1f}도 달라서 중단합니다 ❌")
        return rep
    abc = r["tool_down_abc"]
    try:
        for k in range(n):
            robot.movel(a, abc, ck["jog_vel"], r["acc_default"])
            if np.linalg.norm(robot.current_xyz() - a) > ck["position_tol_mm"]:
                io.say("시작 위치에 도착하지 못해 중단합니다 ❌ (펜던트 오류 확인)")
                return rep
            if not yes(io.ask(f"  {k + 1}/{n}: 출발할까요? (y/n)")):
                return rep
            if arrival:
                t = arrival_trial(robot, a, b, abc, r["vel_default"], r["acc_default"])
                rep["trials"].append(t)
                io.say(f"    이동 {t['total_s']:.3f}초, 도착 뒤 판정까지 {t['arrive_lag_s']:.3f}초" if t["valid"] else f"    무효: {t['why']}")
                continue
            t = one_trial(robot, a, b, abc, r["vel_default"], r["acc_default"], delay, 1.0 / cfg["executor"]["monitor_hz"])
            rep["trials"].append(t)
            if not t["valid"]:
                io.say(f"    무효: {t['why']}")
                continue
            io.say(f"    정지 {t['stop_s']:.3f}초 (서비스 응답 {t['call_s']:.3f}초), 정지 거리 {t['dist_mm']:.1f}mm, 정지 판정 뒤 더 움직임 {t['after_mm']:.1f}mm, "
                   f"출발 판정 지연 {t['start_lag_s']:.3f}초, 정지 전 이동 {t['run_mm']:.1f}mm")
    except BaseException:
        try:
            robot.stop_and_wait()
        finally:
            io.say("중단: 정지 명령을 보냈습니다. 로봇이 멈췄는지 눈으로 확인하세요")
        raise
    ok = [t for t in rep["trials"] if t["valid"]]
    if len(ok) < n:
        io.say(f"유효한 측정이 {len(ok)}/{n}번뿐이라 제안값을 내지 않습니다 ❌")
        return rep
    if arrival:
        g = [t["arrive_lag_s"] for t in ok]
        io.say(f"도착 판정 지연: 평균 {np.mean(g):.3f}초, 최대 {max(g):.3f}초")
        rep.update(ok=True, arrive_lag_s=max(g))
        return rep
    s, d = [t["stop_s"] for t in ok], [t["dist_mm"] for t in ok]
    lat, ex = max(s) * SAFETY_K, cfg["executor"]
    m = r["vel_default"] * (1.0 / ex["monitor_hz"] + lat)
    io.say(f"정지 시간: 평균 {np.mean(s):.3f}초, 최대 {max(s):.3f}초 / 거리: 평균 {np.mean(d):.1f}mm, 최대 {max(d):.1f}mm")
    io.say(f"제안: executor.stop_latency_s {ex['stop_latency_s']} → {lat:.3f} (최대 × {SAFETY_K})")
    io.say(f"손 감시 여유: {r['vel_default']} × (1/{ex['monitor_hz']} + {lat:.3f}) = {m:.1f}mm / "
           f"commit_hand_clearance {cfg['safety']['commit_hand_clearance']}mm (카메라 인식 시간은 빠진 값)")
    rep.update(ok=True, stop_latency_s=lat, margin_mm=m)
    return rep


def main(argv=None, io=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--delay", type=float, default=0.3, help="출발 후 정지까지 시간 (초)")
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--arrival", action="store_true", help="멈추지 않고 끝까지 가서 도착 판정 지연을 잰다")
    a = ap.parse_args(argv)
    cfg = load(a)
    io = io or (ScriptIO(["y"] * (a.n + 5)) if a.dry_run else ConsoleIO())
    robot, _, _ = robot_and_gripper(cfg)
    rep = measure(cfg, robot, io, a.delay, a.n, a.arrival)
    if isinstance(io, ScriptIO):
        print(io.text)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(guarded(main))
