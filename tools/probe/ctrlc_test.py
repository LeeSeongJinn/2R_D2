"""⚠ 이 스크립트는 로봇을 움직인다. 사람이 비상정지 버튼 옆에서 직접 실행한다. (P3: Ctrl+C로 정말 멈추는지)
  python tools/probe/ctrlc_test.py --dry-run
  python tools/probe/ctrlc_test.py        # 움직이는 동안 사람이 Ctrl+C를 누른다. 3번

작업 공간 가운데에서 -x(로봇 쪽)로 200mm를 50mm/s로 간다 (약 4초). 목표가 작업 공간 안이라 정지가 실패해도 거기서 선다.
한 번이라도 실패하면 원인을 찾기 전까지 다음 단계로 가지 않는다.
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

TRAVEL_MM, VEL, TRIALS, WATCH_S, STILL_MM = 200.0, 50.0, 3, 1.0, 0.5


def ctrlc_test(cfg, robot, io) -> dict:
    rep = {"ok": False, "trials": []}
    r, ck, ws = cfg["robot"], cfg["checks"], workspace_box(cfg)
    mid = np.array([(ws[0] + ws[3]) / 2, (ws[1] + ws[4]) / 2, r["travel_z"]])
    a, b = mid + [TRAVEL_MM / 2, 0, 0], mid - [TRAVEL_MM / 2, 0, 0]
    if any(seg_hits_box(a, b, box) for box in cfg["safety"]["forbidden_boxes"]):
        io.say("경로가 금지 구역을 지나서 시작하지 않습니다 ❌")
        return rep
    if not confirm_estop(io) or not yes(io.ask(
            f"홈 → {a.round().tolist()} → {b.round().tolist()} 쪽으로 {VEL:.0f}mm/s. 경로와 테이블이 비어 있나요? (y/n)")):
        io.say("시작하지 않습니다.")
        return rep
    abc, acc = r["tool_down_abc"], r["acc_default"]
    try:
        robot.move_home(vel=ck["home_vel"])
        if tool_down_error_deg(cfg, robot.current_abc()) > ck["home_abc_tol_deg"]:
            io.say("홈 자세가 설정과 달라서 중단합니다 ❌")
            return rep
        for k in range(TRIALS):
            robot.movel(a, abc, ck["jog_vel"], acc)
            if np.linalg.norm(robot.current_xyz() - a) > ck["position_tol_mm"]:
                io.say("시작 위치에 도착하지 못해 중단합니다 ❌ (펜던트 오류 확인)")
                return rep
            if not yes(io.ask(f"  {k + 1}/{TRIALS}: 출발하고 1~2초 뒤 Ctrl+C를 누르세요. 출발할까요? (y/n)")):
                return rep
            t = {"pressed": False}
            rep["trials"].append(t)
            try:                                             # 실행기와 같은 방식: 비동기 이동 + 감시 + Ctrl+C면 정지
                robot.movel_async(b, abc, VEL, acc)
                while robot.is_moving():
                    robot.spin_once(1.0 / cfg["executor"]["monitor_hz"])
            except KeyboardInterrupt:
                t0 = robot.now()
                robot.stop_and_wait()
                t.update(pressed=True, stop_s=robot.now() - t0)
            p1 = robot.current_xyz()
            robot.spin_once(WATCH_S)
            p2 = robot.current_xyz()
            t.update(left_mm=float(np.linalg.norm(p2 - b)), drift_mm=float(np.linalg.norm(p2 - p1)))
            t["ok"] = t["pressed"] and t["left_mm"] > ck["position_tol_mm"] and t["drift_mm"] <= STILL_MM
            if not t["pressed"]:
                io.say("    Ctrl+C가 들어오지 않고 끝까지 갔습니다 ❌ (눌렀는데도 그랬다면 다음 단계로 가지 마세요)")
                return rep
            io.say(f"    Ctrl+C → 멈춤 확인 {t['stop_s']:.3f}초, 목표까지 {t['left_mm']:.0f}mm 남기고 멈춤, "
                   f"그 뒤 {WATCH_S:.0f}초 동안 {t['drift_mm']:.2f}mm 움직임 {'✅' if t['ok'] else '❌'}")
            if not t["ok"]:
                return rep
    except BaseException:
        try:
            robot.stop_and_wait()
        finally:
            io.say("중단: 정지 명령을 보냈습니다. 로봇이 멈췄는지 눈으로 확인하세요")
        raise
    rep["ok"] = True
    io.say("Ctrl+C 정지 시험 통과 ✅")
    return rep


def main(argv=None, io=None) -> int:
    a = parser(__doc__).parse_args(argv)
    cfg = load(a)
    io = io or (ScriptIO(["y"] * (TRIALS + 2)) if a.dry_run else ConsoleIO())
    robot, _, _ = robot_and_gripper(cfg)
    if a.dry_run:                                   # 이동 시작 1초 뒤 사람이 Ctrl+C를 누르는 것을 흉내
        cfg["mock"]["stop_report_delay_s"] = 0.5
        spin, moved = robot.spin_once, [0.0]

        def fake(dt=0.0):
            moved[0] = moved[0] + dt if dt > 0 and robot.target is not None else 0.0
            if moved[0] > 1.0:
                moved[0] = 0.0
                raise KeyboardInterrupt
            spin(dt)
        robot.spin_once = fake
    rep = ctrlc_test(cfg, robot, io)
    if isinstance(io, ScriptIO):
        print(io.text)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(guarded(main))
