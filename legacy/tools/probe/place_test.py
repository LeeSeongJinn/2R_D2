"""⚠ 이 스크립트는 로봇과 그리퍼를 움직인다. 사람이 비상정지 버튼 옆에서 직접 실행한다. (P2: 잡기·내려놓기 시험)
  python tools/probe/place_test.py --dry-run --height 90
  python tools/probe/place_test.py --height 90     # 빈 컵 (테이블부터 물체 윗면까지, mm, 자로 잰 값)
  python tools/probe/place_test.py --height 15     # 낮은 물체 (컵 시험을 통과한 뒤)

테이블 가운데 놓인 물체를 잡기 → 들기 → 천천히 내리다 place_force_n을 넘으면 정지 → 멈춤 확인 → 열기 → 올라오기.
잡는 높이와 접촉 판정은 실제 실행기와 같다. 내려가는 동안은 항상 힘을 보고, 잡기 전에 닿으면 바로 멈춘다.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import guarded, load, parser, robot_and_gripper  # noqa: E402

from leash_arm.config import workspace_box  # noqa: E402
from leash_arm.geom import grasp_depth  # noqa: E402
from leash_arm.hw.checks import confirm_estop, tool_down_error_deg  # noqa: E402
from leash_arm.hw.io import ConsoleIO, ScriptIO, yes  # noqa: E402
from leash_arm.signals import hold_signals  # noqa: E402

SETTLE_S, LOW_MM, MIN_H, MAX_H = 0.5, 30.0, 10.0, 140.0


def center(cfg):
    ws = workspace_box(cfg)
    return (ws[0] + ws[3]) / 2, (ws[1] + ws[4]) / 2


def descend(cfg, robot, target, vel):
    """힘을 보며 내려간다. 반환: (표본 [(z, 힘 변화)], 접촉 정보 또는 None)"""
    r, samples = cfg["robot"], []
    robot.spin_once(SETTLE_S)
    base = robot.tool_force_z()
    robot.movel_async(target, r["tool_down_abc"], vel, r["acc_default"])
    while robot.is_moving():
        robot.spin_once(1.0 / cfg["executor"]["monitor_hz"])
        z, df = float(robot.current_xyz()[2]), robot.tool_force_z() - base
        samples.append((z, df))
        if abs(df) > r["place_force_n"]:
            t0 = robot.now()
            with hold_signals():
                robot.stop()
                t1 = robot.now()
                robot.wait_stopped()
            return samples, {"z": z, "df": df, "cmd_s": t1 - t0, "stopped_s": robot.now() - t0, "t0": t0}
    return samples, None


def place_test(cfg, robot, gripper, io, height, table_z=0.0) -> dict:
    """table_z: 로봇 좌표에서 테이블 윗면 높이. 모든 높이는 이 위로 잰다 (모의 세계는 0)."""
    rep = {"ok": False, "stage": "준비"}
    r, ck, pl = cfg["robot"], cfg["checks"], cfg["plan"]
    min_z = table_z + cfg["safety"]["min_z"]

    def fail(msg):
        io.say(f"{msg} ❌")
        return rep
    if not MIN_H <= height <= MAX_H:
        return fail(f"--height는 {MIN_H:.0f}~{MAX_H:.0f}mm여야 합니다")
    low = height < LOW_MM
    if not yes(io.ask("펜던트에 툴 무게와 무게 중심이 입력돼 있고, 방금 preflight.py가 OK였나요? (y/n)")):
        return fail("둘 다 확인한 뒤에 시작하세요")
    if low and not yes(io.ask("빈 컵(높은 물체)으로 이 시험을 먼저 통과했나요? (y/n)")):
        return fail("손끝이 테이블 가까이 갑니다. 컵부터 하세요")
    if not confirm_estop(io):
        return fail("안전 확인이 안 돼서 시작하지 않습니다")
    x, y = center(cfg)
    grasp_z = max(table_z + height - grasp_depth(height, r["grasp_dz"], r["grasp_max_depth_ratio"]), min_z)
    top, pre = np.array([x, y, r["travel_z"]]), np.array([x, y, grasp_z + pl["place_precontact_mm"]])
    grasp = np.array([x, y, grasp_z])
    down = np.array([x, y, max(grasp_z - pl["place_overshoot_mm"], min_z)])
    abc, acc, slow = r["tool_down_abc"], r["acc_default"], ck["jog_vel"]
    if not yes(io.ask(f"홈 → {top.round().tolist()}로 천천히 갑니다. 테이블이 비어 있나요? 물체도 아직 놓지 마세요 (y/n)")):
        return rep

    def go(p):
        robot.movel(p, abc, slow, acc)
        return np.linalg.norm(robot.current_xyz() - p) <= ck["position_tol_mm"]
    try:
        rep["stage"] = "시작 위치"
        robot.move_home(vel=ck["home_vel"])
        if tool_down_error_deg(cfg, robot.current_abc()) > ck["home_abc_tol_deg"]:
            return fail("홈 자세가 설정과 달라서 중단합니다")
        if not go(top):
            return fail("시작 위치에 도착하지 못해 중단합니다 (펜던트 오류 확인)")
        gripper.open()
        if not yes(io.ask(f"높이 {height:.0f}mm 물체를 손끝 바로 아래 가운데에 놓고 손을 치웠나요? "
                          f"테이블 위 {pre[2] - table_z:.0f}mm까지 내려갑니다 (y/n)")):
            return rep

        rep["stage"] = "잡으러 내려가기"
        _, hit = descend(cfg, robot, pre, slow)
        if hit:
            return fail(f"잡기 전에 z {hit['z']:.1f}mm에서 무언가에 닿아 멈췄습니다 ({hit['df']:+.2f}N)")
        if not yes(io.ask(f"자로 재 보세요: 손끝이 테이블에서 약 {pre[2] - table_z:.0f}mm 위인가요(±3mm)? 물체가 두 손가락 사이에 있나요? "
                          f"테이블 위 {grasp_z - table_z:.1f}mm까지 더 내려가 잡습니다 (y/n)")):
            return fail("높이나 위치가 달라서 내려가지 않습니다. 잰 높이를 알려 주세요")
        _, hit = descend(cfg, robot, grasp, pl["vel_force_down"])
        if hit:
            return fail(f"잡기 전에 z {hit['z']:.1f}mm에서 무언가에 닿아 멈췄습니다 ({hit['df']:+.2f}N)")

        rep["stage"] = "잡기"
        held = gripper.close()
        rep.update(held=held, width=gripper.width())
        io.say(f"잡기: 폭 {rep['width']:.1f}mm / 잡음 판정 {held}")
        if not held:
            gripper.open()
            go(top)
            return fail("잡지 못했습니다")

        rep["stage"] = "들기"
        if not go(top):
            return fail("들어 올리지 못했습니다 (펜던트 오류 확인)")
        rep["width_lifted"] = gripper.width()
        io.say(f"들기: 폭 {rep['width_lifted']:.1f}mm")
        seen = yes(io.ask("물체가 미끄러지지 않고 들려 있나요? (y/n)"))
        if not seen or rep["width_lifted"] <= cfg["gripper"]["holding_min_mm"]:
            return fail("들어 올린 뒤 확인 실패. 그리퍼는 닫힌 채로 둡니다")
        if not yes(io.ask("천천히 내려놓습니다. 테이블 가운데가 비어 있고 손을 치웠나요? (y/n)")):
            return rep

        rep["stage"] = "내려놓기"
        samples, c = descend(cfg, robot, down, pl["vel_force_down"])
        rep["samples"], rep["contact"] = samples, c
        for z, df in samples:
            io.say(f"    z {z:6.1f}mm  힘 변화 {df:+.2f}N")
        free = [abs(df) for z, df in samples if z > grasp_z + pl["place_precontact_mm"]]
        if free:
            rep["free_max_n"] = max(free)
            io.say(f"공중 최대 변화 {max(free):.2f}N (기준 {r['place_force_n']}N보다 작아야 오작동 없음)")
        if c and c["z"] > grasp_z + pl["place_precontact_mm"]:
            return fail(f"z {c['z']:.1f}mm, 아직 공중인데 접촉으로 판정했습니다. 그리퍼는 닫힌 채로 둡니다")
        if not c:
            io.say(f"접촉을 감지하지 못하고 z {robot.current_xyz()[2]:.1f}mm에 도착했습니다 ❌")
            if not yes(io.ask("물체가 테이블에 닿아 있나요? 그리퍼를 열까요? (y/n)")):
                return rep
        assert not robot.is_moving()                       # 멈춘 것이 확인된 뒤에만 연다
        gripper.open()
        if c:
            c["opened_s"] = robot.now() - c.pop("t0")
            c["end_z"] = float(robot.current_xyz()[2])
            io.say(f"접촉: z {c['z']:.1f}mm, {c['df']:+.2f}N → 정지 명령 응답 {c['cmd_s']:.3f}초 → 멈춤 확인 {c['stopped_s']:.3f}초 "
                   f"→ 그리퍼 열림 {c['opened_s']:.3f}초 / 멈춘 z {c['end_z']:.1f}mm (잡은 높이 {grasp_z:.1f}mm)")
        rep["stage"] = "올라오기"
        if not go(top):
            return fail("올라오지 못했습니다 (펜던트 오류 확인)")
        rep["ok"] = bool(c) and yes(io.ask("물체가 넘어지지 않고 테이블에 서 있나요? (y/n)"))
    except BaseException:
        try:
            robot.stop_and_wait()
        finally:
            io.say(f"중단({rep['stage']}): 정지 명령을 보냈습니다. 로봇이 멈췄는지 눈으로 확인하세요")
        raise
    io.say("잡기·내려놓기 시험 " + ("통과 ✅" if rep["ok"] else "실패 ❌"))
    return rep


def main(argv=None, io=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--height", type=float, required=True, help="물체 높이: 테이블부터 윗면까지 (mm)")
    a = ap.parse_args(argv)
    cfg = load(a)
    io = io or (ScriptIO(["y"] * 20) if a.dry_run else ConsoleIO())
    if a.dry_run:                                   # 모의 세계에 그 높이의 물체 하나만 가운데 놓는다
        x, y = center(cfg)
        cfg["objects"]["sponge"]["height"] = a.height
        cfg["mock"].update(layout=[{"label": "sponge", "pos": [x, y, 0]}], stop_report_delay_s=0.5)
    robot, gripper, _ = robot_and_gripper(cfg)
    table_z = 0.0 if a.dry_run else cfg["checks"]["table_z_mm"]
    if not a.dry_run:
        io.say(f"테이블 높이 z = {table_z}mm로 계산합니다 (config checks.table_z_mm)")
    rep = place_test(cfg, robot, gripper, io, a.height, table_z)
    if isinstance(io, ScriptIO):
        print(io.text)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(guarded(main))
