"""펜던트에 등록된 툴 무게·TCP를 선택한다. 드라이버를 켤 때마다 한 번, preflight 전에 사람이 실행한다.
  python tools/set_tool_tcp.py

이동 명령은 보내지 않는다. 무게·길이 값도 바꾸지 않고, config의 robot.tool_name, tcp_name을 고르기만 한다.
툴·TCP는 수동 모드에서만 바뀐다 → 수동 모드 → 선택 → 자동 모드 → 손끝 길이로 확인.
(CLAUDE.md 규칙 3의 예외: 2026-12-15 사용자가 이 방법을 쓰라고 함. docs/RESULTS.md P2)
"""
import sys
import time

from _common import guarded, parser

from leash_arm.config import load_config
from leash_arm.robot import RobotError, init_dsr, tool_problems
from leash_arm.signals import hold_signals

MANUAL, AUTO, STANDBY = 0, 1, 1                # DRFC.h: ROBOT_MODE_MANUAL/AUTONOMOUS, STATE_STANDBY


def read_problems(r, dr) -> list:
    return tool_problems(r, dr.get_tool(), dr.get_tcp(), dr.get_current_posx()[0], dr.get_current_tool_flange_posx())


def apply(r, dr, say=print, sleep=time.sleep) -> bool:
    """선택하고 확인한다. 로봇이 서 있고 대기 상태일 때만."""
    if not read_problems(r, dr):
        say("이미 맞게 켜져 있습니다 ✅ (바꾼 것 없음)")
        return True
    state, motion = dr.get_robot_state(), dr.check_motion()
    if state != STANDBY or motion != 0:
        say(f"로봇이 대기 상태가 아니라서 바꾸지 않습니다 ❌ (상태 {state}, 움직임 {motion}) — 펜던트 오류와 서보를 확인하세요")
        return False
    with hold_signals():                        # 중간에 Ctrl+C를 눌러도 자동 모드로 돌려놓고 끝낸다
        try:
            ok = {"수동 모드": dr.set_robot_mode(MANUAL) == 0}
            if ok["수동 모드"]:
                ok["툴 무게"] = dr.set_tool(r["tool_name"]) == 0
                ok["TCP"] = dr.set_tcp(r["tcp_name"]) == 0
        finally:
            auto = dr.set_robot_mode(AUTO) == 0
    ok["자동 모드"] = auto
    say(" / ".join(f"{k} {'성공' if v else '실패'}" for k, v in ok.items()))
    t_end = time.monotonic() + r["discovery_settle_s"]
    bad = read_problems(r, dr)
    while bad and time.monotonic() < t_end:     # 적용된 값이 읽히기까지 잠깐 걸릴 수 있다
        sleep(r["poll_s"])
        bad = read_problems(r, dr)
    for b in bad:
        say(f"  - {b}")
    good = all(ok.values()) and not bad
    say(f"'{r['tool_name']}', '{r['tcp_name']}' 켜짐, 손끝 길이 확인함 ✅" if good else "설정하지 못했습니다 ❌ — 로봇을 움직이지 마세요")
    return good


def main(argv=None) -> int:
    a = parser(__doc__).parse_args(argv)
    r = load_config(a.config)["robot"]
    if a.dry_run:
        print(f"[dry-run] 수동 모드 → 툴 '{r['tool_name']}' → TCP '{r['tcp_name']}' → 자동 모드 → 손끝 길이 {r['tcp_length_mm']}mm 확인")
        return 0
    try:
        _, node, dr = init_dsr({"robot": r}, "leash_set_tool")
        for c in (dr._ros2_set_current_tool, dr._ros2_set_current_tcp, dr._ros2_set_robot_mode):
            if not c.wait_for_service(timeout_sec=r["connect_timeout_s"]):
                raise RobotError(f"드라이버 서비스가 없습니다: {c.srv_name}")
        time.sleep(r["discovery_settle_s"])
        n = node.count_services(f"/{r['id']}/{dr._srv_name_prefix}tool/set_current_tool")
        if n != 1:
            raise RobotError(f"로봇 드라이버가 {n}개 켜져 있습니다 (1개여야 함)")
        return 0 if apply(r, dr) else 1
    except RobotError as e:
        print(f"❌ {e}\n로봇을 움직이지 말고, 펜던트에서 자동 모드인지 확인하세요")
        return 1


if __name__ == "__main__":
    sys.exit(guarded(main))
