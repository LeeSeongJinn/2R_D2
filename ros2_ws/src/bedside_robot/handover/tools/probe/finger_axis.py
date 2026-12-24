"""그리퍼 손가락 방향 판정 → plan.grasp_yaw_offset 추천.
이 스크립트는 로봇을 움직이지 않는다 (현재 자세를 읽기만 함). 홈 자세에서 실행할 것.
  python tools/probe/finger_axis.py            # 실제 로봇
  python tools/probe/finger_axis.py --dry-run  # 장비 없이
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import load, parser, robot_and_gripper  # noqa: E402

from leash_arm.hw.finger import decide_grasp_offset  # noqa: E402
from leash_arm.hw.io import ConsoleIO, ScriptIO  # noqa: E402


def main(argv=None, io=None) -> int:
    a = parser(__doc__).parse_args(argv)
    cfg = load(a)
    robot, _, _ = robot_and_gripper(cfg)
    io = io or (ScriptIO(["y"]) if a.dry_run else ConsoleIO())
    abc = robot.current_abc()
    io.say(f"현재 자세 A,B,C = {[round(v, 2) for v in abc]}")
    if abs(abs(abc[1]) - 180) > 5:
        io.say("그리퍼가 아래를 보고 있지 않아요 (B가 ±180에서 5° 넘게 벗어남). 홈 자세에서 다시 실행하세요.")
        return 1
    io.say("그리퍼를 위에서 내려다보세요. 두 손가락 패드를 잇는 선(닫히는 방향)이")
    io.say("  x: 사람 쪽 앞뒤(로봇에서 멀어지는 방향)와 나란함")
    io.say("  y: 좌우(테이블 긴 변)와 나란함")
    ans = io.ask("어느 쪽인가요? (x/y)").strip().lower()
    if ans not in ("x", "y"):
        io.say("x 또는 y로 답해 주세요.")
        return 1
    r = decide_grasp_offset(abc, ans)
    io.say(r["reason"])
    if r["ok"]:
        cur = cfg["plan"]["grasp_yaw_offset"]
        io.say(f"현재 설정 plan.grasp_yaw_offset = {cur} → " + ("그대로 맞아요 ✅" if cur == r["offset"]
                                                              else f"{r['offset']:.0f}(으)로 바꿔야 해요 ❌"))
    if isinstance(io, ScriptIO):
        print(io.text)
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
