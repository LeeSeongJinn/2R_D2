"""이 스크립트는 로봇을 움직이지 않는다. (로봇을 움직이기 전에 매번 실행하는 확인)
  python tools/probe/preflight.py      # OK면 종료 코드 0, STOP이면 1

ros2 node list와 같은 노드 목록을 보고, 우리 드라이버(dsr_bringup2) 말고 다른 제어 노드가 있으면 STOP.
모르는 노드도 STOP이다 (안전 쪽으로 판단). 드라이버가 실제로 응답하는지는 check_motion 읽기로 본다.
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from leash_arm.config import load_config  # noqa: E402
from leash_arm.robot import tool_problems  # noqa: E402

LOOK_S, CALL_S, N_CALL, ME = 4.0, 3.0, 3, "leash_preflight"
CONTROL = "dsr_controller2"
# dsr_bringup2_rviz.launch.py가 띄우는 노드 (m0609는 하드웨어 인터페이스)
OURS = {"controller_manager", CONTROL, "joint_state_broadcaster", "robot_state_publisher", "rviz2", "m0609"}
OURS_PREFIX = ("transform_listener_impl_",)
HELPERS = (ME, "_ros2cli")                     # 이 스크립트와 ros2 명령 도구


def real_launches(proc=Path("/proc")) -> int:
    """이 PC에서 mode:=real로 켜진 브링업 개수. 다른 ROS 도메인에 있으면 노드 목록에는 안 보여서 프로세스로 센다."""
    n = 0
    for p in proc.glob("[0-9]*/cmdline"):
        try:
            argv = p.read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue                           # 그사이 끝난 프로세스
        n += "launch" in argv[:4] and "mode:=real" in argv
    return n


def read_tool(rclpy, node, r) -> list:
    """활성 툴·TCP와 손끝·플랜지 위치를 읽어 설정과 비교한다 (읽기만)."""
    from dsr_msgs2.srv import GetCurrentPosx, GetCurrentTcp, GetCurrentTool, GetCurrentToolFlangePosx
    got = []
    for srv, name in ((GetCurrentTool, "tool/get_current_tool"), (GetCurrentTcp, "tcp/get_current_tcp"),
                      (GetCurrentPosx, "aux_control/get_current_posx"),
                      (GetCurrentToolFlangePosx, "aux_control/get_current_tool_flange_posx")):
        c = node.create_client(srv, f"/{r['id']}/{CONTROL}/{name}")
        res = None
        if c.wait_for_service(timeout_sec=CALL_S):
            f = c.call_async(srv.Request())
            rclpy.spin_until_future_complete(node, f, timeout_sec=CALL_S)
            res = f.result() if f.done() else None
        if res is None or not res.success:
            return [f"툴·TCP 설정을 읽지 못했습니다 ({name})"]
        got.append(res)
    tool, tcp, px, fl = got
    return tool_problems(r, tool.info, tcp.info, list(px.task_pos_info[0].data), list(fl.pos))


def judge(nodes, rid: str, n_stop: int, replies, n_real: int = 1) -> tuple[bool, list]:
    """(이름, 네임스페이스) 목록 → (OK인가, 이유들). ROS 없이 테스트할 수 있는 순수 함수."""
    why = []
    n_ctrl = sum(1 for name, _ in nodes if name == CONTROL)
    if n_ctrl != 1:
        why.append(f"두산 드라이버({CONTROL})가 {n_ctrl}개입니다 (1개여야 함)")
    if n_real != 1:
        why.append(f"이 PC에서 실제 로봇 브링업(mode:=real)이 {n_real}개 켜져 있습니다 (1개여야 함, 다른 도메인 포함)")
    if n_stop != 1:
        why.append(f"정지 서비스(motion/move_stop)가 {n_stop}개입니다 (1개여야 함)")
    for name, ns in sorted(set(nodes)):
        if name.startswith(HELPERS):
            continue
        ours = ns == f"/{rid}" and (name in OURS or name.startswith(OURS_PREFIX))
        if not ours:
            why.append(f"다른 노드: {ns.rstrip('/')}/{name}")
    if not replies or any(r is None for r in replies):
        why.append("드라이버가 응답하지 않습니다 (켜지는 중이면 30초 뒤 다시)")
    elif any(r != 0 for r in replies):
        why.append(f"로봇이 지금 움직이는 중입니다 (check_motion {list(replies)})")
    return not why, why


def main() -> int:
    r = load_config()["robot"]
    rid = r["id"]
    try:
        import rclpy
        from dsr_msgs2.srv import CheckMotion, MoveStop
    except ImportError as e:
        print(f"STOP ❌ ROS 환경이 없습니다: {e}\n  source tools/robot_env.sh")
        return 1
    rclpy.init()
    node = rclpy.create_node(ME)
    try:
        base = f"/{rid}/{CONTROL}/motion/"
        chk = node.create_client(CheckMotion, base + "check_motion")
        node.create_client(MoveStop, base + "move_stop")        # 개수를 세기 위해서만. 부르지 않는다
        time.sleep(LOOK_S)
        replies = []
        if chk.service_is_ready():
            for _ in range(N_CALL):
                f = chk.call_async(CheckMotion.Request())
                rclpy.spin_until_future_complete(node, f, timeout_sec=CALL_S)
                replies.append(f.result().status if f.done() and f.result() else None)
        nodes = node.get_node_names_and_namespaces()
        ok, why = judge(nodes, rid, node.count_services(base + "move_stop"), replies, real_launches())
        if replies and None not in replies:
            why += read_tool(rclpy, node, r)
            ok = not why
    finally:
        node.destroy_node()
        rclpy.shutdown()
    print(f"ROS 도메인 {os.environ.get('ROS_DOMAIN_ID', '0')}, 노드 {len(nodes)}개, check_motion 응답 {replies}")
    if ok:
        print("OK ✅ 우리 드라이버 1개만 있고, 툴·TCP 설정이 맞습니다")
        return 0
    print("STOP ❌ 로봇을 움직이지 마세요")
    for w in why:
        print("  -", w)
    return 1


if __name__ == "__main__":
    sys.exit(main())
