"""ROS를 아는 파일. 구독만 한다: publisher, 액션·서비스 클라이언트를 만들지 않는다."""
from __future__ import annotations

from rclpy.node import Node

from bedside_interfaces.msg import Emergency, Heartbeat, NurseCall, PatientPrompt, RobotStatus, TaskStatus


class Bridge(Node):
    def __init__(self, state):
        super().__init__("screen_backend", start_parameter_services=False)
        sub = lambda t, name, f: self.create_subscription(t, name, f, 10)
        sub(TaskStatus, "task_status", lambda m: state.on_task(
            request_id=m.request_id, step=m.step, result=m.result, item=m.item, reason=m.reason))
        sub(RobotStatus, "robot_status", lambda m: state.on_robot(
            m.state == RobotStatus.STOPPED, m.needs_release, m.phase))
        sub(Heartbeat, "heartbeat", lambda m: state.on_voice() if m.source == "voice" else None)
        sub(PatientPrompt, "patient_prompt", lambda m: state.on_prompt(m.question))
        sub(NurseCall, "nurse_call", lambda m: state.on_call())
        # 긴급은 voice에서 직접 받는다 (manager가 죽어도 보이게)
        sub(Emergency, "emergency", lambda m: state.on_call() if m.kind == Emergency.EMERGENCY else None)
