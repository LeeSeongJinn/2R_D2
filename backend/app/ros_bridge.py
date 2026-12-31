"""받는 쪽. 구독만 한다 (보내는 것은 `--input`일 때의 ros_send.py): publisher, 액션·서비스 클라이언트를 만들지 않는다."""
from __future__ import annotations

from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage

from bedside_interfaces.msg import Emergency, Heartbeat, NurseCall, PatientPrompt, RobotStatus, ScreenBoxes, TaskStatus


class Bridge(Node):
    def __init__(self, state, camera_topic: str = ""):
        super().__init__("screen_backend", start_parameter_services=False)
        sub = lambda t, name, f: self.create_subscription(t, name, f, 10)
        seen = {}

        def changed(key: str, value) -> None:
            """단계가 바뀔 때만 로그를 남긴다. 환자가 한 말은 backend가 받지 않아 남지 않는다."""
            if seen.get(key) != value:
                seen[key] = value
                self.get_logger().info(f"{key}: {' '.join(str(v) for v in value if v != '')}")

        def on_task(m) -> None:
            changed("단계", (m.step, m.result, m.item, m.reason))
            state.on_task(request_id=m.request_id, step=m.step, result=m.result, item=m.item, reason=m.reason)

        def on_robot(m) -> None:
            stopped = m.state == RobotStatus.STOPPED
            changed("로봇", ("정지" if stopped else "동작 가능", m.reason, m.phase))
            state.on_robot(stopped, m.needs_release, m.phase, m.reason)

        sub(TaskStatus, "task_status", on_task)
        sub(RobotStatus, "robot_status", on_robot)
        sub(Heartbeat, "heartbeat", lambda m: state.on_voice() if m.source == "voice" else None)
        def on_prompt(m) -> None:
            if m.header.frame_id == "gaze":      # 이 화면이 보낸 시선 안내
                return
            self.get_logger().info(f"로봇 말: {m.question}")
            state.on_prompt(m.question)

        sub(PatientPrompt, "patient_prompt", on_prompt)
        if camera_topic:
            self.create_subscription(CompressedImage, camera_topic, lambda m: state.on_frame(bytes(m.data)),
                                     qos_profile_sensor_data)
        sub(ScreenBoxes, "screen_boxes", lambda m: state.on_boxes([(b.label, b.x, b.y, b.w, b.h) for b in m.boxes]))
        # 늦게 켜도 manager가 들고 있는 최근 호출을 받는다
        self.create_subscription(NurseCall, "nurse_call", lambda m: state.on_call(m.call_id, m.reason, m.urgent, m.header.stamp.sec + m.header.stamp.nanosec / 1e9),
                                 QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # 긴급은 voice에서 직접 받는다 (manager가 죽어도 보이게)
        sub(Emergency, "emergency", lambda m: state.on_call(m.event_id, "긴급 호출", True) if m.kind == Emergency.EMERGENCY else None)
