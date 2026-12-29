"""시선 화면(fetch_app.py --manager)의 로봇 연결: 로봇 서버 대신 manager에 말로 보낸다. 로봇에 직접 명령하지 않는다.

RobotLink(robot_link.py)와 같은 모양(state, fetch, undo, stop)이라 flow.py는 그대로 쓴다.
화면에서 환자가 "예"를 한 뒤에 fetch가 불린다. "○○ 줘"를 보내고, manager가 그 요청의 확인 질문을 하면 "응"을 전한다.
manager의 환자 카드·안전 판단은 그 뒤에 그대로 돈다. 다른 요청이나 다른 물건의 질문에는 답하지 않는다.
"""
from __future__ import annotations

import threading
import time
import uuid

FRESH_S = 2.0        # manager·robot 소식이 이보다 오래되면 끊긴 것 (둘 다 0.5초 안에 다시 보낸다)
ACCEPT_S = 8.0       # 보낸 뒤 이 안에 manager가 그 요청을 말하지 않으면 안 받은 것
SCREEN_LOST_S = 3.0  # 실행 중에 화면이 이만큼 안 물으면 멈춘다
ENDS = {"done": "handed", "stopped": "failed", "refused": "refused", "not_found": "refused", "no_answer": "refused", "cancelled": "refused", "failed": "failed"}
WHY = {"not_found": "물건이 안 보여요", "no_answer": "대답이 없어 취소했어요", "cancelled": "취소했어요", "failed": "가져다 드리지 못했어요"}
PHASE = {"건네기": "handover", "돌아오기": "returning"}


ROBOT_DOMAIN, MOCK_DOMAIN = "60", "77"      # CLAUDE.md: 로봇 쪽 60, mock 77


def domain(env) -> str:
    return env.get("ROS_DOMAIN_ID") or ROBOT_DOMAIN


def screen_lost(flow_state: str, page_at: float, now: float) -> bool:
    return flow_state == "run" and now - page_at > SCREEN_LOST_S


class ManagerLink:
    enabled = True
    url = "manager (ROS)"
    stop_always = True   # 음성으로 시작한 일도 돌고 있을 수 있다: 화면이 어떤 상태든 중지는 로봇에 간다

    def __init__(self, names: dict, send, halt, release, clock=time.monotonic):
        """names: 부르는 이름 → 물건 id (items.yaml). send(글, 요청 번호), halt(): 정지, release() -> (됐는지, 이유)."""
        self.names, self.send, self.halt, self.release, self.clock = names, send, halt, release, clock
        self.lock = threading.RLock()
        self.task = self.robot = None          # 마지막 소식
        self.task_at = self.robot_at = 0.0
        self.job, self.prompt = None, ""

    # ───────── ROS에서 ─────────

    def on_task(self, request_id: str, step: str, result: str, item: str, reason: str) -> None:
        with self.lock:
            self.task, self.task_at = (request_id, step, result, item, reason), self.clock()
            j = self.job
            if not j or j["end"]:
                return
            if request_id != j["rid"]:
                if j["seen"] and result == "running":
                    self._end("failed", "다른 요청이 들어와 그만뒀어요")
                return
            j["seen"] = True
            if step == "confirm" and result == "running" and not j["answered"]:
                if item != j["item"]:
                    self._end("refused", "다른 물건을 물어서 보내지 않았어요")
                    return self.send("취소", uuid.uuid4().hex)
                j["answered"] = True
                self.send("응", uuid.uuid4().hex)
            elif result in ENDS:
                self._end(ENDS[result], reason or WHY.get(result, ""))

    def on_robot(self, stopped: bool, needs_release: bool, phase: str, reason: str) -> None:
        with self.lock:
            self.robot, self.robot_at = (stopped or needs_release, phase, reason), self.clock()

    def on_prompt(self, text: str) -> None:
        with self.lock:
            self.prompt = text

    def _end(self, result: str, message: str) -> None:
        self.job["end"] = (result, message)

    # ───────── flow.py에서 ─────────

    def state(self) -> dict:
        with self.lock:
            now, j = self.clock(), self.job
            if not self.task or not self.robot or now - min(self.task_at, self.robot_at) > FRESH_S:
                if j and not j["end"] and not j["halted"]:           # 어떻게 되는지 볼 수 없으면 세운다
                    j["halted"] = True
                    self.halt()
                return {"connected": False, "error": "manager나 robot 노드의 소식이 없어요"}
            out = {"connected": True, "mode": "manager", "result": "", "message": ""}
            stopped, phase, reason = self.robot
            if stopped or self.task[2] == "stopped":
                return {**out, "state": "stopped", "message": reason or "로봇이 멈췄어요"}
            if j and not j["end"] and not j["seen"] and now - j["at"] > ACCEPT_S:
                self._end("refused", self.prompt or "로봇이 받지 않았어요")
            if j and not j["end"]:
                return {**out, "state": PHASE.get(phase, "working")}
            if j and not j["told"]:                                  # 끝난 것은 바쁘더라도 한 번은 알린다
                j["told"] = True
            elif self.task[2] == "running":                          # 음성으로 시작한 일
                return {**out, "state": "working", "message": "다른 요청을 하는 중이에요"}
            if j:
                return {**out, "state": "idle", "result": j["end"][0], "message": j["end"][1]}
            return {**out, "state": "idle"}

    def fetch(self, item: str) -> dict:
        with self.lock:
            if item not in self.names:
                return {"accepted": False, "error": f"'{item}'은 아직 할 수 없어요"}
            d = self.state()
            if d.get("state") == "idle" and self.task[2] == "running":
                d = {"state": "working", "message": "다른 요청을 하는 중이에요"}
            if d.get("state") != "idle":
                return {"accepted": False, "error": d.get("error") or d.get("message") or "로봇이 바빠요"}
            rid = uuid.uuid4().hex
            self.job = {"rid": rid, "item": self.names[item], "at": self.clock(), "seen": False, "answered": False, "halted": False, "told": False, "end": None}
            self.prompt = ""
            self.send(f"{item} 줘", rid)
            return {"accepted": True}

    def undo(self, i: str) -> dict:
        return {"accepted": False, "error": "이 화면에서는 아직 되돌릴 수 없어요"}

    def stop(self) -> dict:
        self.halt()
        with self.lock:
            heard = self.robot is not None and self.clock() - self.robot_at <= FRESH_S
        return {"ok": True} if heard else {"ok": False, "error": "robot 노드의 소식이 없어요"}

    def nurse(self) -> None:
        self.send("간호사 불러", uuid.uuid4().hex)

    def camera(self):
        return None


def connect(names: dict) -> ManagerLink:
    """ROS에 잇는다. ROS를 source한 터미널에서 (rclpy, bedside_interfaces)."""
    import rclpy
    from rclpy.signals import SignalHandlerOptions

    from bedside_interfaces.msg import Emergency, PatientPrompt, RobotStatus, TaskStatus, Utterance
    from bedside_interfaces.srv import ReleaseStop

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)     # Ctrl+C와 kill은 화면 프로그램이 받는다 (안 그러면 안 꺼진다)
    node = rclpy.create_node("gaze_screen", start_parameter_services=False)
    pub, pub_stop = node.create_publisher(Utterance, "utterance", 10), node.create_publisher(Emergency, "emergency", 10)
    client = node.create_client(ReleaseStop, "release_stop")

    def send(text: str, request_id: str) -> None:
        pub.publish(Utterance(request_id=request_id, text=text, confidence=1.0))

    def halt() -> None:
        m = Emergency(kind=Emergency.STOP, event_id=uuid.uuid4().hex, source="screen", text="화면 멈춤")
        m.header.stamp = node.get_clock().now().to_msg()
        pub_stop.publish(m)

    def release() -> tuple:
        if not client.service_is_ready():
            return False, "로봇 프로그램이 꺼져 있어요"
        done = threading.Event()
        future = client.call_async(ReleaseStop.Request(released_by="screen"))
        future.add_done_callback(lambda _: done.set())
        if not done.wait(3.0):
            return False, "로봇이 답하지 않아요"
        return future.result().success, future.result().reason

    link = ManagerLink(names, send, halt, release)
    node.create_subscription(TaskStatus, "task_status", lambda m: link.on_task(m.request_id, m.step, m.result, m.item, m.reason), 10)
    node.create_subscription(RobotStatus, "robot_status",
                             lambda m: link.on_robot(m.state == RobotStatus.STOPPED, m.needs_release, m.phase, m.reason), 10)
    node.create_subscription(PatientPrompt, "patient_prompt", lambda m: link.on_prompt(m.question), 10)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    return link
