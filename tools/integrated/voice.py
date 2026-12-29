"""session.py와 음성 프로그램(bedside_voice.voice_node)을 잇는다. 음성은 따로 띄운 프로그램이라 글자 변환이 로봇 제어를 늦추지 않는다.

들은 말은 저장하지 않는다. "멈춰"와 "아파"는 LLM을 거치지 않고 바로 정지로 온다 (Ctrl+C와 같은 길). 비상정지 버튼을 대신하지 않는다.
"""
from __future__ import annotations

import ctypes
import os
import queue
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time

from bedside_core.dialog.emergency_words import EMERGENCY, calls_nurse, classify, compact, wants_help
from bedside_core.dialog.fsm import is_yes

from . import understand
from .settings import C

ITEMS = {"휴지": ("물티슈", "휴지", "티슈"), "컵": ("컵",), "물": ("생수", "물", "목말라", "목이말라", "목마르", "목이마르"), "충전기": ("충전기", "충전선")}
ASKS = ("줘", "주세요", "주라", "달라", "갖다", "가져", "가지고와", "건네", "필요해", "먹고싶", "마시고싶", "마실래", "따라", "뽑아", "목말라", "목이말라", "목마르", "목이마르")
MEMORY = ("저장", "기억", "되돌", "원래", "처럼", "대로", "제자리", "돌려")      # 이 말이 있으면 물건 이름이 있어도 저장·되돌리기 쪽이다 (LLM이 본다)
TALK = MEMORY + ("아까", "그때", "전에", "어제", "그저께", "시간대", "정리", "갖다놔", "갖다놓", "가져다놔", "가져다놓", "되놔")      # 호출어 없이 듣는 동안 LLM에 보낼 말. 나머지 잡담은 이 PC 밖으로 보내지 않는다
NOT = ("지마", "지말", "말고", "안줘", "필요없", "싫", "가져가", "치워", "됐어", "아니")
_PLUG = re.compile("(?:[꽂꼽]아?|연결(?:해|좀)?)(?:줘|주세요|주라|주시|주실|주면|줄래|줄수|달라|봐줘)|(?:[꽂꼽]아|연결해)(?:요|라)?$|[꽂꼽]기$")
_ABOUT_PLUG = re.compile("[꽂꼽]|(?:충전[기선]|어댑터).*연결")       # 꽂기에 관한 말. 가져다주기로 듣지 않는다
_UNPLUG = re.compile("충전[기선][을를]?좀?(?:뽑|빼|뺴)")
NO_NURSE = "여기서는 간호사를 부르지 못해요. 옆 사람을 직접 불러야 해요"
ALOUD = ("건네줄 곳으로 가요", "위로 살짝 당기면 놓아요", "놓았어요", "휴지를 받아 주세요", "따랐어요", "둘러봅니다", "다시 찾")      # 일하는 중의 안내 가운데 소리로도 말할 것
TO_PERSON = "건네줄 곳으로 가요"                                 # give.py가 건네러 출발할 때 하는 말. 화면의 단계가 "건네기"로 바뀐다
NAMESPACE = "/integrated_" + re.sub(r"[^A-Za-z0-9]", "_", socket.gethostname())      # 이 PC의 환자 화면(tools/robot/screen.sh)과 같은 통로. 같은 망의 다른 PC에서 한 말로 이 로봇이 움직이지 않게 PC마다 다르다
LOST_S, READY_S, ANSWER_S, SAY_S = (C["voice"][k] for k in ("lost_s", "ready_s", "answer_s", "say_s"))


def wanted(text: str) -> list:
    """말에서 가져다 달라는 것들, 말한 차례대로. 달라는 말이 아니면 빈 목록 (움직이지 않는다)."""
    said = compact(text)
    if any(w in said for w in MEMORY + NOT) or _ABOUT_PLUG.search(said) or _UNPLUG.search(said):      # 꽂기는 plugs()가 본다. 빼는 것은 못 한다: 가져다주기로 듣지 않는다
        return []
    said = said.replace("물컵", "컵").replace("물티슈", "휴지")
    if "컵에" in said and "물" in said:                       # "컵에 물 따라 줘"
        said = said.replace("컵에", "")
    at = {job: min((said.find(w) for w in words if w in said), default=-1) for job, words in ITEMS.items()}
    found = sorted((job for job in at if at[job] >= 0), key=at.get)
    return found if any(a in said for a in ASKS) or said in ITEMS else []


def plugs(text: str) -> bool:
    """충전기를 꽂아 달라는 말인지. "꽂았어?", "꽂지 마"는 아니다."""
    said = compact(text)
    return said == "꽂기" or (any(w in said for w in ("충전기", "충전선", "어댑터")) and not any(w in said for w in NOT) and bool(_PLUG.search(said)))


class Screen:
    """환자 화면과의 통로: 단계를 알리고, 화면의 [멈춤]과 출발 전 [취소]를 받는다. 마이크는 없다 (글로 켰을 때)."""
    STOPPED = "사람이 화면에서 멈춤"

    def __init__(self):
        import rclpy
        from bedside_interfaces.msg import Emergency, Heartbeat, PatientPrompt, RobotStatus, TaskStatus, Utterance
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.signals import SignalHandlerOptions
        self.Prompt, self.Status, self.Task = PatientPrompt, RobotStatus, TaskStatus
        self.heard: queue.Queue = queue.Queue()
        self.beat = self.stopped = self.marked = float("-inf")
        self.busy = False                                     # 로봇이 움직일 수 있는 동안. 말이 끝나기 전에도 "멈춰"를 찾는다
        self.watch = None
        self.task = {"request_id": "", "step": "", "result": "idle", "item": "", "reason": ""}      # 환자 화면에 보일 것 (show)
        self.phase, self.by_screen = "", False
        ns = NAMESPACE
        ctx = Context()
        rclpy.init(context=ctx, signal_handler_options=SignalHandlerOptions.NO)
        self.node = Node("ear", context=ctx, namespace=ns)
        self.node.create_subscription(Utterance, "utterance", lambda m: self._hear(m.text), 10)
        self.node.create_subscription(Emergency, "emergency", self._stop, 10)
        self.node.create_subscription(Heartbeat, "heartbeat", lambda m: setattr(self, "beat", time.monotonic()), 10)      # 음성으로 켰을 때만 본다
        self.says = self.node.create_publisher(PatientPrompt, "patient_prompt", 10)
        self.status = self.node.create_publisher(RobotStatus, "robot_status", 10)
        self.tasks = self.node.create_publisher(TaskStatus, "task_status", 10)
        self.node.create_timer(0.2, self._report)
        ex = SingleThreadedExecutor(context=ctx)
        ex.add_node(self.node)
        threading.Thread(target=ex.spin, daemon=True).start()

    def close(self) -> None:
        self.node.context.shutdown()

    def _other(self, text: str) -> None:
        """취소가 아닌 말."""

    def speak(self, text: str) -> None:
        """소리는 음성으로 켰을 때만."""

    def mark(self) -> None:
        """새 일을 시켰다. 이보다 앞의 "멈춰"는 지난 일이다."""
        self.marked, self.by_screen = time.monotonic(), False

    def why(self) -> str:
        """멈출 이유. 멈추라는 말은 새 일을 시킬 때까지 남는다."""
        return self.STOPPED if self.stopped > self.marked else ""

    def aloud(self, line: str) -> None:
        """일하는 중의 안내 한 줄."""
        if TO_PERSON in line:
            self.phase = "이동"

    def _report(self) -> None:
        """음성 프로그램과 환자 화면에 지금 상태를 알린다."""
        task, S = self.task, self.Status
        halted = task["result"] == "stopped"
        why = "" if not halted else "화면 정지" if self.by_screen else "음성 정지" if self.stopped > self.marked else ""      # backend/app/state.py STOP_WHY의 말
        self.status.publish(S(state=S.STOPPED if halted else S.MOVING if self.busy else S.IDLE, phase=self.phase, reason=why))
        self.tasks.publish(self.Task(**task))

    def show(self, item: str = "", step: str = "", result: str = "idle", reason: str = "") -> None:
        """환자 화면에 보일 단계 (TaskStatus.msg). 로봇을 움직이지 않는다."""
        if result != "running" or step != self.task["step"]:
            self.phase = ""
        begins = step == "find" and result == "running" or result == "refused" and self.task["result"] != "running"
        self.task = {"request_id": str(time.monotonic()) if begins else self.task["request_id"], "step": step, "result": result, "item": item, "reason": reason}

    def _hear(self, text: str) -> None:
        """들은 말과 화면에서 누른 것. 움직이는 동안의 말은 나중에 버리므로(forget), 바로 들어야 하는 것은 여기서 본다."""
        if self.busy and compact(text) == "취소" and self.task["step"] == "find":      # 화면의 [취소]는 물건을 가지러 가기 전에만 있다
            self.stopped = time.monotonic()
            if self.watch is not None:
                self.watch.why = self.watch.why or self.why()
        else:
            self._other(text)

    def _stop(self, m) -> None:
        self.stopped, self.by_screen = time.monotonic(), m.source == "screen"
        if self.watch is not None and self.busy:
            self.watch.why = self.watch.why or self.why()
        if m.kind == m.EMERGENCY:
            self.speak(NO_NURSE)


class Voice(Screen):
    """화면에 더해 음성 프로그램까지 잇는다."""
    STOPPED = "사람이 말로 멈춤"

    def __init__(self, root, show_all: bool = False):
        """show_all: 버린 말과 이유, 목소리 점수까지 화면에 (말이 안 먹힐 때)."""
        super().__init__()
        libc = ctypes.CDLL(None)
        src = root / "ros2_ws/src"                            # 설치된 복사본은 옛 코드일 수 있다 (2026-12-29: 목소리 거절을 고쳤는데 옛것이 켜졌다)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(src / "bedside_voice"), str(src / "bedside_core"), os.environ.get("PYTHONPATH", "")])}
        self.child = subprocess.Popen(                        # Ctrl+C는 이쪽만 받고, 이 프로그램이 죽으면 마이크도 꺼진다
            [str(root / "venvs/bedside/bin/python"), "-m", "bedside_voice.voice_node", "--ros-args", "-r", f"__ns:={NAMESPACE}", "-p", "only_registered:=true", "-p", "no_wake:=true", "-p", f"quiet:={str(not show_all).lower()}"],
            cwd=root, env=env, stdin=subprocess.DEVNULL, start_new_session=True, preexec_fn=lambda: libc.prctl(1, signal.SIGTERM))

    def _other(self, text: str) -> None:
        if self.busy and calls_nurse(text):
            self.speak(NO_NURSE)
        else:
            self.heard.put(text)

    def ready(self) -> bool:
        """마이크와 글자 변환이 켜질 때까지 기다린다."""
        end = time.monotonic() + READY_S
        while time.monotonic() < end and self.child.poll() is None:
            if time.monotonic() - self.beat < LOST_S:
                return True
            time.sleep(0.1)
        return False

    def why(self) -> str:
        return super().why() or ("음성이 끊겨 멈추라는 말을 들을 수 없음" if self.busy and time.monotonic() - self.beat > LOST_S else "")

    def speak(self, text: str) -> None:
        if classify(text, True) is None:                      # 로봇이 스스로 한 말에 멈추지 않게, 정지어가 든 글은 소리 내지 않는다
            self.says.publish(self.Prompt(question=text))

    def aloud(self, line: str) -> None:
        """사람이 들어야 할 것만 소리로도 말한다."""
        super().aloud(line)
        if any(w in line for w in ALOUD):
            self.speak(line)

    def hear(self, prompt: str, wait_s: float = float("inf")) -> tuple:
        """(글, 말로 했는지). 말이든 터미널에 친 글이든 먼저 온 것. 시간이 다 되거나 멈추라고 하면 (None, True)."""
        self.busy = False
        if sys.stdin.isatty():
            import termios
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        began, end = time.monotonic(), time.monotonic() + wait_s
        if prompt:
            print(prompt, flush=True)
        while time.monotonic() < end:
            if self.child.poll() is not None:
                print("  음성 프로그램이 꺼졌습니다. 끝냅니다", flush=True)
                return "q", False
            if wait_s < float("inf") and self.stopped > began:
                break
            try:
                got = self.heard.get_nowait(), True
            except queue.Empty:
                if not select.select([sys.stdin], [], [], 0.03)[0]:
                    continue
                line = sys.stdin.readline()
                got = (line.strip() if line else "q"), False
            self.mark()
            self.busy = True
            return got
        return None, True

    def forget(self) -> None:
        """움직이는 동안 들은 말은 버린다."""
        while not self.heard.empty():
            self.heard.get_nowait()

    def sure(self, text: str) -> bool:
        """물어보고 답을 듣는다. 상관없는 말은 넘기고 계속 기다린다."""
        self.forget()
        self.speak(text)
        end, prompt = time.monotonic() + ANSWER_S, f"  {text} (편하게 대답하세요: \"응\", \"되돌려\", \"아니\" …)"
        while (left := end - time.monotonic()) > 0:
            got, spoken = self.hear(prompt, left)
            if got is None:
                break
            prompt = ""
            what = "yes" if not spoken and got == "" else "no" if not spoken and got in ("q", "Q") else meaning(text, got)
            if what != "unclear":
                print(f"  들음: {got}" if got else "", flush=True)
                if what == "no":
                    self.speak("네, 하지 않을게요")
                return what == "yes"
        print("  대답을 듣지 못해 하지 않았습니다", flush=True)
        self.speak("대답을 못 들어서 하지 않았어요")
        return False

    def soon(self, text: str, wait_s: float) -> bool:
        """움직이기 전에 알리고 잠깐 기다린다. 잘못 알아들었으면 "멈춰"로 그만둔다. 그만뒀으면 False."""
        print(f"  {text} (아니면 \"멈춰\")", flush=True)
        self.speak(text)
        end = time.monotonic() + wait_s
        while time.monotonic() < end and not self.why():
            time.sleep(0.03)
        return not self.why()

    def close(self) -> None:
        self.child.terminate()
        try:
            self.child.wait(3)
        except subprocess.TimeoutExpired:
            self.child.kill()
        super().close()


def about_table(text: str) -> bool:
    """저장·되돌리기에 관한 말로 보이는지."""
    return any(w in compact(text) for w in TALK)


_SAY = "응|웅|네|넵|예|어|그래|그래요|좋아|좋아요|맞아|맞아요|오케이|그럼|당연하지|되돌려|되돌려놔|돌려|돌려놔|되돌리자|저장|해|하자|해봐|진행해|시작해|부탁해|부탁해요"
_AGREE = re.compile(f"(?:그렇게|그대로|그걸로|이대로|원래대로|아까처럼|제자리로|얼른|빨리|어서|좀|{_SAY}|줘|주세요|줘요|라|요)*")


def meaning(question: str, answer: str) -> str:
    """대답의 뜻: "yes", "no", "unclear". 뻔한 말은 바로, 나머지는 LLM이."""
    said = compact(answer)
    if is_yes(answer) or answer.strip() in ("ㅇ", "ㅇㅇ", "ㅇㅋ", "ㄱ", "ㄱㄱ"):
        return "yes"
    if not said:
        return "unclear"
    if any(w in said for w in NOT):
        return "no"
    if _AGREE.fullmatch(said) and re.search(_SAY, said):
        return "yes"
    return understand.agree(question, answer)


def helps(text: str) -> bool:
    """도와달라는 말. 등록하지 않은 사람 것도 오므로 (voice_node.py) 여기에 물건 이름이 섞여 있어도 로봇을 움직이지 않는다."""
    return wants_help(text) or calls_nurse(text) or "간호사" in compact(text) or classify(text) == EMERGENCY
