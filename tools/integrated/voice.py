"""session.py와 음성 프로그램(bedside_voice.voice_node)을 잇는다. 음성은 따로 띄운 프로그램이라 글자 변환이 로봇 제어를 늦추지 않는다.

들은 말은 저장하지 않는다. "멈춰"와 "아파"는 LLM을 거치지 않고 바로 정지로 온다 (Ctrl+C와 같은 길). 비상정지 버튼을 대신하지 않는다.
"""
from __future__ import annotations

import ctypes
import os
import queue
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

from bedside_core.dialog.emergency_words import EMERGENCY, calls_nurse, classify, compact, wants_help
from bedside_core.dialog.fsm import FULL, is_yes

from . import understand
from .gate import harmful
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


_NAMED = re.compile(f"({'|'.join(w for words in ITEMS.values() for w in words if not w.startswith('목'))})(?:이|가|을|를|은|는|도|좀|만|랑|이랑|하고|요)?")


def mentioned(text: str) -> list:
    """달라는 말이 없어도 물건 이름이 한 낱말로 나온 것들. 움직이지 않고 "드릴까요?"만 묻는다 (2026-12-29 사용자). "선물", "물어보고"는 아니다."""
    said = compact(text)
    if any(w in said for w in MEMORY + NOT) or _ABOUT_PLUG.search(said) or _UNPLUG.search(said):
        return []
    job = {w: j for j, words in ITEMS.items() for w in words} | {"물컵": "컵"}
    found = (_NAMED.fullmatch(t.replace("물컵", "컵")) for t in re.split(r"[^0-9A-Za-z가-힣]+", text) if t)
    return list(dict.fromkeys(job[m[1]] for m in found if m))


def plugs(text: str) -> bool:
    """충전기를 꽂아 달라는 말인지. "꽂았어?", "꽂지 마"는 아니다."""
    said = compact(text)
    return said == "꽂기" or (any(w in said for w in ("충전기", "충전선", "어댑터")) and not any(w in said for w in NOT) and bool(_PLUG.search(said)))


def feeds(text: str) -> bool:
    """과자를 먹여 달라는 말인지."""
    said = compact(text)
    return any(w in said for w in ("과자", "간식")) and not any(w in said for w in NOT + MEMORY) and (said in ("과자", "간식") or any(a in said for a in ASKS + ("먹여", "먹을래")))


def ate(text: str) -> bool:
    """입 앞에서 기다릴 때 그만 먹겠다는 말인지. "그만"은 정지어라 여기 오지 않는다 (팔이 그 자리에 선다)."""
    return any(w in compact(text) for w in FULL + ("됐어", "취소"))


_ANSWER = re.compile(r"(확인|아니오) (\d+)")      # 화면의 [확인했어요], [아니오]가 보내는 글 (backend/app/input.py answer_text)
SAVE, BACK = "저장", "되돌리기"                    # 화면의 [저장]이 보내는 글과, 터미널에 치는 글
_CHOSEN = re.compile(rf"{BACK} (\w+)")            # 화면의 [되돌리기] 목록에서 고른 것: "되돌리기 <저장 번호>" (backend/app/main.py)
RELEASE, HOLDS = "놓기", "쥐고 섬"      # 화면의 [놓기]가 보내는 글, 물건을 쥔 채 선 것을 알리는 단계 (backend/app/state.py와 같은 글자)


class Screen:
    """환자 화면과의 통로: 단계를 알리고, 화면의 [멈춤]과 출발 전 [취소]를 받는다. 마이크는 없다 (글로 켰을 때)."""
    STOPPED = "사람이 화면에서 멈춤"
    asked, full = 0, False                                    # 확인 질문의 번호, 그만 먹겠다고 했는지

    def __init__(self):
        import rclpy
        from bedside_interfaces.msg import Emergency, Heartbeat, PatientPrompt, RobotStatus, TaskStatus, Utterance
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.signals import SignalHandlerOptions
        self.Prompt, self.Status, self.Task = PatientPrompt, RobotStatus, TaskStatus
        self.heard: queue.Queue = queue.Queue()
        self.answers: queue.Queue = queue.Queue()             # 확인 질문에 화면에서 누른 답 (번호, 예인지)
        self.beat = self.stopped = self.marked = float("-inf")
        self.busy = False                                     # 로봇이 움직일 수 있는 동안. 말이 끝나기 전에도 "멈춰"를 찾는다
        self.watch = None
        self.task = {"request_id": "", "step": "", "result": "idle", "item": "", "reason": ""}      # 환자 화면에 보일 것 (show)
        self.phase, self.by_screen = "", False
        ns = NAMESPACE
        ctx = Context()
        rclpy.init(context=ctx, signal_handler_options=SignalHandlerOptions.NO)
        self.node = Node("ear", context=ctx, namespace=ns)
        self.node.create_subscription(Utterance, "utterance", lambda m: self._hear(m.text, "screen" if m.header.frame_id == "screen" else True), 10)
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

    def _other(self, text: str, how=True) -> None:
        """취소가 아닌 말. 마이크가 없으므로 환자 화면에서 눈으로 고른 물건("컵 줘")뿐이다. 움직이는 동안 고른 것은 버린다."""
        if not self.busy and (wanted(text) or how == "screen" and (text in (RELEASE, SAVE) or _CHOSEN.fullmatch(text) or plugs(text) or feeds(text))):
            self.heard.put((text, how))

    def forget(self) -> None:
        """움직이는 동안 들은 말은 버린다."""
        while not self.heard.empty():
            self.heard.get_nowait()

    def hear(self, prompt: str) -> tuple:
        """(글, 어디서 왔는지: "screen" 화면, False 터미널). 터미널에 친 글이든 화면에서 고른 것이든 먼저 온 것."""
        self.busy = False
        self.forget()
        if sys.stdin.isatty():
            import termios
            termios.tcflush(sys.stdin, termios.TCIFLUSH)      # 움직이는 동안 미리 친 글은 버린다
        print(prompt, end=" ", flush=True)
        while True:
            try:
                got = self.heard.get_nowait()
            except queue.Empty:
                if not select.select([sys.stdin], [], [], 0.03)[0]:
                    continue
                line = sys.stdin.readline()
                got = (line.strip() if line else "q"), False
            self.mark()                                       # 이제부터의 [멈춤]만 이 일의 것이다
            self.busy = True
            return got

    def confirm(self, text: str) -> bool:
        """로봇 옆 사람에게 묻고 답을 기다린다: 환자 화면의 단추나 터미널의 Enter. 말로는 확인할 수 없다. 묻는 동안 멈추라고 하면 False.
        질문마다 번호가 다르다: 앞 질문에 누른 것이 이 질문의 답이 되지 않는다."""
        self.asked += 1
        while not self.answers.empty():
            self.answers.get_nowait()
        tty = sys.stdin.isatty()
        if tty:
            import termios
            termios.tcflush(sys.stdin, termios.TCIFLUSH)      # 미리 눌린 Enter가 답이 되지 않게
        print(f"  {text} (Enter = 예, q = 아니오. 환자 화면에서 눌러도 됩니다)", flush=True)
        self.task = {**self.task, "reason": f"{self.asked}\n" + re.sub(r"\bq\b", "[아니오]", text)}
        try:
            while not (self.watch or self.why)():
                try:
                    n, ok = self.answers.get_nowait()
                    if n == self.asked:
                        return ok
                except queue.Empty:
                    if tty and select.select([sys.stdin], [], [], 0)[0]:
                        return sys.stdin.readline().rstrip(" ") == "\n"      # 끊긴 터미널("")은 예가 아니다
                    time.sleep(0.03)
            return False
        finally:
            self.task = {**self.task, "reason": ""}

    def soon(self, text: str, wait_s: float) -> bool:
        """움직이기 전에 알리고 잠깐 기다린다. 잘못 알아들었으면 "멈춰"로 그만둔다. 그만뒀으면 False."""
        print(f"  {text} (아니면 \"멈춰\")", flush=True)
        self.speak(text)
        end = time.monotonic() + wait_s
        while time.monotonic() < end and not self.why():
            time.sleep(0.03)
        return not self.why()

    def speak(self, text: str) -> None:
        """소리는 음성으로 켰을 때만."""

    def mark(self) -> None:
        """새 일을 시켰다. 이보다 앞의 "멈춰"는 지난 일이다."""
        self.marked, self.by_screen = time.monotonic(), False

    def why(self) -> str:
        """멈출 이유. 멈추라는 말은 새 일을 시킬 때까지 남는다."""
        return "" if self.stopped <= self.marked else Screen.STOPPED if self.by_screen else self.STOPPED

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
        begins = step in ("find", "confirm") and result == "running" or result == "refused" and self.task["result"] != "running"
        self.task = {"request_id": str(time.monotonic()) if begins else self.task["request_id"], "step": step, "result": result, "item": item, "reason": reason}

    def holds(self) -> None:
        """물건을 쥔 채 서 있다고 알린다. 화면은 물건 대신 [놓기]를 누르게 한다. 다음 show까지 남는다."""
        self.phase = HOLDS

    def _hear(self, text: str, how=True) -> None:
        """들은 말과 화면에서 누른 것. 움직이는 동안의 말은 나중에 버리므로(forget), 바로 들어야 하는 것은 여기서 본다."""
        pressed = _ANSWER.fullmatch(text) if how == "screen" else None
        if pressed:
            self.answers.put((int(pressed[2]), pressed[1] == "확인"))
        elif self.busy and self.task["step"] == "eat" and ate(text):
            self.full = True
        elif self.busy and compact(text) == "취소" and self.task["step"] == "find":      # 화면의 [취소]는 물건을 가지러 가기 전에만 있다
            self.stopped, self.by_screen = time.monotonic(), how == "screen"
            if self.watch is not None:
                self.watch.why = self.watch.why or self.why()
        else:
            self._other(text, how)

    def _stop(self, m) -> None:
        self.stopped, self.by_screen = time.monotonic(), m.source == "screen" and m.kind != m.EMERGENCY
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
            [str(root / "venvs/bedside/bin/python"), "-m", "bedside_voice.voice_node", "--ros-args", "-r", f"__ns:={NAMESPACE}", "-p", f"config:={open_config(root)}", "-p", f"quiet:={str(not show_all).lower()}"],
            cwd=root, env=env, stdin=subprocess.DEVNULL, start_new_session=True, preexec_fn=lambda: libc.prctl(1, signal.SIGTERM))

    def _other(self, text: str, how=True) -> None:
        if self.busy and calls_nurse(text):
            self.speak(NO_NURSE)
        else:
            self.heard.put((text, how))

    def ready(self) -> bool:
        """마이크와 글자 변환이 켜질 때까지 기다린다."""
        end = time.monotonic() + READY_S
        while time.monotonic() < end and self.child.poll() is None:
            if time.monotonic() - self.beat < LOST_S:
                return True
            time.sleep(0.1)
        return False

    def lost(self) -> bool:
        """음성이 끊겼는지. "멈춰"를 들을 수 없다."""
        return time.monotonic() - self.beat > LOST_S

    def why(self) -> str:
        return super().why() or ("음성이 끊겨 멈추라는 말을 들을 수 없음" if self.busy and self.lost() else "")

    def speak(self, text: str) -> None:
        if classify(text, True) is None:                      # 로봇이 스스로 한 말에 멈추지 않게, 정지어가 든 글은 소리 내지 않는다
            self.says.publish(self.Prompt(question=text))

    def aloud(self, line: str) -> None:
        """사람이 들어야 할 것만 소리로도 말한다."""
        super().aloud(line)
        if any(w in line for w in ALOUD):
            self.speak(line)

    def hear(self, prompt: str, wait_s: float = float("inf")) -> tuple:
        """(글, 어디서 왔는지: True 말, "screen" 화면, False 터미널). 말이든 터미널에 친 글이든 먼저 온 것. 시간이 다 되거나 멈추라고 하면 (None, True)."""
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
                got = self.heard.get_nowait()
            except queue.Empty:
                if not select.select([sys.stdin], [], [], 0.03)[0]:
                    continue
                line = sys.stdin.readline()
                got = (line.strip() if line else "q"), False
            self.mark()
            self.busy = True
            return got
        return None, True

    def sure(self, text: str, names=()) -> bool:
        """물어보고 답을 듣는다. 상관없는 말은 넘기고 계속 기다린다. names: 물은 물건들 ("휴지 줘"도 승낙이다)."""
        self.forget()
        self.speak(text)
        end, prompt = time.monotonic() + ANSWER_S, f"  {text} (편하게 대답하세요: \"응\", \"네 주세요\", \"좋아\", \"아니\" …)"
        while (left := end - time.monotonic()) > 0:
            got, spoken = self.hear(prompt, left)
            if got is None:
                break
            prompt = ""
            what = "yes" if not spoken and got == "" else "no" if not spoken and got in ("q", "Q") else answer(got, names)
            if what != "unclear":
                print(f"  들음: {got}" if got else "", flush=True)
                if what == "no":
                    self.speak("네, 하지 않을게요")
                return what == "yes"
        print("  대답을 듣지 못해 하지 않았습니다", flush=True)
        self.speak("대답을 못 들어서 하지 않았어요")
        return False

    def close(self) -> None:
        self.child.terminate()
        try:
            self.child.wait(3)
        except subprocess.TimeoutExpired:
            self.child.kill()
        super().close()


def chosen_table(text: str) -> str:
    """화면의 목록에서 고른 저장 번호. 아니면 ""."""
    m = _CHOSEN.fullmatch(text)
    return m[1] if m else ""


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


# "드릴까요?"에 하는 승낙 (2026-12-29 사용자: "응"에만 답하지 말고). 말 전체가 이 말들로만 되어 있을 때만이다: "네가 마셔", "네 시에 와"는 아니다
_GIVE = "(?:갖다|가져다|건네|따라)?(?:주세요|주셔요|주십시오|주시면돼요|주라|줘요|줘봐|줘라|줘|줄래요|줄래|달라고요|달라고|달라)"
_YES = re.compile("(?:" + "|".join((
    "응+", "으응", "웅+", "엉", "어+", "넵+", "넹", "네에?", "예에?", "예스", "yes", "yeah", "ok", "okay", "오케이?", "오키", "콜",
    "그래요?", "그럼요?", "그렇지요?", "그렇죠", "좋아요?", "좋지요?", "좋죠", "좋습니다", "좋네요?", "맞아요?", "맞습니다", "당연하지요?", "당연하죠", "당연히", "당연", "물론이지요?", "물론이죠", "물론",
    _GIVE, "(?:가져|갖고|가지고)와(?:줘요?|주세요|요)?", "해줘요?", "해주세요", "부탁해요?", "부탁합니다", "부탁드려요", "부탁드립니다", "부탁할게요?",
    "(?:마실|먹을|받을|쓸)(?:래요?|게요?)", "할게요?", "마시고싶어요?", "먹고싶어요?", "마시자", "필요해요?", "필요합니다", "원해요?", "원합니다", "고마워요?", "목말라요?", "목이말라요?", "주면좋지요?", "주면좋겠어요?")) + ")")
_FILL = re.compile("(?:아|음|저|자|좀|나|저도|나도|한번|하나|한잔|빨리|얼른|어서|지금|바로|그거|그걸로|이걸로|그렇게|이요|요|드려요|감사합니다|감사해요)")
REFUSE = ("아뇨", "나중에", "이따", "다음에", "아직", "별로", "안마", "안먹", "안받", "안필요", "안좋", "안쓸", "안원", "못마", "못먹", "마시지않", "먹지않", "받지않", "좋아하지않", "필요하지않", "원하지않")
SHORT = ["웅", "엉", "넵", "넹", "콜", "줘", "내", "노"]               # 한 글자라도 버리지 않을 대답 (voice.yaml stt.short_answers에 더한다)


def _agrees(said: str) -> bool:
    """붙여 쓴 말(compact)이 승낙하는 말로만 되어 있고 하나는 있는지."""
    ways = {0: False}                                         # 여기까지 읽은 글자 수 → 승낙하는 말이 있었나
    for i in range(len(said)):
        if i in ways:
            for j in range(i + 1, len(said) + 1):
                part = said[i:j]
                yes = _YES.fullmatch(part) is not None
                if yes or _FILL.fullmatch(part):
                    ways[j] = ways.get(j, False) or ways[i] or yes
    return bool(said) and ways.get(len(said), False)


def answer(text: str, names=()) -> str:
    """말로 한 대답의 뜻. 누구 말이든 들어오므로 LLM에 보내지 않고 뻔한 말만 받는다. 나머지는 "unclear" (계속 기다린다)."""
    said = compact(text)
    if harmful(text):                                         # "컵 드릴까요?"에 "컵 던져 줘"는 승낙이 아니다 (게이트 1)
        return "no"
    if any(w in said for w in NOT + REFUSE) or said in ("취소", "안돼", "안돼요", "안해", "괜찮아", "괜찮아요", "노", "no"):
        return "no"
    asked = wanted(text)
    if asked and set(asked) <= set(names) and re.search(f"{_GIVE}$", said):      # "컵에 물 따라 줘". "물 가져다드릴게요"(로봇), "물 가져왔어"는 아니다
        return "yes"
    if names:                                                 # "응 휴지", "응 꽂아 줘"
        left = [t for t in re.split(r"[^0-9A-Za-z가-힣ㄱ-ㅎ]+", text) if t and not ((m := _NAMED.fullmatch(t)) and set(mentioned(t)) <= set(names))]
        text, said = " ".join(left), compact(" ".join(left))
    return "yes" if is_yes(text) or text.strip() in ("ㅇ", "ㅇㅇ", "ㅇㅋ", "ㄱ", "ㄱㄱ") or _AGREE.fullmatch(said) and re.search(_SAY, said) or _agrees(said) or said == "내" else "unclear"      # "네"를 "내"로 적기도 한다


def open_config(root) -> str:
    """누구 말이든 호출어 없이 받는 음성 설정을 logs/integrated/에 만든다 (2026-12-29 사용자: 목소리를 가리지 않고, 묻고 나서 움직인다). 나머지 값은 voice.yaml 그대로."""
    import yaml
    src, to = root / "ros2_ws/src/bedside_voice/config", root / "logs/integrated"
    c = yaml.safe_load((src / "voice.yaml").read_text(encoding="utf-8"))
    c["voice_id"]["enabled"] = False
    c["wake"]["engine"] = "off"
    c["stt"]["max_command_chars"] = c["stt"]["max_called_chars"]
    c["stt"]["short_answers"] = [*c["stt"]["short_answers"], *SHORT]
    c["echo"]["talk_over"] = False                            # 로봇이 말하는 동안에는 정지·긴급·도움과 짧은 대답만 듣는다 (2026-12-31 사용자: 로봇 목소리 걸러 줘)
    c["stop"].update(C["voice"]["stop"])                      # 움직이는 동안 불분명한 "멈춰"는 두 번 들려야 선다 (2026-12-31 사용자)
    c["stt"].update(C["voice"]["command"])                    # 작거나 확신이 낮은 말은 명령으로 받지 않는다 (2026-12-31 사용자: 민감도 조금 낮춤)
    c["tts"]["chime_hz"] = 0                                  # 잡담마다 "띵" 하지 않게
    c["tts"]["warm"] = [*c["tts"]["warm"], "충전기 꽂을까요?"]
    to.mkdir(parents=True, exist_ok=True)
    (to / "voice.yaml").write_text(yaml.safe_dump(c, allow_unicode=True), encoding="utf-8")
    shutil.copy(src / "echo.conf", to / "echo.conf")          # 음성 프로그램이 설정 옆에서 찾는다
    return str(to / "voice.yaml")


def helps(text: str) -> bool:
    """도와달라는 말. 여기에 물건 이름이 섞여 있어도 로봇을 움직이지 않는다."""
    return wants_help(text) or calls_nurse(text) or "간호사" in compact(text) or classify(text) == EMERGENCY
