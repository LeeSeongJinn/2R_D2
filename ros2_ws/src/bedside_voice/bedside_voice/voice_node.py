"""마이크를 계속 듣는다. "멈춰"·"아파"는 Emergency, 나머지는 Utterance. 로봇은 움직이지 않는다.

실행 (ROS와 ros2_ws를 source하고 가상환경을 켠 뒤, 저장소 최상위에서):
    python -m bedside_voice.voice_node
"""
from __future__ import annotations

import json
import os
import queue
import re
import threading
import time
import uuid
from collections import deque
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

from bedside_core.dialog.emergency_words import EMERGENCY, STOP, calls_nurse, classify, compact, stop_count, stops, wants_help
from bedside_core.dialog.commands import NO, points_at
from bedside_core.dialog.fsm import FULL, is_yes
from bedside_core.env import load_env
from bedside_core.store.who import open_who
from bedside_interfaces.msg import Emergency, Heartbeat, PatientPrompt, RobotStatus, Utterance

from .mic import MicHealth
from .voice_id import load_voice_id
from .stt import clean_transcript, is_hotword_list, is_silent
from .vad import CHUNK, SR, Endpointer
from .wake import Gate


def after_wake(text: str, words: list):
    """호출어로 시작하면 그 뒤의 말, 아니면 None. 글자 사이의 띄어쓰기·문장부호는 무시한다."""
    for word in words:
        found = re.match(r"\W*" + r"\W*".join(map(re.escape, word)) + r"\W*", text)
        if found:
            return text[found.end():]
    return None


def is_request(text: str, wake: dict) -> bool:
    """물건(이름이나 "저거")과 달라는 말이 같이 있는지. 또는 간호사를 부르는 말인지 (거절 뒤 환자가 부르는 길)."""
    said = compact(text)
    if calls_nurse(said):
        return True
    asked = any(a in said for a in wake.get("asks", ()))
    return asked and (points_at(said) or any(i in said for i in wake.get("items", ())))   # "저거"는 문장 전체가 맞을 때만


def is_question(text: str) -> bool:
    return text.rstrip().endswith(("?", "주세요"))


def own_part(said: str, prompt: str) -> int:
    """로봇의 안내(prompt)와 이어서 녹음된 말(said)에서 앞의 안내가 몇 글자인지. 둘 다 compact한 글. 조금 다르게 적혔거나 앞이 잘려도 찾는다. 없으면 0."""
    if prompt and said.startswith(prompt):
        return len(prompt)
    if len(prompt) < 4:
        return 0
    if len(said) >= 4 and said in prompt:        # 안내의 한 토막뿐이다
        return len(said)
    for cut in range(1, len(prompt) // 2 + 1):   # 말소리 감지가 늦어 안내의 앞이 잘렸다
        if said.startswith(prompt[cut:]):
            return len(prompt) - cut
    for found in re.finditer(re.escape(prompt[-3:]), said):      # 안내의 끝 세 글자가 비슷한 자리에 있고, 거기까지가 안내와 비슷하다
        if abs(found.end() - len(prompt)) <= 3 and SequenceMatcher(None, said[:found.end()], prompt, autojunk=False).ratio() >= 0.8:
            return found.end()
    return 0


SHORT_YES = ("되돌려", "되돌려줘", "돌려", "돌려줘", "돌려놔", "해줘", "그렇게해", "저장해", "저장해줘")      # "되돌릴까요?"에 하는 짧은 승낙 (tools/integrated)


def without_wake(cfg: dict) -> dict:
    """호출어 없이 받는 설정. 등록한 목소리만 받을 때만 쓴다 (tools/integrated, 2026-12-29 사용자 결정). 긴 말도 부른 말처럼 받는다."""
    return {**cfg, "wake": {**cfg["wake"], "engine": "off"}, "stt": {**cfg["stt"], "max_command_chars": cfg["stt"]["max_called_chars"]}}


class VoiceNode(Node):
    def __init__(self, cfg: dict, prob, transcribe, speak, detect=None, chime=None, voice_id=None):
        """detect: 소리 조각 → 호출어가 들렸는지 (없으면 글자로만 찾는다). chime: "띵" 소리 (기다리지 않고 돌아와야 한다). voice_id: 등록한 목소리 확인 (없으면 모두 받는다)."""
        super().__init__("voice")
        self.cfg, self.transcribe, self.speak = cfg, transcribe, speak
        self.health = MicHealth(cfg["mic"]["stale_s"], cfg["mic"]["zero_s"], cfg["mic"]["floor"])
        self.endpointer = Endpointer(prob, cfg["vad"])
        self.gate, self.detect = Gate(cfg["wake"]), detect
        self.chime = chime or (lambda: None)
        self.voice_id = voice_id
        self.patient = lambda: ""               # 화면에서 고른 환자의 이름. ""이면 안 고름, None이면 알 수 없음 (bedside_core/store/who.py)
        self.quiet = False                      # True면 들은 말은 정지·긴급만 화면에 적는다. 받은 명령은 통합 프로그램이 적는다
        self.only_registered = False            # True면 목소리를 확인하지 못한 말도 버린다 (tools/integrated). 정지어·긴급어는 그래도 누구 말이든 받는다
        self.listening = True                   # 화면의 [음성 켬/끔]. False면 정지어·긴급어만 받는다
        self.called_until = float("-inf")       # 호출어만 부른 뒤 다음 한 마디를 기다리는 시각
        self.speaking = False
        self.asking = False                     # 지금(마지막) 안내가 대답을 묻는 말인가
        self.answered = False                   # 묻는 중에 이미 대답을 받았다
        self.asked = ""                         # 지금(마지막) 안내 문구
        self.moving = False                     # 로봇이 움직이는 중인가. "잠깐만"·"안 돼"를 정지로 받는다
        self.arm_on = False                     # 배달 중인가 (들고 서서 기다릴 때도)
        n = cfg["stop"]
        self.tail: deque = deque(maxlen=round(n["peek_tail_s"] * SR / CHUNK))      # 방금 들은 소리
        self.peek_at, self.peek_every = round(n["peek_after_s"] * SR / CHUNK), round(n["peek_every_s"] * SR / CHUNK)
        self.run = 0                            # 쉬지 않고 이어진 말의 조각 수
        self.peeked: dict = {}                  # 말이 끝나기 전에 먼저 보낸 정지·긴급 → 그 소리가 끝난 시각
        self.weak_end = float("-inf")           # 불분명한 정지어를 들은 소리가 끝난 시각. 다시 들리면 선다
        self.overlap = False                    # 지금 말 구간이 안내 음성과 겹쳤는가
        self.laptop = False                     # 지금 말 구간이 노트북에서 나는 다른 소리(영상 등)와 겹쳤는가
        self.played = self.spoke = float("-inf")      # 그 소리가 마지막으로 난 시각, 안내가 끝난 시각
        self.quiet_at = float("-inf")           # 안내가 끝난 시각 (spoke와 달리 알림음은 넣지 않는다)
        self.clean_at = float("-inf")           # 로봇 목소리를 지운 소리가 마지막으로 온 시각
        self.failed = False                     # 글자 변환이 죽으면 "멈춰"를 못 듣는다 → 생존 신호를 끊는다
        self.jobs: queue.Queue = queue.Queue()
        self.since = None                       # 지금 글자로 바꾸는 소리를 다 들은 시각
        self.says: queue.Queue = queue.Queue()
        self.pub_emergency = self.create_publisher(Emergency, "emergency", 10)
        self.pub_utterance = self.create_publisher(Utterance, "utterance", 10)
        self.pub_heartbeat = self.create_publisher(Heartbeat, "heartbeat", 10)
        self.create_subscription(PatientPrompt, "patient_prompt", lambda m: self.says.put(m.question), 10)
        self.create_subscription(RobotStatus, "robot_status", self._on_status, 10)
        self.create_subscription(String, "voice_setting", self._on_setting, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(cfg["mic"]["heartbeat_s"], self._heartbeat)
        self.threads = [threading.Thread(target=self._work, daemon=True),
                        threading.Thread(target=self._talk, daemon=True)]
        for t in self.threads:
            t.start()

    def on_chunk(self, chunk, clean: bool = False) -> None:
        """마이크 조각 하나. clean: 로봇 목소리를 지운 것 (echo.py). 그것이 오는 동안 원래 마이크는 고장·음소거를 볼 때만 쓴다."""
        now = time.monotonic()
        if clean:
            self.clean_at = now
        else:
            self.health.feed(chunk, now)
        if clean or not self._cleaned():
            self._hear(chunk)

    def _cleaned(self) -> bool:
        return time.monotonic() - self.clean_at <= self.cfg["echo"]["lost_s"]

    def _talking(self) -> bool:
        """지금 들리는 소리에 로봇 목소리가 섞일 수 있는지. 로봇 말을 거를 때는 말이 끝난 뒤의 울림까지."""
        e = self.cfg["echo"]
        return self.speaking or not e.get("talk_over", True) and time.monotonic() - self.quiet_at <= e["tail_s"]

    def _hear(self, chunk) -> None:
        """들을 조각 하나. 글자 변환은 다른 스레드에서 해서 듣기가 멈추지 않는다."""
        if self.detect:
            try:
                if self.detect(chunk):
                    self.gate.wake(time.monotonic())
            except Exception as e:              # 호출어 찾기가 죽어도 "멈춰"는 계속 들어야 한다
                self.detect = None
                self.get_logger().error(f"소리로 호출어를 찾지 못합니다. 글자로만 찾습니다: {e}")
        audio = self.endpointer.feed(chunk)
        self.overlap |= self._talking()
        playing = time.monotonic() - self.played <= self.cfg["laptop"]["hold_s"]
        self.laptop |= playing
        self.tail.append(chunk)
        if audio is not None:
            self._ask(audio, False)
        self.run = self.run + 1 if audio is not None or self.endpointer.buf is not None else 0      # 너무 길어 잘린 말은 이어진 말
        if self.arm_on and self.run >= self.peek_at and (self.run - self.peek_at) % self.peek_every == 0 and self.jobs.empty():
            audio = np.concatenate(self.tail)   # 옆에서 말소리가 이어져도 "멈춰"를 그 말이 끝날 때까지 기다리지 않는다
            self._ask(audio, True)
        if self.endpointer.buf is None:
            self.overlap, self.laptop = self._talking(), playing

    def on_speaker(self, chunk) -> None:
        """이 노트북 스피커로 나간 소리 조각. 로봇의 안내는 speaking으로 따로 안다."""
        n, now = self.cfg["laptop"], time.monotonic()
        if not self.speaking and now - self.spoke > n["own_s"] and np.abs(chunk).max(initial=0.0) > n["peak"]:
            self.played = now

    def _ask(self, audio, peek: bool) -> None:
        now = time.monotonic()
        self.jobs.put((now, audio, self.overlap, now - len(audio) / SR, peek, self.laptop))

    def show(self, line: str) -> None:
        """터미널에만 찍는다. ROS 로그는 파일로 남아서 환자가 한 말을 넣지 않는다."""
        if self.quiet and line.startswith(("들음", "목소리 확인")) and not line.endswith(("정지 보냄", "긴급 보냄", "정지", "로봇이 말하는 중")):
            return
        print(f"[voice] {line}", flush=True)

    def process(self, audio, speaking: bool, began: float | None = None, peek: bool = False, laptop: bool = False) -> None:
        """speaking, laptop: 안내 음성, 노트북에서 나는 다른 소리와 겹쳤는가. began: 말을 시작한 시각. peek: 아직 안 끝난 말의 끝부분. 정지·긴급만 찾는다."""
        started = time.monotonic()
        began = started if began is None else began
        try:
            text, confidence = (getattr(self.transcribe, "moving", self.transcribe) if self.arm_on else self.transcribe)(audio)      # 움직이는 동안은 정지어를 잘 듣는 쪽으로
        except Exception as e:
            self.failed = True
            self.get_logger().error(f"글자 변환 실패: {e}")
            return
        took = f"변환 {time.monotonic() - started:.1f}초, 소리 {len(audio) / 16000:.1f}초"
        loud = float(np.sqrt(np.mean(np.square(audio))))        # stt.command_rms를 정할 때 본다
        heard = f"들음 '{text.strip()}' ({took}, 확신 {confidence:.2f}, 크기 {loud:.3f})"
        casual = self.cfg["stop"].get("moving_words", True)      # "잠깐"·"안돼"처럼 평소에도 쓰는 말로도 세우는가
        kind = classify(text, casual and self.moving and not speaking)       # 안내 음성에 섞인 말은 확실한 정지어만
        if kind == EMERGENCY and self._others(audio):      # 다른 사람의 "아파". 같이 한 "멈춰"는 누구 말이든 듣는다
            kind = STOP if stops(text, casual and self.moving and not speaking) else None
            if kind is None:
                if not peek:
                    self.show(f"{self._hidden(heard)} → 버림: 다른 사람의 긴급한 말")
                return
        if kind and self.peeked.get(kind, float("-inf")) > began:      # 말이 끝나기 전에 이미 보낸 것
            return
        if peek and not kind:
            return
        if kind == STOP and self.arm_on and self._unsure(text, confidence, loud, began, began + len(audio) / SR, heard):
            return
        if peek:
            self.peeked[kind] = began + len(audio) / SR
        if kind:                                # 안내 중에도, 긴 말 속에서도 보낸다
            m = Emergency(kind=Emergency.EMERGENCY if kind == EMERGENCY else Emergency.STOP,
                          event_id=uuid.uuid4().hex, source="voice", text=text)
            m.header.stamp = self.get_clock().now().to_msg()
            self.pub_emergency.publish(m)
            self.show(f"{heard} → {'긴급' if kind == EMERGENCY else '정지'} 보냄")
            return
        if not self.listening:                  # 화면에서 음성을 껐다. 정지·긴급은 위에서 이미 보냈다
            return
        # 묻는 중에 한 긍정 대답은 받는다. 로봇이 묻는 말에는 긍정어를 넣지 않는다 (fsm)
        # 안내와 환자의 말이 한 덩어리로 녹음되면 앞의 안내를 떼고 남은 말로 본다
        own = own_part(compact(text), compact(self.asked)) if speaking or compact(text) == compact(self.asked) else 0
        reply = compact(text)[own:] if own else text
        if not reply:                           # 로봇이 한 말뿐이다
            return
        if speaking and not self.cfg["echo"].get("talk_over", True):      # 덜 지워진 로봇 목소리일 수 있다. 정지·긴급은 위에서 이미 보냈다
            said = compact(reply)
            short = self.asking and (is_yes(reply) or said in SHORT_YES) or len(said) <= self.cfg["voice_id"]["short_chars"] and any(w in said for w in NO + FULL)      # 그만두는 말("취소", "배불러")은 묻지 않았어도
            if not short and not wants_help(reply) and not calls_nurse(reply):
                self.show(f"{self._hidden(heard)} → 버림: 로봇이 말하는 중")
                return
        replied = False
        if (own or speaking and self._cleaned()) and not laptop:      # 로봇 목소리를 지웠으면 안내 중에 들린 것도 사람 말이다. 남은 말은 로봇의 목소리가 아니다. 조용할 때 들은 말과 똑같이 다룬다
            text, speaking, replied = reply, False, self.asking
            if replied:                         # 물은 뒤에는 호출어가 필요 없다. 붙여 말했으면 뗀다
                text = reply = after_wake(reply, self.cfg["wake"]["names"]) or reply
        answer = replied or speaking and not laptop and self.asking and is_yes(reply)
        wake = self.cfg["wake"]
        # 안내나 노트북 소리 중에도 호출어를 붙인 말과 간호사 호출은 받는다. 로봇은 "귀요미"·"간호사 불러"를 말하지 않는다
        over = (speaking or laptop) and not answer and (after_wake(reply, wake["names"]) is not None or calls_nurse(reply))
        over = over or (laptop and not speaking and wants_help(reply))        # 노트북 소리 때문에 도와달라는 말을 놓치지 않는다
        if answer or over:
            text = reply
        if (speaking or laptop) and not (answer or over):      # 로봇 자기 목소리, 영상 소리
            self.show(f"{self._hidden(heard)} → 버림: {'안내 음성과' if speaking else '노트북에서 나는 소리와'} 겹침")
            return
        # 등록한 목소리만 받을 때는 누구 말인지부터 본다. 다른 사람이 한 말은 내용을 보이지도 넘기지도 않는다 (2026-12-29 사용자). 정지·긴급은 위에서 이미 보냈다
        anyone = wants_help(text) or calls_nurse(text) or "간호사" in compact(text)
        if self.only_registered and not anyone and not self._mine(audio, text, heard):
            return
        if is_hotword_list(text, self.cfg["stt"].get("hotwords")):
            self.show(f"{heard} → 버림: 자주 쓰는 말 목록을 그대로 적음")
            return
        help_ = wants_help(text) or calls_nurse(text)
        if confidence < self.cfg["stt"].get("command_sure", 0) and not help_ and not self.asking:      # 잡음을 말로 잘못 적은 것. 물은 뒤의 대답("좋아" 0.37)에는 보지 않는다
            self.show(f"{heard} → 버림: 확신이 낮음")
            return
        named = after_wake(text, wake["names"])
        called = bool(compact(named or "")) or self.gate.on and began <= self.called_until    # 환자가 로봇을 부르고 한 말
        bare = self.gate.on and named is not None and not compact(named)      # 호출어만. 로봇이 움직이지 않으니 크기·화자를 보지 않는다
        if not help_ and not bare and is_silent(audio, self.cfg["stt"]["command_rms"]):       # 잡음을 "네"로 잘못 적어 출발하지 않게
            self.show(f"{heard} → 버림: 너무 작은 소리")
            if called:
                self._retry()
            return
        if self.gate.on and not answer:
            rest = after_wake(text, wake["names"])
            if rest is None and not help_ and began > self.gate.until and not is_request(text, wake):
                self.show(f"{heard} → 버림: 호출어 없음")
                return
            if rest is not None and not compact(rest):
                self.gate.wake(time.monotonic())
                self.called_until = time.monotonic() + wake["open_s"]
                self.show(f"{heard} → 호출어. 이어서 말하세요")
                if wake.get("reply"):                     # 들렸는지 환자가 알 수 있게
                    self.says.put(wake["reply"])
                else:
                    self._chime()
                return
            text = text if rest is None else rest
        stt = self.cfg["stt"]
        text = clean_transcript(text, stt["min_chars"], stt["hallucinations"], stt["short_answers"])
        limit = stt["max_called_chars" if called else "max_command_chars"]
        if not text or len(compact(text)) > limit and not help_:      # 도와달라는 말은 길어도 받는다
            self.show(f"{heard} → 버림: {'잡음' if not text else '너무 긴 말'}")
            if text and called:
                self._retry()
            return
        if not self.only_registered and not help_ and "간호사" not in compact(text) and not self._mine(audio, text, heard):
            return
        self.gate.close()                       # 한 마디를 받았으면 닫는다
        self.called_until = float("-inf")
        self.answered |= answer
        m = Utterance(request_id=uuid.uuid4().hex, text=text, confidence=float(confidence))
        m.header.stamp = self.get_clock().now().to_msg()
        self.pub_utterance.publish(m)
        self._chime()
        self.show(f"{heard} → 보냄")

    def _unsure(self, text: str, confidence: float, loud: float, began: float, end: float, heard: str) -> bool:
        """배달 중에 들은 불분명한 정지어인지. repeat_s 안에 다시 들리거나 한 번에 두 번 말했으면 아니다: 선다."""
        n = self.cfg["stop"]
        if confidence >= n.get("sure", 0) and loud >= n.get("loud", 0) or stop_count(text) >= 2:
            return False
        gap = began - self.weak_end + self.cfg["vad"]["pad_s"]      # 말 앞에 붙는 소리(pad_s)는 앞의 소리와 겹칠 수 있다
        if 0 <= gap <= n["repeat_s"] + self.cfg["vad"]["pad_s"]:
            self.weak_end = float("-inf")
            return False
        if gap > 0:                             # 겹치면 같은 말을 또 찾은 것이다 (peek). 두 번으로 세지 않는다
            self.weak_end = end
            self.show(f"{heard} → 불분명함. {n['repeat_s']:.0f}초 안에 다시 들리면 정지")
        return True

    def _others(self, audio) -> bool:
        """긴급어를 고른 사람(안 골랐으면 등록한 사람) 것만 받을 때, 다른 사람 말인지. 알 수 없으면(고장, 너무 짧음) 아니라고 본다: 선다."""
        if not self.only_registered or self.cfg["stop"].get("emergency_anyone", True) or not self.voice_id:
            return False
        try:
            who = self.patient()
            if who is None:
                return False
            ok, score = self.voice_id.check(audio, True, only=who) if who else self.voice_id.check(audio, True)      # 아플 때는 목소리가 달라서 낮은 기준으로
        except Exception:
            return False
        return not ok and score is not None

    def _hidden(self, heard: str) -> str:
        """등록한 목소리만 받을 때, 누구 말인지 모르거나 다른 사람 말이면 내용을 뺀다."""
        return re.sub(r"^들음 '.*' \(", "들음 (내용 숨김, ", heard, flags=re.S) if self.only_registered else heard

    def _mine(self, audio, text: str, heard: str) -> bool:
        """등록한 사람(환자를 골랐으면 그 사람)의 말인지. 아무도 안 골랐을 때는 확인이 고장 나면 받는다. "멈춰"와 도와달라는 말은 여기 오지 않는다."""
        hidden = self._hidden(heard)
        who = self.patient()
        if who is None:
            self.show(f"{hidden} → 버림: 지금 환자를 알 수 없음. 화면에서 다시 골라 주세요")
            return False
        if not self.voice_id:
            if who and self.cfg["voice_id"]["enabled"]:       # 누구 목소리인지 모른 채 고른 환자의 말로 받지 않는다
                self.show(f"{hidden} → 버림: {who} 님의 목소리를 확인할 수 없음 (등록이나 모델이 없음)")
                return False
            return True
        said = compact(text)                    # 낮은 기준은 물은 뒤의 짧은 승낙·거절에만. "저거 줘" 같은 명령은 아니다
        short = (self.asking and len(said) <= self.cfg["voice_id"]["short_chars"]
                 and (is_yes(text) or any(w in said for w in NO) or self.only_registered and said in SHORT_YES))
        try:
            ok, score = self.voice_id.check(audio, short, only=who) if who else self.voice_id.check(audio, short)
        except Exception as e:
            if self.only_registered or who:
                self.show(f"{hidden} → 버림: 목소리를 확인하지 못함 ({type(e).__name__})")
                return False
            self.get_logger().error(f"화자 확인 실패. 이번 말은 그냥 받습니다: {type(e).__name__}")
            return True
        if ok:                                  # 통과한 점수도 보여야 기준값을 맞출 수 있다
            self.show(f"목소리 확인 통과 (점수 {score}, {'짧은 대답 기준' if short else '명령 기준'})")
        else:
            self.show(f"{hidden} → 버림: {who + " 님의" if who else "등록한"} 목소리가 아님 (점수 {'없음' if score is None else score})")
        return ok

    def _chime(self) -> None:
        """"띵". 안내(speaking)로 치지 않아 바로 이어 말해도 받는다. 스피커로 나간 이 소리를 영상 소리로 보지 않는다."""
        self.spoke = max(self.spoke, time.monotonic() + self.cfg["tts"]["chime_mute_s"])
        self.chime()

    def _retry(self) -> None:
        """부르고 한 말을 못 받았다. 부름 한 번에 한 번만 알린다. 묻는 말이 아니라서 듣는 시간을 새로 열지 않는다."""
        self.called_until = self.gate.until = float("-inf")
        if self.cfg["wake"].get("retry"):
            self.says.put(self.cfg["wake"]["retry"])

    def _on_setting(self, m) -> None:
        """화면의 [음성]과 [소리]. {"listen": 참/거짓, "volume": 0~100}. 음성을 꺼도 "멈춰"와 "아파"는 듣는다."""
        try:
            s = json.loads(m.data)
            listen, volume = s["listen"], s["volume"]
        except (ValueError, KeyError, TypeError):
            return
        if isinstance(listen, bool) and type(volume) is int and 0 <= volume <= 100 and (listen, volume) != (self.listening, self.cfg["tts"].get("volume", 100)):
            self.listening, self.cfg["tts"]["volume"] = listen, volume
            self.show(f"화면에서: 음성 {'켬' if listen else '끔 (멈춰, 아파만 들음)'}, 로봇 말소리 {volume}%")

    def _on_status(self, m) -> None:
        """물건을 들고 서서 받기를 기다릴 때는 움직이는 중이 아니다. 그때 "잠깐만"으로 멈추면 환자가 받을 수 없다."""
        self.arm_on = m.state == RobotStatus.MOVING
        self.moving = m.state == RobotStatus.MOVING and m.phase not in self.cfg["stop"]["still"]

    def _heartbeat(self) -> None:
        now, since = time.monotonic(), self.since
        if self.failed or not self.health.ok(now):
            return
        if since is not None and now - since > self.cfg["stt"]["late_s"]:      # 글자 변환이 멎었거나 밀렸다. "멈춰"를 못 듣는다
            return
        m = Heartbeat(source="voice")
        m.header.stamp = self.get_clock().now().to_msg()
        self.pub_heartbeat.publish(m)

    def _work(self) -> None:
        while (job := self.jobs.get()) is not None:
            self.since = job[0]
            self.process(*job[1:])
            self.since = None

    def _talk(self) -> None:
        while (text := self.says.get()) is not None:
            self.asked, self.asking, self.answered = text, is_question(text), False
            if self.cfg["tts"].get("volume", 100) == 0:      # 소리를 껐다. 글은 화면에 나온다. 대답은 그대로 받는다
                self.said_by_robot(text)
                continue
            self.speaking = True
            try:
                self.speak(text)
            finally:
                self.spoke = self.quiet_at = time.monotonic()
                self.speaking = False
            self.said_by_robot(text)

    def said_by_robot(self, text: str) -> None:
        """로봇이 물었으면 대답은 호출어 없이 받는다."""
        if is_question(text) and not self.answered:
            self.gate.asked(time.monotonic())

    def close(self) -> None:
        self.jobs.put(None)
        self.says.put(None)
        for t in self.threads:
            t.join(timeout=2)


def main() -> None:
    import sounddevice as sd
    import torch

    from . import echo, speaker, tts
    from .stt import WhisperSTT
    from .vad import SileroVAD
    from .wake import make_detector

    torch.set_num_threads(1)    # 말소리 감지는 작아서 1개면 된다. 여러 개면 쉬지 않고 돌며 CPU를 쓴다
    rclpy.init()
    setting = rclpy.create_node("voice_config")
    path = setting.declare_parameter("config", "ros2_ws/src/bedside_voice/config/voice.yaml").value
    only = setting.declare_parameter("only_registered", False).value
    quiet = setting.declare_parameter("quiet", False).value
    no_wake = setting.declare_parameter("no_wake", False).value
    if no_wake and not only:
        raise SystemExit("[voice] 호출어 없이 받으려면 only_registered도 켜야 합니다")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = without_wake(cfg) if no_wake else cfg
    load_env(Path(".env"))                          # 호출어를 소리로 찾을 때의 키
    stt = WhisperSTT(cfg["stt"])
    voice_id = load_voice_id(cfg.get("voice_id", {}))
    if only and voice_id is None:
        raise SystemExit("[voice] 등록한 목소리를 확인할 수 없어 켜지 않습니다 (목소리 견본과 models/speaker를 확인하세요)")
    node = VoiceNode(cfg, SileroVAD(), stt, lambda t: tts.speak(t, cfg["tts"]), make_detector(cfg["wake"]),
                     (lambda: None) if no_wake else lambda: tts.chime(cfg["tts"]), voice_id)      # 호출어가 없으면 잡담마다 "띵" 하지 않게
    node.only_registered, node.quiet = only, quiet
    who = open_who(Path("."), mock=os.environ.get("ROS_DOMAIN_ID") == "77")
    if who:
        node.patient = who.name
    node.show(f"화자 확인: {'등록한 목소리만 받음' if voice_id else '꺼짐 (누구 목소리든 받음)'}")
    threading.Thread(target=tts.warm, args=([cfg["wake"]["retry"], *cfg["tts"]["warm"]], cfg["tts"]), daemon=True).start()
    chunks: queue.Queue = queue.Queue()

    def listen() -> None:
        while True:
            node.on_chunk(*chunks.get())

    threading.Thread(target=listen, daemon=True).start()
    if cfg["echo"]["use"]:
        threading.Thread(target=echo.listen, args=(Path(path).with_name("echo.conf"), lambda c: chunks.put((c, True)), node.show), daemon=True).start()
    threading.Thread(target=speaker.listen, args=(node.on_speaker, node.show), kwargs={"can_hear": speaker.Sink()}, daemon=True).start()
    try:
        node.show(f"마이크를 듣고 있어요 (글자 변환: {stt.device})")
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=CHUNK,
                            callback=lambda d, *_: chunks.put((d[:, 0].copy(), False))):
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()


if __name__ == "__main__":
    main()
