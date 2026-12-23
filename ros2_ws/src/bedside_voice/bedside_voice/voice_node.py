"""마이크를 계속 듣는다. "멈춰"·"아파"는 Emergency, 나머지는 Utterance. 로봇은 움직이지 않는다.

실행 (ROS와 ros2_ws를 source하고 가상환경을 켠 뒤, 저장소 최상위에서):
    python -m bedside_voice.voice_node
"""
from __future__ import annotations

import queue
import threading
import time
import uuid

import rclpy
import yaml
from rclpy.node import Node

from bedside_core.dialog.emergency_words import EMERGENCY, classify, compact
from bedside_interfaces.msg import Emergency, Heartbeat, PatientPrompt, Utterance

from .mic import MicHealth
from .stt import clean_transcript
from .vad import CHUNK, SR, Endpointer


class VoiceNode(Node):
    def __init__(self, cfg: dict, prob, transcribe, speak):
        super().__init__("voice")
        self.cfg, self.transcribe, self.speak = cfg, transcribe, speak
        self.health = MicHealth(cfg["mic"]["stale_s"], cfg["mic"]["zero_s"])
        self.endpointer = Endpointer(prob, cfg["vad"])
        self.speaking = False
        self.overlap = False                    # 지금 말 구간이 안내 음성과 겹쳤는가
        self.failed = False                     # 글자 변환이 죽으면 "멈춰"를 못 듣는다 → 생존 신호를 끊는다
        self.jobs: queue.Queue = queue.Queue()
        self.says: queue.Queue = queue.Queue()
        self.pub_emergency = self.create_publisher(Emergency, "emergency", 10)
        self.pub_utterance = self.create_publisher(Utterance, "utterance", 10)
        self.pub_heartbeat = self.create_publisher(Heartbeat, "heartbeat", 10)
        self.create_subscription(PatientPrompt, "patient_prompt", lambda m: self.says.put(m.question), 10)
        self.create_timer(cfg["mic"]["heartbeat_s"], self._heartbeat)
        self.threads = [threading.Thread(target=self._work, daemon=True),
                        threading.Thread(target=self._talk, daemon=True)]
        for t in self.threads:
            t.start()

    def on_chunk(self, chunk) -> None:
        """마이크 조각 하나. 글자 변환은 다른 스레드에서 해서 듣기가 멈추지 않는다."""
        self.health.feed(chunk, time.monotonic())
        audio = self.endpointer.feed(chunk)
        self.overlap |= self.speaking
        if audio is not None:
            self.jobs.put((audio, self.overlap))
        if self.endpointer.buf is None:
            self.overlap = self.speaking

    def process(self, audio, speaking: bool) -> None:
        try:
            text, confidence = self.transcribe(audio)
        except Exception as e:
            self.failed = True
            self.get_logger().error(f"글자 변환 실패: {e}")
            return
        kind = classify(text)
        if kind:                                # 안내 중에도, 긴 말 속에서도 보낸다
            m = Emergency(kind=Emergency.EMERGENCY if kind == EMERGENCY else Emergency.STOP,
                          event_id=uuid.uuid4().hex, source="voice", text=text)
            m.header.stamp = self.get_clock().now().to_msg()
            self.pub_emergency.publish(m)
            return
        if speaking:                            # 로봇 자기 목소리
            return
        stt = self.cfg["stt"]
        text = clean_transcript(text, stt["min_chars"], stt["hallucinations"], stt["short_answers"])
        if not text or len(compact(text)) > stt["max_command_chars"]:
            return
        m = Utterance(request_id=uuid.uuid4().hex, text=text, confidence=float(confidence))
        m.header.stamp = self.get_clock().now().to_msg()
        self.pub_utterance.publish(m)

    def _heartbeat(self) -> None:
        if self.failed or not self.health.ok(time.monotonic()):
            return
        m = Heartbeat(source="voice")
        m.header.stamp = self.get_clock().now().to_msg()
        self.pub_heartbeat.publish(m)

    def _work(self) -> None:
        while (job := self.jobs.get()) is not None:
            self.process(*job)

    def _talk(self) -> None:
        while (text := self.says.get()) is not None:
            self.speaking = True
            try:
                self.speak(text)
            finally:
                self.speaking = False

    def close(self) -> None:
        self.jobs.put(None)
        self.says.put(None)
        for t in self.threads:
            t.join(timeout=2)


def main() -> None:
    import sounddevice as sd

    from . import tts
    from .stt import WhisperSTT
    from .vad import SileroVAD

    rclpy.init()
    path = rclpy.create_node("voice_config").declare_parameter("config", "ros2_ws/src/bedside_voice/config/voice.yaml").value
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    node = VoiceNode(cfg, SileroVAD(), WhisperSTT(cfg["stt"]), lambda t: tts.speak(t, cfg["tts"]))
    chunks: queue.Queue = queue.Queue()

    def listen() -> None:
        while True:
            node.on_chunk(chunks.get())

    threading.Thread(target=listen, daemon=True).start()
    try:
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=CHUNK,
                            callback=lambda d, *_: chunks.put(d[:, 0].copy())):
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()


if __name__ == "__main__":
    main()
