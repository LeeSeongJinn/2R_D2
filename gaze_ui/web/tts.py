"""안내 음성 만들기 (edge-tts: Microsoft 신경망 음성, 인터넷 필요). 못 만들면 None → 화면이 브라우저 음성으로 읽는다.

목소리·빠르기는 팀 음성 노드(ros2_ws/src/bedside_voice/config/voice.yaml의 tts)와 같게 해서 로봇 전체가 한 목소리로 말한다.
안내 문장(고정 문구와 물건 이름)이 Microsoft 서버로 간다. 환자 이름 같은 개인정보는 넣지 않는다.
만든 소리는 메모리에만 두고 파일로 저장하지 않는다.
"""
import asyncio
import threading
from collections import OrderedDict

VOICE = "ko-KR-SunHiNeural"     # voice.yaml tts.edge_voice와 같게
RATE = "+10%"                   # voice.yaml tts.edge_rate와 같게
TIMEOUT_S = 8.0                 # voice.yaml tts.timeout_s와 같게. 넘으면 브라우저 음성으로
KEEP = 64                       # 메모리에 남길 문장 수 (같은 안내가 반복되므로)


class EdgeVoice:
    """prepare(글)로 미리 만들기 시작하고, get(글)로 받는다 (만드는 중이면 기다림)."""

    title = "edge-tts " + VOICE

    def __init__(self, voice=VOICE, rate=RATE, timeout=TIMEOUT_S, make=None):
        self.voice, self.rate, self.timeout = voice, rate, timeout
        self.make = make or self._edge                       # 시험에서 바꿔 끼운다
        self.lock = threading.Lock()
        self.done: OrderedDict = OrderedDict()               # 글 → mp3 bytes (실패면 None)
        self.busy: dict = {}                                 # 글 → threading.Event

    def _edge(self, text: str) -> bytes:
        import edge_tts

        async def go():
            out = bytearray()
            async for c in edge_tts.Communicate(text, self.voice, rate=self.rate).stream():
                if c["type"] == "audio":
                    out += c["data"]
            return bytes(out)
        return asyncio.run(asyncio.wait_for(go(), self.timeout))

    def prepare(self, text: str) -> None:
        with self.lock:
            if text in self.done or text in self.busy:
                return
            ev = self.busy[text] = threading.Event()
        threading.Thread(target=self._run, args=(text, ev), daemon=True).start()

    def _run(self, text, ev):
        try:
            data = self.make(text) or None
        except Exception as e:                               # 인터넷 없음, 패키지 없음 등 → 브라우저 음성
            print(f"안내 음성을 못 만들었어요 ({type(e).__name__}). 브라우저 음성으로 읽어요", flush=True)
            data = None
        with self.lock:
            self.done[text] = data
            while len(self.done) > KEEP:
                self.done.popitem(last=False)
            self.busy.pop(text, None)
        ev.set()

    def get(self, text: str):
        """mp3 bytes, 못 만들었으면 None."""
        self.prepare(text)
        with self.lock:
            ev = self.busy.get(text)
        if ev is not None:
            ev.wait(self.timeout + 1)
        with self.lock:
            data = self.done.get(text)
            if data is None:
                self.done.pop(text, None)                    # 실패는 기억하지 않는다 (인터넷이 돌아오면 다음에 다시)
            return data
