"""안내 음성 (tts.EdgeVoice). 인터넷·edge-tts 없이 만드는 함수를 바꿔 끼워 시험한다."""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web"))
import tts  # noqa: E402


def test_same_sentence_is_made_once_and_kept_in_memory():
    calls = []
    v = tts.EdgeVoice(make=lambda t: calls.append(t) or b"mp3:" + t.encode())
    v.prepare("휴지, 이걸 가져다드릴까요?")
    assert v.get("휴지, 이걸 가져다드릴까요?") == "mp3:휴지, 이걸 가져다드릴까요?".encode()
    assert v.get("휴지, 이걸 가져다드릴까요?") and calls == ["휴지, 이걸 가져다드릴까요?"]


def test_get_waits_for_a_sentence_being_made():
    gate = threading.Event()
    v = tts.EdgeVoice(make=lambda t: gate.wait(2) and b"ok")
    v.prepare("가")
    threading.Timer(0.2, gate.set).start()
    t = time.time()
    assert v.get("가") == b"ok" and time.time() - t >= 0.15


def test_failure_gives_none_then_retries_next_time():
    state = {"up": False}

    def make(t):
        if not state["up"]:
            raise OSError("인터넷 없음")
        return b"ok"
    v = tts.EdgeVoice(make=make)
    assert v.get("가") is None                               # 화면은 브라우저 음성으로 읽는다
    state["up"] = True
    assert v.get("가") == b"ok"                              # 실패를 기억하지 않는다


def test_memory_keeps_only_recent_sentences():
    v = tts.EdgeVoice(make=lambda t: b"x")
    for i in range(tts.KEEP + 10):
        v.get(str(i))
    assert len(v.done) == tts.KEEP and "0" not in v.done


def test_voice_matches_the_team_voice_node():
    import yaml
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "..", "ros2_ws", "src", "bedside_voice", "config", "voice.yaml")))["tts"]
    assert (tts.VOICE, tts.RATE, tts.TIMEOUT_S) == (cfg["edge_voice"], cfg["edge_rate"], cfg["timeout_s"])
