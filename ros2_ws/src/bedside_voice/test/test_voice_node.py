import time

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")
import yaml                                                     # noqa: E402
from pathlib import Path                                        # noqa: E402

from bedside_interfaces.msg import Emergency, Heartbeat, Utterance   # noqa: E402
from bedside_voice.vad import CHUNK                             # noqa: E402
from bedside_voice.voice_node import VoiceNode                  # noqa: E402

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "voice.yaml").read_text(encoding="utf-8"))
AUDIO = np.full(16000, 0.1, np.float32)
WAKE = CFG["wake"]["names"][0]


@pytest.fixture
def node():
    rclpy.init()
    said = {"text": ""}
    n = VoiceNode(CFG, prob=lambda c: 0.0, transcribe=lambda a: (said["text"], 0.9), speak=lambda t: None)
    n.said, n.got = said, []
    probe = rclpy.create_node("probe")
    for typ, topic in ((Emergency, "emergency"), (Utterance, "utterance"), (Heartbeat, "heartbeat")):
        probe.create_subscription(typ, topic, n.got.append, 50)

    def spin(sec=0.4):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=0.02)
            rclpy.spin_once(probe, timeout_sec=0.02)
    n.spin = spin
    spin()
    n.got.clear()
    yield n
    n.close()
    probe.destroy_node()
    n.destroy_node()
    rclpy.shutdown()


def of(node, typ):
    return [m for m in node.got if isinstance(m, typ)]


def test_emergency_goes_out_as_emergency_only(node):
    node.said["text"] = "아파"
    node.process(AUDIO, speaking=False)
    node.spin()
    assert [m.kind for m in of(node, Emergency)] == [Emergency.EMERGENCY]
    assert of(node, Emergency)[0].event_id and not of(node, Utterance)


def test_stop_is_heard_even_while_robot_speaks(node):
    node.said["text"] = "멈춰"
    node.process(AUDIO, speaking=True)
    node.spin()
    assert [m.kind for m in of(node, Emergency)] == [Emergency.STOP]


def test_utterance(node):
    node.said["text"] = WAKE + ", 물 갖다줘"
    node.process(AUDIO, speaking=False)
    node.spin()
    assert [m.text for m in of(node, Utterance)] == ["물 갖다줘"]


def hear(node, *texts):
    for text in texts:
        node.said["text"] = text
        node.process(AUDIO, speaking=False)
    node.spin()
    return [m.text for m in of(node, Utterance)]


def test_talk_without_wake_word_is_dropped(node):
    assert hear(node, "오늘 날씨 좋다", "응", "귀여운 강아지", "과자 맛있더라", "이리 줘") == []


def test_wake_word_alone_opens_the_next_utterance_once(node):
    assert hear(node, WAKE, "지금 몇 시야", "그건 뭐야") == ["지금 몇 시야"]


def test_answer_without_wake_word_only_after_a_question(node):
    node.said_by_robot("가져다 드렸어요")
    assert hear(node, "응") == []
    node.said_by_robot("물 맞나요?")
    assert hear(node, "응") == ["응"]


def test_answer_window_closes(node):
    node.said_by_robot("다시 말씀해 주세요")
    node.gate.until -= CFG["wake"]["answer_s"] + 1
    assert hear(node, "응") == []


@pytest.mark.parametrize("text", ["과자 달라고", "물 줘", "휴지 좀 주세요", "충전기 갖다줘", "물 마시고 싶어"])
def test_clear_request_for_an_item_needs_no_wake_word(node, text):
    assert hear(node, text) == [text]


def test_no_wake_words_means_everything_is_a_command(node):
    node.gate.on = False                                  # wake.engine: off
    assert hear(node, "저 물건 좀") == ["저 물건 좀"]


@pytest.mark.parametrize("text", ["멈춰", "아파"])
def test_emergency_needs_no_wake_word(node, text):
    node.said["text"] = text
    node.process(AUDIO, speaking=False)
    node.spin()
    assert of(node, Emergency)


def test_robot_voice_and_long_talk_are_dropped(node):
    node.said["text"] = "물 갖다줘"
    node.process(AUDIO, speaking=True)
    node.said["text"] = "어제 병원 앞에서 만난 사람이 물을 갖다 달라고 했어"
    node.process(AUDIO, speaking=False)
    node.spin()
    assert not of(node, Utterance)


def test_heartbeat_only_with_live_mic(node):
    node.spin(0.6)
    assert not of(node, Heartbeat)
    node.on_chunk(np.linspace(-0.1, 0.1, CHUNK, dtype=np.float32))      # 값이 일정한 신호는 음소거로 본다
    node.spin(0.3)
    assert of(node, Heartbeat)


def test_no_heartbeat_after_stt_failure(node):
    def boom(a):
        raise RuntimeError("stt")
    node.transcribe = boom
    node.process(AUDIO, speaking=False)
    node.on_chunk(np.linspace(-0.1, 0.1, CHUNK, dtype=np.float32))      # 값이 일정한 신호는 음소거로 본다
    node.got.clear()
    node.spin(0.6)
    assert not of(node, Heartbeat)


def test_speech_overlapping_tts_is_dropped_even_if_tts_ends_first(node):
    """말 구간은 침묵 0.7초 뒤에 끝난다. 그때 안내가 이미 끝났어도 로봇 목소리는 버려야 한다."""
    probs = iter([0.9] * 20 + [0.0] * 30)
    node.endpointer.prob = lambda c: next(probs)
    node.said["text"] = "물 갖다줘"
    node.speaking = True
    for i in range(50):
        if i == 20:
            node.speaking = False
        node.on_chunk(np.linspace(-0.1, 0.1, CHUNK, dtype=np.float32))      # 값이 일정한 신호는 음소거로 본다
    node.spin()
    assert not of(node, Utterance)


@pytest.mark.parametrize("word", ["응", "네", "예", "어"])
def test_one_syllable_answers_get_through(node, word):
    node.said_by_robot("물 맞나요?")
    node.said["text"] = word
    node.process(AUDIO, speaking=False)
    node.spin()
    assert [m.text for m in of(node, Utterance)] == [word]


# ── 로봇이 묻는 중에 한 긍정 대답 (2026-12-25, 사용자 요청) ──
def _say_over_robot(node, text, asking=True):
    node.asking = asking
    node.transcribe = lambda a: (text, 0.6)
    node.process(AUDIO, speaking=True)
    node.spin()


@pytest.mark.parametrize("word", ["응", "네", "맞아", "그래 줘"])
def test_yes_while_robot_asks_gets_through_without_wake_word(node, word):
    _say_over_robot(node, word)
    assert [m.text for m in of(node, Utterance)] == [word]


@pytest.mark.parametrize("text", ["아니", "응 아니로 대답해 주세요", "물 드릴까요", "맞나 봐"])
def test_other_speech_while_robot_asks_is_still_dropped(node, text):
    _say_over_robot(node, text)
    assert of(node, Utterance) == []


def test_yes_while_robot_is_not_asking_is_dropped(node):
    _say_over_robot(node, "응", asking=False)
    assert of(node, Utterance) == []


def test_window_does_not_reopen_after_answer_during_question(node):
    node.speak = lambda text: _say_over_robot(node, "응")
    node.says.put("물 드릴까요?")
    node.says.put(None)
    node.threads[1].join(timeout=2)
    node.spin()
    assert [m.text for m in of(node, Utterance)] == ["응"] and node.gate.until == float("-inf")


@pytest.mark.parametrize("heard,sent", [("물 드릴까요?  어", ["어"]), ("물 드릴까요 네 줘", ["네줘"]),
                                        ("물 드릴까요?", []), ("물 드릴까요 아니", ["아니"])])
def test_answer_recorded_together_with_the_question(node, heard, sent):
    # 마이크가 로봇의 질문과 대답을 한 덩어리로 녹음한다 (2026-12-25 시뮬에서 확인)
    node.asked = "물 드릴까요?"
    _say_over_robot(node, heard)
    assert [m.text for m in of(node, Utterance)] == sent


@pytest.mark.parametrize("asked,heard,sent", [
    ("드릴지 말지 말씀해 주세요", "드릴지 말지 말씀해 주세요  갖다 달라고", ["갖다달라고"]),      # 실물 2026-12-26: 통째로 버려졌다
    ("컵 드릴까요?", "컵을 드릴까요? 갖다 줘", ["갖다줘"]),                                       # 안내가 조금 다르게 적혀도
    ("드릴지 말지 말씀해 주세요", "말지 말씀해 주세요 응", ["응"]),                               # 안내의 앞부분이 잘려도
    ("컵 드릴까요?", "컵 드릴까요? " + WAKE + " 응", ["응"]),
    ("드릴지 말지 말씀해 주세요", "드릴지 말지 말씀해 주세요", []),                               # 로봇 목소리뿐
    ("드릴지 말지 말씀해 주세요", "드릴지 말지 말씀 해주세요.", []),
    ("컵 드릴까요?", "꼭 드릴까요?", []),
    ("드릴지 말지 말씀해 주세요", "말지 말씀해", []),
])
def test_only_the_robots_own_words_are_removed(node, asked, heard, sent):
    node.asked = asked
    _say_over_robot(node, heard)
    assert [m.text for m in of(node, Utterance)] == sent


def test_what_follows_a_statement_still_needs_a_wake_word_or_a_request(node):      # 묻지 않은 안내 뒤의 옆 대화
    assert over(node, "가져다 드렸어요", "가져다 드렸어요 오늘 날씨 좋다") == []
    assert over(node, "가져다 드렸어요", "가져다 드렸어요 컵 갖다줘") == ["컵갖다줘"]


def test_calling_the_nurse_needs_no_wake_word():      # 거절 뒤 환자가 부르는 길 (2026-12-25)
    from bedside_voice.voice_node import is_request
    wake = {"items": ["물"], "asks": ["줘"]}
    assert is_request("간호사 불러", wake) and is_request("간호사 불러 줘", wake) and is_request("간호사 호출", wake)
    assert not is_request("간호사가 왔네", wake)


def test_wake_word_alone_is_answered_so_the_patient_knows(node):     # 2026-12-25 사용자 요청
    spoken = []
    node.speak = spoken.append
    node.cfg = {**CFG, "wake": {**CFG["wake"], "reply": "네, 말씀하세요"}}   # 말로 대답하게 켠 경우
    assert hear(node, WAKE) == []
    end = time.monotonic() + 2
    while not spoken and time.monotonic() < end:
        time.sleep(0.01)
    assert spoken == ["네, 말씀하세요"]
    assert hear(node, "지금 몇 시야") == ["지금 몇 시야"]            # 대답한 뒤에도 다음 한 마디는 받는다


def test_wake_word_with_a_command_is_not_answered_twice(node):
    spoken = []
    node.speak = spoken.append
    hear(node, WAKE + " 물 갖다줘")
    time.sleep(0.2)
    assert spoken == []


@pytest.mark.parametrize("text", ["강호사 불러", "간호사 부르라고", "깐호사 불러줘", "간호원 호출"])
def test_nurse_call_as_really_heard_needs_no_wake_word(node, text):
    assert hear(node, text) == [text]


@pytest.mark.parametrize("text", ["간호사를 부를게요", "간호사가 왔네", "친구 불러"])
def test_talk_about_the_nurse_is_still_dropped(node, text):
    assert hear(node, text) == []


def over(node, asked, text):      # 안내 음성이 나가는 중에 들은 말
    node.asked, node.asking, node.speaking = asked, False, True
    node.said["text"] = text
    node.process(AUDIO, speaking=True)
    node.spin()
    return [m.text for m in of(node, Utterance)]


@pytest.mark.parametrize("asked,text,sent", [
    ("다시 말씀해 주세요", WAKE + " 물 줘", "물 줘"),
    ("다시 말씀해 주세요", "다시 말씀해 주세요 " + WAKE + " 물 줘", "물줘"),      # 안내와 한 덩어리로 녹음
    ("지금은 금식 중이에요", "간호사 불러", "간호사 불러"),
])
def test_wake_word_and_nurse_call_are_heard_while_robot_speaks(node, asked, text, sent):
    assert over(node, asked, text) == [sent]


@pytest.mark.parametrize("asked,text", [
    ("찾는 물건이 안 보여요. 다시 말씀해 주세요", "찾는 물건이 안 보여요 다시 말씀해 주세요"),   # 로봇 자기 목소리
    ("간호사를 부를게요", "간호사를 부를게요"),
    ("지금은 금식 중이에요", "저기 있는 거 달라고"),
])
def test_robot_voice_is_still_dropped(node, asked, text):
    assert over(node, asked, text) == []


@pytest.mark.parametrize("text", ["저거 가지고 와", "저기 있는거 달라고", "저거 줘"])
def test_pointing_request_needs_no_wake_word(node, text):
    node.gate.until = float("-inf")
    assert hear(node, text) == [text]


@pytest.mark.parametrize("text", ["저거 봐", "저거 말고 줘", "나 지갑 가지고 와서 괜찮아"])
def test_talk_that_points_without_asking_is_dropped(node, text):
    node.gate.until = float("-inf")
    assert hear(node, text) == []


class Who:
    """화자 확인 흉내. me가 거짓이면 타인."""

    def __init__(self, me=False, broken=False):
        self.me, self.broken, self.shorts = me, broken, []

    def check(self, audio, short):
        if self.broken:
            raise RuntimeError("x")
        self.shorts.append(short)
        return self.me, 0.9 if self.me else 0.1


def test_other_voice_cannot_command_or_wake(node):
    node.voice_id = Who()
    assert hear(node, WAKE + " 물 줘", "물 줘", WAKE, "물 줘") == []      # 호출어만 부른 뒤의 명령도 확인한다


def test_my_voice_commands(node):
    node.voice_id = Who(me=True)
    assert hear(node, WAKE + " 물 줘") == ["물 줘"]


@pytest.mark.parametrize("text", ["멈춰", "아파", "간호사 불러", "어지러워", "간호사"])
def test_anyone_can_stop_or_call(node, text):
    node.voice_id = Who()
    node.said["text"] = WAKE + " " + text if text == "간호사" else text
    node.process(AUDIO, speaking=False)
    node.spin()
    assert of(node, Emergency) or of(node, Utterance)


def test_short_answer_only_while_robot_asks(node):
    node.voice_id = Who(me=True)
    hear(node, WAKE + " 응")
    node.asking = True
    node.gate.asked(time.monotonic())
    hear(node, "응", WAKE + " 저거 줘")
    assert node.voice_id.shorts == [False, True, False]


def test_empty_or_unwanted_talk_is_not_checked(node):
    node.voice_id = Who(me=True)
    hear(node, "", "오늘 날씨 좋다")
    assert node.voice_id.shorts == []


def test_broken_check_keeps_listening(node):
    node.voice_id = Who(broken=True)
    assert hear(node, WAKE + " 물 줘") == ["물 줘"]
