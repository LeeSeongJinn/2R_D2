"""로봇 목소리를 지운 마이크. 진짜 소리 장치는 쓰지 않는다."""
import sys

import numpy as np
import pytest
from test_voice_node import AUDIO, CFG, node, of  # noqa: F401
from bedside_interfaces.msg import Emergency, Utterance
from bedside_voice import echo
from bedside_voice.vad import CHUNK

LOUD = np.linspace(-0.1, 0.1, CHUNK, dtype=np.float32)


def heard(n):
    got = []
    n._hear = got.append
    return got


def test_the_cleaned_sound_is_used_while_it_comes_and_the_raw_mic_takes_over_when_it_stops(node):  # noqa: F811
    got = heard(node)
    node.on_chunk(LOUD)
    assert len(got) == 1                                   # 지운 소리가 아직 없다
    node.on_chunk(LOUD * 2, True)
    node.on_chunk(LOUD)
    assert len(got) == 2 and got[1][0] == pytest.approx(-0.2)
    node.clean_at -= CFG["echo"]["lost_s"] + 0.1           # 끊겼다
    node.on_chunk(LOUD)
    assert len(got) == 3


def test_a_dead_or_muted_microphone_is_still_noticed(node):  # noqa: F811
    """지운 소리가 계속 와도, 원래 마이크가 끊기면 생존 신호를 내지 않는다."""
    import time
    heard(node)
    node.on_chunk(LOUD, True)
    assert not node.health.ok(time.monotonic())
    node.on_chunk(LOUD)
    assert node.health.ok(time.monotonic())


@pytest.mark.parametrize("cleaned,sent", [(True, ["아니"]), (False, [])])
def test_what_is_heard_while_the_robot_speaks_is_the_patient_once_its_voice_is_removed(node, cleaned, sent):  # noqa: F811
    import time
    node.asked, node.asking = "컵 드릴까요?", True
    node.clean_at = time.monotonic() + 60 if cleaned else float("-inf")
    node.said["text"] = "아니"
    node.process(AUDIO, speaking=True)
    node.spin()
    assert [m.text for m in of(node, Utterance)] == sent


def test_stop_is_heard_while_the_robot_speaks_with_or_without_the_cleaned_sound(node):  # noqa: F811
    import time
    node.said["text"] = "멈춰"
    for at in (float("-inf"), time.monotonic() + 60):
        node.clean_at = at
        node.process(AUDIO, speaking=True)
    node.spin()
    assert len(of(node, Emergency)) == 2


def test_it_gives_up_instead_of_silently_using_the_raw_mic():
    got = []
    assert echo.once("x", got.append, is_ready=lambda: False, make=["sleep", "9"], record=["cat", "/dev/zero"], wait_s=0.3) == "켜지지 않음" and not got


def test_chunks_arrive_until_the_maker_dies():
    got = []
    say = [sys.executable, "-c", "import sys, time\nwhile True: sys.stdout.buffer.write(bytes(2048)); sys.stdout.flush(); time.sleep(0.01)"]
    assert echo.once("x", got.append, is_ready=lambda: True, make=["sleep", "0.6"], record=say) == "끊김"
    assert len(got) > 5 and got[0].shape == (CHUNK,)


def test_the_settings_main_reads_are_there():
    """main은 시험에서 켜지 않는다. 설정 이름이 틀려 진짜 음성 노드가 켜지다 죽었다 (2026-12-26: yaml은 on을 참으로 읽는다)."""
    import inspect
    import re
    from bedside_voice import voice_node
    for part, key in re.findall(r'cfg\["(\w+)"\]\["(\w+)"\]', inspect.getsource(voice_node)):
        assert key in CFG[part], (part, key)
    assert all(isinstance(k, str) for part in CFG.values() if isinstance(part, dict) for k in part)


def test_the_config_is_given_by_its_full_path(monkeypatch):
    """음성 노드는 짧은 경로로 켜진다. 그대로 넘기면 pipewire가 못 찾는다 (실물 2026-12-26)."""
    seen = []

    def popen(cmd, **kw):
        seen.append(cmd)
        raise OSError("시험")
    monkeypatch.setattr(echo.subprocess, "Popen", popen)
    with pytest.raises(OSError):
        echo.once("config/echo.conf", lambda c: None)
    assert seen[0][-1].startswith("/") and seen[0][-1].endswith("/config/echo.conf")
