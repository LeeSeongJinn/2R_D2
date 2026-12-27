"""스피커가 음소거면 거기서 읽히는 소리는 방에 나지 않는다 (2026-12-27: 음소거 중에도 최대 0.125로 읽혔다)."""
import subprocess
import sys

import numpy as np
import pytest

from bedside_voice import speaker
from bedside_voice.vad import CHUNK


@pytest.mark.parametrize("out,want", [("Volume: 0.70 [MUTED]\n", False), ("Volume: 0.00\n", False),
                                      ("Volume: 0.70\n", True), ("", True), ("이상한 글", True)])
def test_audible(out, want):      # 알 수 없으면 소리가 나는 것으로 본다 (전과 같게)
    assert speaker.audible(out) is want


def test_no_wpctl_means_audible(monkeypatch):
    def boom(*a, **k):
        raise OSError("wpctl 없음")
    monkeypatch.setattr(subprocess, "run", boom)
    assert speaker.Sink()() is True


def test_sink_is_not_asked_for_every_chunk(monkeypatch):
    asked = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: asked.append(1) or subprocess.CompletedProcess(a, 0, "Volume: 0.5 [MUTED]"))
    sink = speaker.Sink(every_s=60)
    assert [sink(), sink(), sink()] == [False] * 3 and len(asked) == 1


class Stop(Exception):
    pass


@pytest.mark.parametrize("hear,count", [(False, 0), (True, 2)])
def test_listen_passes_sound_only_when_audible(monkeypatch, hear, count):
    got = []

    def stop(_):
        raise Stop
    monkeypatch.setattr(speaker.time, "sleep", stop)
    two = [sys.executable, "-c", f"import sys; sys.stdout.buffer.write(bytes({CHUNK * 8}))"]
    with pytest.raises(Stop):
        speaker.listen(got.append, lambda s: None, two, can_hear=lambda: hear)
    assert len(got) == count
