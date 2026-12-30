"""녹음 도구: 마이크 없이 차례와 저장만 본다."""
import csv
import wave

import numpy as np
import pytest

from record import COMMANDS, ENROLL, SR, plan, run


def test_plan_has_every_person_and_condition():
    clips = plan("가", ["나", "다"])
    assert sum(c["condition"] == "등록" for c in clips) == 3 * len(ENROLL)
    for condition in ("조용", "소음"):
        assert {c["speaker"] for c in clips if c["condition"] == condition} == {"", "가", "나", "다"}
    mixed = [c for c in clips if c["condition"] == "겹침"]
    assert len(mixed) == 2 * len(COMMANDS) and {c["speaker"] for c in mixed} == {"가"}


def test_saves_each_clip_and_redo_replaces_it(tmp_path):
    levels, answers = iter([0.1, 0.5, 0.2]), iter(["", "r", "", "", "", ""])
    run(plan("가", [])[:2], tmp_path / "rec", lambda s: np.full(round(s * SR), next(levels), np.float32), lambda _: next(answers))
    rows = list(csv.DictReader(open(tmp_path / "rec/clips.csv", encoding="utf-8")))
    assert [r["file"] for r in rows] == ["001.wav", "002.wav"] and float(rows[0]["peak"]) == 0.5
    with wave.open(str(tmp_path / "rec/001.wav")) as w:
        assert w.getframerate() == SR and w.getnframes() == 6 * SR
        assert abs(np.frombuffer(w.readframes(1), "<i2")[0] - 16383) <= 1


def test_stopping_midway_keeps_what_was_recorded(tmp_path):
    def ask(_, n=[0]):
        n[0] += 1
        if n[0] == 3:
            raise KeyboardInterrupt
        return ""
    with pytest.raises(KeyboardInterrupt):
        run(plan("가", []), tmp_path / "rec", lambda s: np.zeros(round(s * SR), np.float32), ask)
    assert (tmp_path / "rec/001.wav").exists()
    assert len(list(csv.DictReader(open(tmp_path / "rec/clips.csv", encoding="utf-8")))) == 1
