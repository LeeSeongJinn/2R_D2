"""tools/act/pour_trial.py --vla: 모델이 병까지 가고 컵 옆까지 옮긴다. 모델과 팔은 가짜, 로봇을 움직이지 않는다."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import pour_trial as pt  # noqa: E402
from fake_pour_model import FakeModel  # noqa: E402


def make(tmp_path, ask=lambda text: "", **model):
    cfg = pt.config("mock", None, True)
    st, w = pt.mock_station(cfg)
    st.watch = type("W", (), {"why": "", "__call__": lambda self: self.why})()
    t = pt.Trial(st, ask, say=lambda s: None, out=tmp_path)
    return t, st, w, FakeModel(t, **model).use()


def home(st, w) -> bool:
    return np.abs(w.joints() - st.cfg["start_joints"]).max() < 0.01


@pytest.mark.parametrize("off", [0.0, math.radians(1.0)])
def test_the_model_carries_and_the_measurement_pours(tmp_path, off):
    steps = []
    t, st, w, m = make(tmp_path, lambda text: steps.append(text) or "", off=off)
    assert t.once() == ("poured", "붓고 병을 제자리에 두었어요")
    assert {"grasp", "pour"} == set(m.asked) and home(st, w) and w.width() == 0.1
    assert np.hypot(w.bodies[0].x - 0.60, w.bodies[0].y) < 0.006                    # 병은 제자리에
    assert [e["event"] for e in t.events] == ["model_done", "pour_tilt", "pour_upright", "pour_done"]
    assert "컵 옆으로 옮기기 (모델)" in steps and "병 기울이기" in steps              # 모델이 움직이기 전과 기울이기 전에 묻는다


def opens(name, path, grip):
    return path, grip * 0 + 1


def nan(name, path, grip):
    return (path * np.nan if name == "pour" else path), grip


def wrong_place(name, path, grip):
    if name == "pour":
        path = path[:1].repeat(50, 0)
        path[1:, 5] += np.linspace(0.1, 1.5, 49)                                     # 들어 올린 자리에서 바로 기울이려 한다
    return path, grip


def stays(name, path, grip):
    return (path[:1] * 0 + stays.at() if name == "pour" else path), grip


@pytest.mark.parametrize("bend,said", [(opens, "그리퍼를 열려"), (nan, ""), (wrong_place, "떨어진 곳에서 기울이려"), (stays, "움직이지 않으려")])
def test_a_bad_answer_never_tilts_the_bottle_and_can_be_taken_back(tmp_path, bend, said):
    t, st, w, m = make(tmp_path, bend=bend)
    stays.at = w.joints
    result, why = t.once()
    assert result == "halted" and said in why
    assert "pour_tilt" not in [e["event"] for e in t.pouring.rec.events] and t.run.held
    assert t.back() == "" and home(st, w) and np.hypot(w.bodies[0].x - 0.60, w.bodies[0].y) < 0.006


def test_stopped_while_the_model_carries_it_goes_back_the_way_it_came(tmp_path):
    t, st, w, m = make(tmp_path)

    def bend(name, path, grip):
        if name == "pour" and m.asked.count("pour") == 2:
            st.watch.why = "사람이 멈춤"
        return path, grip
    m.bend = bend
    result, why = t.once()
    assert result == "halted" and "사람이 멈춤" in why
    assert t.back() == "" and home(st, w)


def test_no_model_file_no_start():
    cfg = pt.config("mock", None, True)
    cfg["smolvla_pour"]["sha256"] = ""
    with pytest.raises(SystemExit, match="정해지지 않았습니다"):
        pt.model(cfg)
