"""환자 역할을 번갈아 하는 여러 명 등록 (2026-12-27 사용자 요청). 이름별로 쌓이고 서로 덮어쓰지 않는다."""
import numpy as np
import pytest

from bedside_voice.voice_id import people, remove_person, save, save_person

A, B, C = (np.eye(3, dtype=np.float32)[i] for i in range(3))


def prints_in(path):
    with np.load(path) as saved:
        return [tuple(v) for v in saved["prints"]]


def test_each_person_is_added_and_enrolling_again_replaces_only_that_person(tmp_path):
    f = tmp_path / "v.npz"
    save_person(f, "가", [A, A], "m.onnx")
    save_person(f, "나", [B, B], "m.onnx")
    assert people(f) == ["가", "나"]
    save_person(f, "가", [C], "m.onnx")
    assert people(f) == ["나", "가"] and prints_in(f) == [tuple(B), tuple(B), tuple(C)]


def test_file_made_before_names_is_kept_as_me(tmp_path):
    f = tmp_path / "v.npz"
    save(f, [A, A], "m.onnx")
    save_person(f, "조원", [B], "m.onnx")
    assert people(f) == ["나", "조원"] and len(prints_in(f)) == 3


def test_other_model_is_not_mixed_or_wiped(tmp_path):
    f = tmp_path / "v.npz"
    save_person(f, "가", [A], "m.onnx")
    with pytest.raises(ValueError):
        save_person(f, "나", [B], "other.onnx")
    assert people(f) == ["가"]


def test_remove_one_person_and_the_last_one_removes_the_file(tmp_path):
    f = tmp_path / "v.npz"
    save_person(f, "가", [A], "m.onnx")
    save_person(f, "나", [B], "m.onnx")
    assert remove_person(f, "가") and people(f) == ["나"]
    assert not remove_person(f, "없는 사람")
    assert remove_person(f, "나") and not f.exists() and people(f) == []
