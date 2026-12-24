"""답 다듬기 (tools/act/policies.py). 모델 없이 시험한다."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
from policies import combine  # noqa: E402


def test_smoothing_keeps_a_curve_and_the_gripper_but_removes_shake():
    x = np.linspace(0, 1, 50)
    a = np.column_stack([10 * x**2 + k for k in range(6)] + [(x < 0.6).astype(float)])
    assert np.allclose(combine([a], 15), a)                                    # 2차 곡선은 그대로, 그리퍼는 안 건드린다
    noisy = a.copy()
    noisy[:, :6] += np.random.default_rng(0).normal(0, 0.5, (50, 6))
    before, after = (np.abs(np.diff(v[:, :6], 2, axis=0)).mean() for v in (noisy, combine([noisy], 15)))
    assert after < before * 0.2 and np.array_equal(combine([noisy], 15)[:, 6], a[:, 6])


def test_smoothing_matches_the_known_filter():
    signal = pytest.importorskip("scipy.signal")
    a = np.random.default_rng(1).normal(size=(50, 7))
    assert np.allclose(combine([a], 15)[:, :6], signal.savgol_filter(a[:, :6], 15, 2, axis=0))


def test_many_answers_are_averaged():
    assert np.allclose(combine([np.zeros((50, 7)), np.full((50, 7), 2.0)]), 1.0)
