import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.gaze_calib import Calibration  # noqa: E402

GRID = [(x, y) for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9)]


def feats(x, y, n=10):
    return [[x + 0.001 * (i % 3), y - 0.001 * (i % 3), 0, 0, 0, 0, 0, 0] for i in range(n)]


def calibrated(path, points=GRID, version=2):
    c = Calibration(path, version)
    c.start()
    for p in points:
        c.add(p, feats(*p))
    return c, c.finish()


def test_fit_predicts_screen_point(tmp_path):
    c, result = calibrated(tmp_path / "c.npz")
    assert result["ok"] and result["err_pct"] < 10
    x, y = c.predict(feats(0.5, 0.5, 1)[0])
    assert abs(x - 0.5) < 0.05 and abs(y - 0.5) < 0.05
    x, y = c.predict(feats(0.9, 0.1, 1)[0])
    assert abs(x - 0.9) < 0.08 and abs(y - 0.1) < 0.08
    assert c.at


def test_too_few_points_is_refused(tmp_path):
    c, result = calibrated(tmp_path / "c.npz", GRID[:3])
    assert not result["ok"] and result["msg"]
    assert c.predict(feats(0.5, 0.5, 1)[0]) is None and not (tmp_path / "c.npz").exists()


def test_calibration_survives_restart(tmp_path):
    a, _ = calibrated(tmp_path / "c.npz")
    b = Calibration(tmp_path / "c.npz", 2)
    assert b.predict(feats(0.3, 0.7, 1)[0]) == a.predict(feats(0.3, 0.7, 1)[0])
    assert b.at == a.at


def test_other_version_is_ignored(tmp_path):
    calibrated(tmp_path / "c.npz")
    assert Calibration(tmp_path / "c.npz", 3).predict(feats(0.5, 0.5, 1)[0]) is None


def test_reset_removes_file(tmp_path):
    c, _ = calibrated(tmp_path / "c.npz")
    c.reset()
    assert not (tmp_path / "c.npz").exists() and c.predict(feats(0.5, 0.5, 1)[0]) is None and c.at == ""
