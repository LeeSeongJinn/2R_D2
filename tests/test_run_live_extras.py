"""patches/run_live_extras.patch 적용 뒤: run_live가 액체 인식·LLM 의미 판정을 설치하고 D1~D7이 그대로 통과한다."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _mod():
    spec = importlib.util.spec_from_file_location("run_live_x", ROOT / "tools" / "run_live.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _mock_cfg():
    from leash_arm.config import load_config
    c = load_config()
    c["llm"]["provider"] = "mock"
    return c


def test_run_live_installs_extras(tmp_path):
    from leash_arm.voice import PrintTTS, Speaker
    p = _mod().build(_mock_cfg(), str(tmp_path), Speaker({}, engines=[PrintTTS()]), True)
    assert getattr(p, "liquid", None) is not None and getattr(p, "action_judge", None) is not None


def test_run_live_scenarios_still_pass(tmp_path, monkeypatch):
    m = _mod()
    monkeypatch.setattr(m, "load_config", lambda *a, **k: _mock_cfg())
    assert m.main(["--mock", "--no-tts", "--scenario", "all", "--log-dir", str(tmp_path)]) == 0


def test_run_live_accepts_config(tmp_path, monkeypatch, capsys):
    import pytest
    m = _mod()
    with pytest.raises(SystemExit):
        m.main(["--help"])
    assert "--config" in capsys.readouterr().out
