"""로봇 서버를 묻지 않고 켜기 (--go). 팔은 쓰지 않는다."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import fetch_server as fs  # noqa: E402


def test_without_go_only_yes_starts(monkeypatch):
    for said, ok in (("yes", True), ("", False), ("응", False)):
        monkeypatch.setattr("builtins.input", lambda _: said)
        assert fs.confirmed(False, 5) is ok


def test_go_warns_and_waits_instead_of_asking(monkeypatch, capsys):
    waits = []
    monkeypatch.setattr("builtins.input", lambda text: pytest.fail("물었다: " + text))
    monkeypatch.setattr(fs.time, "sleep", waits.append)
    assert fs.confirmed(True, 5) and waits == [5]
    out = capsys.readouterr().out
    assert "비상정지" in out and "홈" in out and "그리퍼" in out and "Ctrl+C" in out


def test_ctrl_c_while_waiting_does_not_start(monkeypatch):
    def stop(_):
        raise KeyboardInterrupt
    monkeypatch.setattr(fs.time, "sleep", stop)
    assert not fs.confirmed(True, 5)


def test_after_a_stop_it_still_asks():
    """멈춘 뒤 다시 받는 것은 --go여도 사람이 정한다: FetchService에는 묻지 않는 ask를 넘기지 않는다."""
    src = Path(fs.__file__).read_text(encoding="utf-8")
    call = next(x for x in src.splitlines() if "svc = FetchService(" in x)
    assert "ask" not in call and "a.go" not in call
