"""고친 버그가 다시 생기지 않는지."""
from pathlib import Path


def test_web_robot_server_checks_patient_before_a_cup():
    """2026-12-24: 웹·시선 로봇 서버(serve_robot.py)가 환자 카드를 보지 않아 금식 환자에게도 컵을 건넸다."""
    src = (Path(__file__).resolve().parents[1] / "tools" / "serve_robot.py").read_text(encoding="utf-8")
    body = src[src.index("    def _fetch(self"):]
    assert body.index("self._check_patient(") < body.index("self.look(")     # 찾기·이동보다 먼저
