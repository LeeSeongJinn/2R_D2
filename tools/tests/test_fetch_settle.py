"""로봇 서버를 켤 때 홈으로 맞추기 (가짜 팔)."""
import os
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import fetch_server as srv  # noqa: E402


class Back:
    def __init__(self, then=None):
        self.then, self.saw = then, None

    def recover(self, ask, stopped):
        if not ask("홈으로 갑니다"):
            return False
        if self.then:
            self.then()
        self.saw = stopped()
        return not self.saw


def test_it_goes_home_only_after_a_person_agrees():
    assert srv.settle(Back(), lambda text: True)
    b = Back()
    assert not srv.settle(b, lambda text: False) and b.saw is None


def test_ctrl_c_while_going_home_stops_the_arm_instead_of_killing_the_program():
    before = signal.getsignal(signal.SIGINT)
    b = Back(lambda: os.kill(os.getpid(), signal.SIGINT))
    assert not srv.settle(b, lambda text: True) and b.saw == "사람이 멈춤"
    assert signal.getsignal(signal.SIGINT) is before
