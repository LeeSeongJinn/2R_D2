"""tools/robot/arm_halt.py의 판정. 로봇에 연결하지 않는다."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robot"))
from arm_halt import halt  # noqa: E402


def run(moving, joints, accepted=(True,)):
    t, sent = [0.0], []
    at = lambda seq: seq[min(int(t[0] / 0.15), len(seq) - 1)]      # noqa: E731

    def stop():
        sent.append(t[0])
        return accepted[min(len(sent), len(accepted)) - 1]
    ok = halt(stop, lambda: at(moving), lambda: at(joints), rest=lambda s: t.__setitem__(0, t[0] + s), now=lambda: t[0])
    return ok, len(sent)


STAND = [[0.1, 0.2]]


def test_a_standing_arm_is_told_to_stop_once():
    assert run([False], STAND) == (True, 1)


def test_it_keeps_sending_until_the_arm_stands():
    ok, sent = run([True] * 6 + [False], [[0.1 * i, 0.0] for i in range(6)] + [[0.5, 0.0]])
    assert ok and sent > 1


@pytest.mark.parametrize("moving,joints,accepted", [
    ([True], STAND, (True,)),                                      # 계속 움직인다고 함
    ([None], STAND, (True,)),                                      # 드라이버가 답하지 않음
    ([False], [None], (True,)),                                    # 관절값이 오지 않음
    ([False], STAND, (False,)),                                    # 정지를 받아들이지 않음
    ([False], [[0.1 * i, 0.0] for i in range(99)], (True,)),       # 섰다고 하지만 관절이 돈다
])
def test_what_is_not_sure_is_not_called_stopped(moving, joints, accepted):
    assert run(moving, joints, accepted)[0] is False
