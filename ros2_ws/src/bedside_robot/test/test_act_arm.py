"""실제 팔 연결부. 가짜 DSR로만 시험한다."""
import numpy as np
import pytest
from test_real_arm import CFG, Client, Dr, Req

from bedside_robot.act_arm import ActArm
from bedside_robot.real_arm import RealArm, RobotError


class PathDr(Dr):
    state = 1

    def get_robot_state(self):
        return self.state

    def get_tool_force(self):
        return [1, 2, 3, 4, 5, 6]

    def amovej(self, j, vel, acc, time):
        self.moves.append(("j", j, vel, acc, time))
        return self.ret

    def amovesj(self, pts, vel, acc, time):
        self.moves.append(("sj", pts, vel, acc, time))
        return self.ret


def make(**kw):
    dr = PathDr(**{k: v for k, v in kw.items() if k in ("ticks", "ret")})
    a = dict(CFG["arm"], poll_s=0.001, stop_timeout_s=0.05, start_wait_s=0.01)
    return dr, ActArm(RealArm(a, dr, Client(dr, **{k: v for k, v in kw.items() if k in ("ready", "works")}), Req), None, {"joint": np.radians(6)})


def test_path_is_sent_in_degrees_with_its_time():
    dr, arm = make()
    arm.start_path(np.radians([[1] * 6, [2] * 6]), 3.0)
    kind, pts, vel, acc, t = dr.moves[0]
    assert kind == "sj" and np.allclose(pts, [[1] * 6, [2] * 6]) and vel == pytest.approx(6) and t == 3.0
    arm.start_path(np.radians([[2] * 6]), 1.0)
    assert dr.moves[1][0] == "j" and np.allclose(arm.force(), [1, 2, 3])


@pytest.mark.parametrize("kw,state,word", [({"ready": False}, 1, "정지 서비스"), ({}, 5, "스스로"), ({"ret": -1}, 1, "받지 않았")])
def test_does_not_start_when_it_cannot_stop_or_robot_refuses(kw, state, word):
    dr, arm = make(**kw)
    dr.state = state
    with pytest.raises(RobotError, match=word):
        arm.start_path(np.zeros((2, 6)), 1.0)
    assert not dr.moves or kw.get("ret") == -1


def test_stop_is_confirmed_or_raises():
    dr, arm = make(ticks=1000)
    arm.stop()
    assert dr.ticks == 0
    dr, arm = make(ticks=10 ** 6, works=False)
    with pytest.raises(RobotError, match="비상정지"):
        arm.stop()
