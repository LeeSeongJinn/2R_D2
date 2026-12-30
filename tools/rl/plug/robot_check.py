"""로봇에 붙인 모델 코드(bedside_robot/plug_learned.py)가 시뮬에서 배운 규칙(task.py)과 똑같이 움직이는지 본다. 로봇을 움직이지 않는다.
같은 시도를 둘로 돌려, 끝난 이유와 누른 횟수와 시간이 같은지 비교한다. 로봇 코드 쪽은 멀티탭이 돌아가 있는 것처럼 좌표와 힘을 돌려서 준다.
  venvs/sim/bin/python tools/rl/plug/robot_check.py --n 100
  venvs/sim/bin/python tools/rl/plug/robot_check.py --n 100 --torque none     토크 값이 틀리면 얼마나 나빠지는지 (none 0으로, flip 부호 반대, far 플랜지 기준)
"""
import argparse
import multiprocessing as mp
import types

import numpy as np
from hand import HERE, Hand, settings
from hands import answer
from rule import Opened, RulePlug
from task import Task

from bedside_robot.act_run import Halt
from bedside_robot.plug_learned import Brain, LearnedPlug

FILE, YAW, TCP = HERE / "plug_ppo_v1.npz", 0.7, 0.213


class LearnedSim(RulePlug, LearnedPlug):
    """팔을 움직이는 부분만 시뮬 손끝으로 바꾼 것 (rule.py와 같은 방법). 멀티탭이 베이스에서 YAW만큼 돌아가 있다."""

    def __init__(self, hand: Hand, brain: Brain, torque: str = ""):
        RulePlug.__init__(self, hand)
        self.brain, self.log, self.torque = brain, [], torque
        self.turn = np.array([[np.cos(YAW), -np.sin(YAW)], [np.sin(YAW), np.cos(YAW)]])
        self.thing["plug"] = {**self.thing["plug"], "pins": 0.0, "socket": [0.0, 0.0, 0.0, YAW + np.pi / 2]}
        self.arm = types.SimpleNamespace(wrench=self._read, joints=lambda: None, open_gripper=self.arm.open_gripper)

    def _read(self) -> np.ndarray:
        f = self.h.force()
        if self.torque == "none":
            f[3:] = 0
        elif self.torque == "flip":
            f[3:] *= -1
        elif self.torque == "far":                             # 손끝이 아니라 플랜지를 기준으로 잰 토크
            f[3:] += np.cross([0, 0, -TCP], f[:3])
        return np.r_[self.turn @ f[:2], f[2], self.turn @ f[3:5], f[5]]

    def _wrench(self, seconds: float = 0.0) -> np.ndarray:
        got = []
        for _ in range(5):
            if seconds:
                at = self.h.w.at
                self.h._run(seconds / 5, lambda _, at=at: at)
            got.append(self._read())
        return np.mean(got, 0)

    def _tip(self, _):
        x, y, z = self.h.w.at[:3]
        return np.r_[self.turn @ [x, y], z], 0.0

    def _slide(self, xy, z, text):
        super()._slide(tuple(self.turn.T @ xy), z, text)

    def _down(self, xy, z, force, text):
        self._stop_if()
        return self.h.move((*(self.turn.T @ xy), z, 0.0), force, np.r_[self.turn.T @ self.force0[:2], self.force0[2]])


def _start(torque: str):
    global H, T, B, TORQUE
    H, T, B, TORQUE = Hand(*settings()), Task(*settings()), Brain(FILE), torque


def one(seed: int) -> tuple:
    H.reset(seed)
    run, why = LearnedSim(H, B, TORQUE), ""
    try:
        run._plug()
    except Opened:
        pass
    except Halt as e:
        why = str(e)
    robot = (not why and H.in_hole(), run.tries, round(H.t, 2))
    o, end = T.reset(seed), T.over
    while not end:
        o, _, end = T.act(answer(B.net, o))
    return robot, (T.ok, T.n, round(T.h.t, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--torque", choices=("none", "flip", "far"), default="")
    a = p.parse_args()
    with mp.get_context("forkserver").Pool(a.workers, _start, (a.torque,)) as pool:
        got = pool.map(one, [1_000_000 + i for i in range(a.n)], chunksize=2)
    same = sum(r[:2] == t[:2] and abs(r[2] - t[2]) < 0.05 for r, t in got)
    for name, k in (("로봇 코드", 0), ("시뮬 규칙", 1)):
        ok = [g[k] for g in got if g[k][0]]
        print(f"{name}: 성공 {len(ok)} / {a.n}, 시간 가운데 {np.median([v[2] for v in ok]):.1f}초, 누른 횟수 가운데 {np.median([v[1] for v in ok]):.0f}")
    print(f"둘이 똑같은 시도: {same} / {a.n}")
    for i, (r, t) in enumerate(got):
        if not a.torque and (r[:2] != t[:2] or abs(r[2] - t[2]) >= 0.05):
            print("다름", 1_000_000 + i, r, t)
