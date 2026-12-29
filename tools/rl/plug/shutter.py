"""안전 덮개가 있는 구멍: 핀이 13.4mm 들어가면 막힌다 (끝까지 5.6mm 전, 실물 2026-12-29 1회). 덮개까지만 넣고 놓으면 되는 것으로 보고 기존 방식과 배운 모델(v1, 다시 학습하지 않음)을 센다. 로봇을 움직이지 않는다.
됨 = 로봇 코드가 놓기로 했고(plug.py의 rest), 그때 핀이 진짜로 rest 가까이 들어가 있다. 마지막에 위에서 누르는 것은 여기 없다.
  venvs/sim/bin/python tools/rl/plug/shutter.py --n 200
  venvs/sim/bin/python tools/rl/plug/shutter.py --n 200 --grip 0.035     손끝에서 구멍 면까지의 길이 (배울 때 22mm, 2026-12-29에 잡는 높이를 올려 35mm)
"""
import argparse
import multiprocessing as mp
from dataclasses import replace

import numpy as np
from hand import Hand, settings
from robot_check import FILE, LearnedSim
from rule import Opened, RulePlug

from bedside_robot.act_run import Halt
from bedside_robot.plug_learned import Brain

SHUT, STIFF = 0.0134, 40.0                                     # 막히는 깊이 (m), 막힌 뒤 버티는 힘 (N)


def cover(world) -> None:
    """덮개에 닿은 뒤로는 STIFF까지 버틴다."""
    step = world.step

    def covered(many: int = 1) -> None:
        free = world.dice
        if world.deep() > SHUT:
            world.dice = replace(free, rub=STIFF)
        step(many)
        world.dice = free
    world.step = covered


def _start(grip: float, torque: str) -> None:
    global H, B, TORQUE
    TORQUE = torque
    c, robot = settings()
    c["pins"]["grip"] = grip
    H, B = Hand(c, robot), Brain(FILE)
    cover(H.w)


def one(job: tuple) -> tuple:
    way, seed = job
    H.reset(seed)
    run, why = LearnedSim(H, B, TORQUE) if way == "rl" else RulePlug(H), "끝나지 않음"
    run.above = 1.0                                            # 덮개에 막히면 놓는다 (plug_trial.py --press와 같게)
    try:
        run._plug()
    except Opened:
        why = "" if H.w.deep() >= H.g["rest"] - 0.001 else "덜 들어갔는데 놓음"
    except Halt as e:
        why = str(e)
    return why, run.tries, H.t, H.w.deep(), H.w.peak


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--grip", type=float, default=0.022)
    p.add_argument("--torque", choices=("none", "flip", "far"), default="", help="모델에 넣는 토크 (robot_check.py와 같음). none: 0만")
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    with mp.get_context("forkserver").Pool(a.workers, _start, (a.grip, a.torque)) as pool:
        for way, name in (("rule", "기존 방식"), ("rl", "강화학습")):
            got = pool.map(one, [(way, 2_000_000 + i) for i in range(a.n)], chunksize=2)
            ok = [g for g in got if not g[0]]
            bad: dict = {}
            for g in got:
                if g[0]:
                    bad[g[0]] = bad.get(g[0], 0) + 1
            print(f"{name}: 됨 {len(ok)} / {a.n}", *([f"시간 평균 {np.mean([g[2] for g in ok]):.1f}초, 누른 횟수 가운데 {np.median([g[1] for g in ok]):.0f}, 깊이 {min(g[3] for g in ok) * 1000:.1f}~{max(g[3] for g in ok) * 1000:.1f}mm, 가장 큰 힘 {max(g[4] for g in ok):.0f}N"] if ok else []), bad or "", flush=True)
