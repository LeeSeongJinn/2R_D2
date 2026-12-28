"""시뮬이 맞게 계산하는지 본다. tools/tests/test_plug_sim.py가 venvs/sim으로 부른다. 로봇을 움직이지 않는다."""
import numpy as np
from hand import Hand, settings
from rule import rule
from world import Dice

h = Hand(*settings())


def run(dice, seed=1):
    h.reset(seed, dice)
    return rule(h), h.in_hole(), h.tries, h.w.peak


# 1. 평평한 면을 1mm 누르면 스프링만큼의 힘이 나온다
h.reset(1, Dice((0.006, 0.0), push_k=10000.0))
h.move((0, 0, h.g["pin"] - 0.001, 0))
f = h.w.true_force()
assert 9.0 < f[2] < 10.5 and np.hypot(*f[:2]) < 1.0, f
# 2. 구멍이 제자리면 첫 번에, 벗어나 있으면 찾아서 꽂는다
assert run(Dice())[:3] == ("", True, 1)
why, ok, tries, peak = run(Dice((0.0015, -0.0016)))
assert ok and not why and 1 < tries < 29 and peak < 20
# 3. 단자가 한계(8N)보다 세게 물면 실제 코드처럼 막혔다고 하고 선다
why, ok, _, peak = run(Dice(rub=12.0))
assert "막혔" in why and not ok and peak < 12
# 4. 구멍이 찾는 범위 밖이면 못 찾는다
why, ok, tries, _ = run(Dice((0.009, 0.0)))
assert "못 찾" in why and not ok and tries == 29
# 5. 같은 번호는 같은 결과
h.reset(7)
a = (rule(h), h.t, h.w.peak)
h.reset(7)
assert a == (rule(h), h.t, h.w.peak)
# 6. 모델이 무슨 답을 하든 찾는 범위를 넘지 않는다
from task import Task  # noqa: E402

t, rng = Task(*settings()), np.random.default_rng(0)
for seed in range(6):
    t.reset(seed)
    end = t.over
    while not end and t.n < 15:
        o, _, end = t.act(rng.normal(0, 5, 2))
        assert np.hypot(*t.h.w.at[:2]) <= t.g["search"] + 1e-6 and np.isfinite(o).all()
print("ok")
