"""규칙으로 만든 길을 0.1초 간격으로 답하는 가짜 붓기 모델. 시험과 pour_trial.py --mock --vla에만 쓴다. 로봇을 움직이지 않는다."""
import numpy as np

from bedside_core.safety import joint_path


class FakeModel:
    def __init__(self, trial, off: float = 0.0, bend=None):
        """off: 길에서 벗어나는 만큼 (rad). bend(할 일, 답 길, 답 그리퍼): 답을 망가뜨린다."""
        self.trial, self.off, self.bend, self.plan, self.asked = trial, off, bend, None, []
        self.up = False                                    # 다 기울인 뒤에는 세운다

    def use(self) -> "FakeModel":
        st, make = self.trial.st, self.trial.st.runner

        def runner(spot, plan, **kw):
            self.plan = plan
            return make(spot, plan, **kw)
        st.runner, st.policy, self.trial.model = runner, self.at("grasp"), self
        return self

    def at(self, name: str):
        class One:
            ask = staticmethod(lambda img, now, width: self._ask(name, np.asarray(now, float), width))
        return One

    def _ask(self, name: str, now, width) -> tuple:
        self.asked.append(name)
        c = self.trial.st.cfg
        if name == "grasp":
            whole = [q for n in ("far", "front", "near") for q in self.plan.legs[n]]
        else:
            p = self.trial.pouring.p
            f = (now[5] - p.tilt[0][5]) / (p.tilt[-1][5] - p.tilt[0][5])
            self.up = f > 0.99 or self.up and f > 0.01
            whole = p.tilt[::-1] if self.up else p.there()
        q = np.array(joint_path.even(whole[0], whole[1:], c["limits"], c["speed"], most=400))
        i = int(np.abs(q - now).max(1).argmin())
        path = q[np.minimum(np.arange(i + 1, i + 51), len(q) - 1)] + self.off
        grip = np.full(50, 1.0 if name == "grasp" else 0.0)
        return self.bend(name, path, grip) if self.bend else (path, grip)
