"""강화학습이 푸는 문제: 한 번 눌러 본 뒤 다음에 어디를 누를지 고른다. 로봇을 움직이지 않는다.

기존 plug.py와 같은 것: 3mm 들고 옮겨 천천히 내려가기, 6N에 닿으면 서기, 3mm 넘게 들어가면 구멍에 든 것으로 보고 8N까지 눌러 넣기, 가운데에서 3mm 안만 찾기, 240초.
첫 번째는 기존 방식과 똑같이 잰 자리(가운데)를 누른다. 모델은 두 번째부터 고른다.
다른 것: 다음 자리를 정해진 순서가 아니라 모델이 고른다. 들어가다 막히면 그만두지 않고, 그 깊이에서 옆으로 조금(1mm까지) 옮겨 다시 누른다.
한계는 모두 여기서 막는다. 모델의 답이 무엇이든 넘을 수 없다.
"""
from __future__ import annotations

import numpy as np
from hand import Hand

KEEP, EACH = 6, 11                       # 최근 KEEP번의 기록을 EACH개 숫자로
SIZE = KEEP * EACH + 3
MOST = 40                                # 이만큼 눌러도 못 꽂으면 실패
SHIFT, FIXES = 0.001, 5                  # 구멍 안에서 옮기는 한계, 이만큼 고쳐도 더 안 들어가면 빼고 다시 찾는다


class Task:
    def __init__(self, c: dict, robot: dict):
        self.h, g = Hand(c, robot), robot["things"]["adapter"]["plug"]
        self.g, self.pin, self.top = g, g["pin"], g["pin"] + g["clear"]

    def reset(self, seed: int, dice=None) -> np.ndarray:
        self.h.reset(seed, dice)
        self.log, self.n, self.inside, self.fixes, self.best, self.ok, self.why = [], 0, False, 0, 0.0, False, ""
        self.xy = np.zeros(2)
        o, _, self.over = self.act((0.0, 0.0))                 # over: 첫 번에 꽂혀서 고를 것이 없다
        return o

    def see(self) -> np.ndarray:
        """모델이 보는 것. 진짜 구멍 자리, 구멍 크기 같은 실물에서 모르는 값은 없다."""
        out = np.zeros(SIZE, np.float32)
        for i, row in enumerate(self.log[::-1][:KEEP]):
            out[i * EACH:(i + 1) * EACH] = row
        out[-3:] = self.inside, self.n / MOST, self.fixes / FIXES
        return out

    def _felt(self) -> np.ndarray:
        """선 자리에서 0.1초 동안 잰 힘과 토크의 평균 (내려오기 전과의 차이)."""
        got = []
        for _ in range(5):
            at = self.h.w.at
            self.h._run(self.h.poll, lambda _: at)
            got.append(self.h.force())
        return np.mean(got, 0) - self.air

    def act(self, a) -> tuple:
        """a: -1~1 두 개. (본 것, 점수, 끝났는지)"""
        h, g, t0, peak = self.h, self.g, self.h.t, max(15.0, self.h.w.peak)
        a = np.clip(np.asarray(a, float), -1, 1)
        a = a / max(1.0, float(np.hypot(*a)))
        self.n += 1
        if self.inside:
            x, y, z, _ = h.w.at
            to = self.xy + a * SHIFT
            to *= min(1.0, g["search"] / max(1e-9, float(np.hypot(*to))))
            if np.hypot(*(to - (x, y))) > 1e-4:                # 들지 않는다: 들면 단자의 마찰이 뒤집혀, 다시 누를 때 한계에 먼저 걸린다
                h.move((*to, z, 0.0), g["push_n"], self.air[:3])
            self.xy = np.array(h.w.at[:2])                     # 옮기다 닿아 섰으면 거기서 누른다
            done = h.move((*self.xy, 0.0, 0.0), g["push_n"], self.air[:3])
        else:
            self.xy = a * g["search"]
            h.move((*h.w.at[:2], self.top, 0.0))
            h.move((*self.xy, self.top, 0.0))
            self.air = np.mean([h.force() for _ in range(5)], 0)
            done = h.move((*self.xy, 0.0, 0.0), g["touch_n"], self.air[:3])
        z, f, was = h.w.at[2], self._felt(), self.inside
        deep = self.pin - z                                    # 손끝 높이로 아는 깊이. 진짜 깊이가 아니다
        self.log.append(np.r_[self.xy / g["search"], deep / self.pin, f[:3] / 10, f[3:] / 0.3, float(was), 1.0])
        self.inside = deep > g["catch"]
        gain = max(0.0, deep - self.best) if self.inside else 0.0
        self.best = max(self.best, deep)
        if self.inside:
            self.fixes = 0 if gain > 0.0005 or not was else self.fixes + 1
            if self.fixes >= FIXES and not done:               # 이 자리로는 안 된다
                self.inside, self.fixes, self.best = False, 0, 0.0
        r = gain / self.pin * 3 - (h.t - t0) / 5 - max(0.0, h.w.peak - peak) * 0.2
        end = done or z <= g["short"]
        if end:
            self.ok = h.in_hole()
            self.why = "" if self.ok else "꽂혔다고 했지만 덜 들어감"
            r += 10.0 if self.ok else -5.0
        elif self.n >= MOST or h.t > g["max_s"]:
            end, self.why = True, f"{self.n}번 눌러도 못 꽂음"
            r -= 5.0
        h.tries = self.n
        return self.see(), float(r), end
