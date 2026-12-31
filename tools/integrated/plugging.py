"""충전기를 고정대에서 집어 멀티탭에 끝까지 꽂기. 순서, 사람 확인, 힘 한계는 tools/act/plug_trial.py --press 그대로다 (기존 방식만, 강화학습 모델은 승인 전).

확인은 로봇 옆 사람이 환자 화면이나 터미널에서 출발할 때 한 번만 한다 (2026-12-31 사용자 요청. 전에는 단계마다 물었다). '예'라고 하기 전에는 팔을 움직이지 않는다.
그 뒤에는 묻지 않고 간다. [멈춤], 말, 힘 한계, 잡은 폭, 닿은 높이로는 그대로 선다.
"""
from __future__ import annotations

import plug_push as pp
import plug_trial as pl
import record_pick as rp
from bedside_core.safety import body
from bedside_robot import plug, side_pick

rt, QUIT, NEAR = rp.rt, "사람이 그만둠", 0.06
START = ("비상정지 옆에 있고, 근처에 아무도 없습니까? 고정대에 충전선을 뺀 충전기가 서 있고, 멀티탭은 비어 있고 테이프로 붙어 있고 벽에서 빠져 있고, 다른 PC의 로봇 서버를 껐습니까? "
         "펜던트에서 멀티탭 둘레의 충돌 감도 축소 영역을 켰습니까 (끝나면 끕니다)? 컵·병·휴지 갑은 피해 가니 그 밖의 물건은 없습니까? '예'면 집어서 꽂고, 위에서 40N까지 누르고, 홈으로 올 때까지 묻지 않고 갑니다",)
STANDS = 0.004                                                  # 놓은 충전기의 윗면이, 핀이 plug.rest만큼만 들어갔을 때보다 이만큼 넘게 높으면 곧게 선 것이 아니다 (임시값)


def posts(thing: dict) -> list:
    """고정대의 충전기, 멀티탭, 꽂힌 충전기 (body.Post). 꽂기를 시키는 동안에는 있는 것이다."""
    return plug.fixed({**thing, "plug": {**thing["plug"], "use": True}})


class Plugger:
    def __init__(self, arm, cfg: dict, table, watch, say, show=lambda step: None, ask=rt.ask, tell=pp.answer):
        """cfg: fetch_server.thing_config("adapter"). blocked가 있으면 하지 않는다. show(단계): 화면에 알린다. ask, tell: 옆 사람에게 묻기 (session.confirm)."""
        self.arm, self.cfg, self.table, self.watch, self.say = arm, cfg, table, watch, say
        self.show, self.human, self.tell = show, ask, tell
        self.step = self.after = "find"

    def _to(self, step: str) -> None:
        self.step = step
        self.show(step)

    def _ask(self, text: str) -> bool:
        """묻는 동안 멈추라고 했으면 Enter를 눌러도 아니오다."""
        self._to("plug_check")
        ok = self.human(text) and not self.watch()
        self._to(self.after)
        return ok

    def _on(self, text: str) -> bool:
        """출발한 뒤의 물음에는 스스로 예라고 한다. 멈추라고 했으면 아니오."""
        return not self.watch()

    def _others(self) -> list:
        """고정대와 멀티탭 말고 보이는 것들 (body.Post). 꽂는 길이 이것들을 피해 간다 (2026-12-31 사용자 요청. 전에는 하나라도 있으면 거절했다)."""
        import numpy as np
        self.table.survey([], ways=False)
        known, out = posts(self.cfg["things"]["adapter"]), []
        for label, seen in self.table.got.items():
            for o in seen:                                        # 눈은 고정대의 충전기와 멀티탭을 충전기나 휴지 갑으로 볼 수 있다. 컵과 병은 가까이 있어도 봐주지 않는다
                mine = label in ("charger", "tissue_box") and min(float(np.min(body.distance(np.array([[o.x, o.y, o.top]]), k))) for k in known) < NEAR
                if not mine:
                    out += self.table.boxes if label == "tissue_box" else [o]      # 휴지 갑은 위로 나온 휴지까지
        return out

    def do(self) -> tuple:
        """("done" | "refused" 출발 안 함 | "missed" 홈에 돌아왔지만 안 됨 | "halted" 그 자리에 섬, 이유). 홈에서, 그리퍼를 연 채로 부른다."""
        c = self.cfg
        self.after = "find"
        self._to("find")
        if c.get("blocked"):
            return "refused", c["blocked"]
        full = pl.last_full()
        if full is None:
            return "refused", "끝까지 꽂았을 때의 높이를 아직 재지 않았어요 (tools/act/plug_push.py --touch)"
        c = {**c, "others": self._others()}                       # 집기, 옮기기, 꽂기, 홈으로 가는 길 모두 이것들과 side.space보다 떨어져 간다
        try:
            run = pl.hover(pl.make(c, self.arm, "rule", self.watch, self.say))
        except side_pick.NoWay as e:
            return "refused", str(e)
        if not all(self._ask(t) for t in START):
            return "refused", QUIT
        self.table.fixed = [*self.table.fixed, *(p for p in posts(c["things"]["adapter"]) if p not in self.table.fixed)]      # 있다고 사람이 확인했다. 이제 다른 일도 피해 간다
        old, self.arm.speed = self.arm.speed, c["speed"]
        if hasattr(self.arm, "g"):
            self.arm.g.g["force_n"] = c["things"]["adapter"]["force_n"]
        real = getattr(getattr(self.arm, "arm", None), "a", None) or {"joint_acc": 0.0}
        acc = real["joint_acc"]
        real["joint_acc"] = min(acc, c["things"]["adapter"]["plug"]["acc"])      # 꽂는 동안만 부드럽게 출발한다 (plug_trial.py와 같다)
        try:
            return self._go(run, full)
        finally:
            self.arm.speed, real["joint_acc"] = old, acc

    def _go(self, run, full: float) -> tuple:
        self.after = "plug"
        self._to("grasp")
        res, msg = pl.trial(run, "rule", self._on)
        pl.save(run, "rule", res, msg, self.tell("눈으로 본 것을 적어 주세요 (예: 끝까지 꽂힘 / 2mm 덜 들어감 / 손에서 미끄러짐): "))
        if res != "ok":
            return res, msg
        self.say(msg)
        self.after = "press"
        self._to("press")
        if self.watch():
            return "halted", self.watch()
        g = run.thing["plug"]
        p, before = self.pusher(run), len(pp.notes())
        code = pp.top(p, self._on, self.tell, steps=pl.PRESS, keep=True, full=full, tall=g["pin"] - g["rest"] + STANDS) or pp.back(p, self._on, True)
        if code or self.watch():
            return "halted", self.watch() or "위에서 누르다가 멈췄어요"
        if not pp.at_home(p):
            return "halted", "누르기를 마치고 홈으로 가지 않았어요"
        left = self._left(pp.notes()[before:], full)
        if left is None:
            return "missed", "충전기가 구멍에 곧게 서 있지 않은 것 같아 누르지 않았어요"
        return ("done", "충전기를 끝까지 꽂았어요") if left <= 0.001 else ("missed", f"{left * 1000:.1f}mm 덜 들어갔어요")

    def pusher(self, run):
        """위에서 누르는 것 (시험에서는 가짜 팔이 따로 있다)."""
        return pp.Push(run.c, self.arm, self.watch, self.say)

    @staticmethod
    def _left(notes: list, full: float):
        """마지막으로 눌렀을 때 덜 들어간 깊이 (m). 누른 적이 없으면 None."""
        note = next((n for n in reversed(notes) if n.get("way") == "top" and n["legs"]), None)
        if note is None:
            return None
        end = note["legs"][-1]["rows"][-1]
        return pp.level(end[1], end[2:5], note["zero"]) - full
