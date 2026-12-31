"""과자 먹여주기를 통합 프로그램에 잇는다. 길, 거리, 힘 한계, 얼굴 재기는 bedside_robot/feeding의 Feeder 그대로다 (로봇 서버와 같은 코드).

묻지 않고 바로 시작한다 (2026-12-31 사용자. 전에는 옆 사람이 확인해야 출발했다). 멈춰 서면 저절로 물러나지 않는다: 사람이 확인하면 온 길로만 돌아간다 (recover).
고정 카메라의 사람 감시는 없다. 입은 손목 카메라로만 본다 (feeding.yaml guard).
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

import record_pick as rp
from bedside_robot.feeding import path
from eyes import open_eyes, settings, snack_check

from .plugging import QUIT

rt = rp.rt
ROOT = Path(__file__).resolve().parents[2]
MARK = ROOT / "logs/integrated/feeding_open"             # 먹이느라 홈을 떠나 있다. 도중에 끝난 뒤 다시 켤 때, 얼굴 앞에서 저절로 홈으로 가지 않게 남긴다
AGAIN = "먹이다가 멈춘 자리입니다. 비상정지 옆에 있고, 앉은 분이 비켜났고, 팔과 홈 사이가 비어 있습니까? 홈으로 갑니다"
SAID = (("얼굴을 볼게요", "face"), ("도로 둘게요", "back"), ("홈으로 돌아", "back"))      # Feeder가 하는 말 → 화면의 단계


class Hold:
    """입 앞에서 기다리는 동안 그만 먹겠다고 했는지. 고정 카메라가 없어 가까이 있는 손은 모른다."""

    def __init__(self, link):
        self.link = link

    def begin(self, feeding: bool = False, settle: float = 0.0) -> None:
        if self.link:
            self.link.full = False

    def finished(self) -> bool:
        return bool(self.link and self.link.full)

    def __call__(self) -> str:
        return ""


class Feeding:
    def __init__(self, arm, act: dict, cam, table, watch, tell, show, ask, link=None, build=None):
        """act: 금지 구역을 더한 act.yaml. tell(글): 화면과 소리. show(단계): 환자 화면. ask(글): 옆 사람에게 묻기. build(c): Feeder (시험에서는 가짜 팔의 것)."""
        self.arm, self.act, self.cam, self.table, self.watch = arm, act, cam, table, watch
        self.tell, self.show, self.human, self.hold = tell, show, ask, Hold(link)
        self.build, self.feeder, self.c, self.follow, self.measure = build or self._build, None, None, None, None
        self.eyes, self.doubt = None, []                          # eyes: 과자를 아는 모델 (처음 먹일 때 켠다, 약 3초). doubt: 과자를 잘못 본 것일 수 있는 물건
        self.note = ""                                            # 출발할 때 알릴 말 (성분을 모르는 과자. card.note)
        self.step, self.no = "find", False                        # no: 마지막 물음에 사람이 아니라고 했다

    @property
    def standing(self) -> bool:
        """홈을 떠난 채 서 있는지. 온 길을 알고 있어 recover로 돌아갈 수 있다."""
        return bool(self.feeder and self.feeder.done)

    def _to(self, step: str) -> None:
        self.step = step
        self.show(step)

    def _ask(self, text: str, check: str, after: str) -> bool:
        """묻는 동안 멈추라고 했으면 확인을 눌러도 아니오다."""
        self._to(check)
        ok = self.human(text) and not self.watch()
        self.no = not ok
        if ok:
            self._to(after)
        return ok

    def _told(self, text: str) -> None:
        step = next((s for part, s in SAID if part in text), "")
        if step:
            self._to(step)
        self.tell(text)

    def _build(self, c: dict):
        """fetch_server.py RealBackend._snack과 같은 준비."""
        from bedside_robot.feeding import camera
        from bedside_robot.feeding.run import Feeder
        links = c["limits"]["links"]
        self.measure = self.measure or camera.measurer(ROOT, self.arm, self.cam, links)
        if self.follow is None:                                   # 안 되면 6cm마다 서서 잰다
            try:
                self.follow = camera.follower(ROOT, self.arm, self.cam, links)
            except Exception as e:
                print(f"움직이며 얼굴 재기를 켜지 못했어요: {e}", flush=True)
        c_eyes = {**settings()["eyes"], "rfdetr": settings()["eyes"]["snack_rfdetr"]}

        def opened():
            self.eyes = getattr(self.table.bottle.eyes, "snack", None) or self.eyes or open_eyes(c_eyes)      # 이미 켠 것을 같이 쓴다 (snacks.py)
            return self.eyes
        seen = snack_check(opened, c_eyes)                        # 모델이 과자라고 한 것만 잰다. 다른 물건이 옆에 있어도 된다
        if seen is None:
            raise RuntimeError(f"과자를 아는 모델이 없어요 ({c_eyes['rfdetr']})")
        return Feeder(self.arm, c, self.measure, find=camera.finder(ROOT, self.arm, self.cam, links, c["plate"], c["snack"], seen), scan=True, follow=self.follow)

    def _others(self) -> list:
        """먹이는 길에서 피할 것들 [body.Post] (2026-12-31 사용자. 전에는 보이기만 해도 출발하지 않았다): 늘 있는 고정대·멀티탭과, 지금 보이는 컵·병·휴지 갑·충전기.
        눈은 과자를 충전기나 휴지 갑으로 볼 수 있다. 접시 자리 안의 그것은 doubt에 적어, 찾은 과자와 자리가 겹치면 뺀다 (feeding/run.py)."""
        self.table.survey([], ways=False)
        low, high = self.c["plate"]["area"]["min"], self.c["plate"]["area"]["max"]
        mine = lambda label, o: label in ("charger", "tissue_box") and low[0] <= o.x <= high[0] and low[1] <= o.y <= high[1]  # noqa: E731
        got = self.table.got
        seen = [o for label in got for o in (self.table.boxes if label == "tissue_box" else got[label])]
        self.doubt = [o for label in got for o in (self.table.boxes if label == "tissue_box" else got[label]) if mine(label, o)]      # boxes: 갑 위로 나온 휴지까지
        return [*seen, *self.table.stood(got["charger"]), *self.table.fixed]

    @contextmanager
    def _tuned(self):
        """이 일 동안만 과자의 힘과 속도."""
        c, g = self.c, getattr(getattr(self.arm, "g", None), "g", None)
        old, force = getattr(self.arm, "speed", None), dict(g) if g is not None else None
        self.arm.speed = c["speed"]
        if g is not None:
            g.update(force_n=c["snack"]["force_n"], close_still_s=c["snack"]["close_still_s"])
        try:
            yield
        finally:
            self.arm.speed = old
            if g is not None:
                g.clear()
                g.update(force)

    def _stop(self) -> str:
        """멈출 이유. 입 앞에 서기 전까지는 손목 카메라가 끊겨도 멈춘다."""
        why = self.watch()
        if not why and self.step in ("pick", "face") and self.cam is not None and time.monotonic() - self.cam()[1] > self.act["fetch"]["camera_lost_s"]:
            why = "손목 카메라가 끊겼어요"
        return why

    def _ended(self) -> None:
        if rt.at_home(self.arm, self.act):
            MARK.unlink(missing_ok=True)

    def do(self) -> tuple:
        """("done" | "missed" 홈에 왔지만 안 드심 | "refused" 출발 안 함 | "halted" 그 자리에 섬, 이유). 홈에서, 그리퍼를 연 채로 부른다."""
        self.feeder, self.no = None, False
        self._to("find")
        c = self.c = path.settings(ROOT, self.act)
        if c["approved"] is not True:
            return "refused", "먹여주기는 아직 실제 로봇 사용 승인 전이에요 (feeding.yaml approved)"
        c["others"] = self._others()
        c["doubt"] = self.doubt                                   # 길이 없으면 과자를 집기 전에 거절한다 (path.bad)
        print(f"  피해 갈 것: {', '.join(dict.fromkeys(o.name for o in c['others'])) or '없음'}", flush=True)
        try:
            feeder = self.build(c)
        except Exception as e:                                    # 얼굴 모델을 못 읽음 등. 아직 움직이지 않았다
            return "refused", f"먹여주기를 준비하지 못했어요: {e}"
        if self.watch():
            return "refused", QUIT
        if self.note:
            print(f"  ⚠{self.note}", flush=True)
        self._to("pick")
        self.feeder = feeder
        MARK.parent.mkdir(parents=True, exist_ok=True)
        MARK.touch()
        try:
            with self._tuned():
                res, why = feeder.run(self._stop, self._told, lambda s: self._to("eat" if s == "handover" else "back"), self.hold)
        except Exception as e:                                    # 그리퍼 오류, 카메라가 끊긴 것
            self.arm.stop()
            res, why = "halted", str(e) or type(e).__name__
        finally:
            self._ended()
        return {"handed": "done", "gone": "halted"}.get(res, res), why

    def close(self) -> None:
        if self.eyes is not None:
            self.eyes.close()

    def recover(self) -> bool:
        """멈춰 선 뒤: 옆 사람이 확인하면 온 길로 홈에 간다. 쥔 과자는 쥐었던 자리에서, 다시 물어본 뒤에만 놓는다."""
        self.no = False
        try:
            with self._tuned():
                return self.feeder.recover(lambda text: self._ask(text, "back_check", "back"), self.watch)
        except Exception as e:
            self.arm.stop()
            print(f"돌아가지 못함: {e}", flush=True)
            return False
        finally:
            self._ended()
