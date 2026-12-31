"""한 번 켠 동안의 대화: 말이나 글을 받아 가져다주기, 저장, 되돌리기 가운데 하나를 시킨다."""
from __future__ import annotations

from dataclasses import replace

import record_pick as rp
from bedside_core.memory import tables

from . import feeding, memory, understand, voice as ears
from .card import LABELS, given
from .gate import harmful
from .jobs import chosen, run_all
from .plugging import QUIT
from .settings import C
from .table import JOBS

rt, THIN = rp.rt, C["hand"]["thin"]
SPEAK = "\n말씀하세요: \"휴지 줘 / 컵 갖다줘 / 물 줘 / 충전기 줘 / 충전기 꽂아 줘 / 과자 줘 / 저장해 / 아까처럼 해 줘\". 멈추기: \"멈춰\" (글로 쳐도 됩니다, q = 끝)"
TYPE = "\n무엇을 할까요? 휴지 / 컵 / 물 / 충전기 / 꽂기 / 과자 / 저장 / 되돌리기, 저장과 되돌리기는 편하게 말해도 됩니다 (q = 끝):"
TOPIC = {"휴지": "휴지는", "컵": "컵은", "물": "물은", "충전기": "충전기는", "과자": "과자는"}
CTRL_C = "사람이 멈춤"                                        # 터미널의 Ctrl+C (real_trial.Watch). 이때는 프로그램을 끝낸다
UNSURE = "확인을 받지 못해 팔은 그 자리에 있어요"
STANDING = "로봇은 그 자리에 서 있습니다. 더 움직이지 말고 알려 주세요"



def ended(result: str, why: str) -> tuple:
    """일의 결과 → 화면의 (단계, 결과, 이유)."""
    if result == "halted":
        return "grasp", "stopped", ""
    if result == "refused":
        return "safety", "refused", why
    return ("done", "done", "") if given(result, why) else ("grasp", "failed", why)


class Session:
    def __init__(self, arm, act: dict, cfgs: dict, table, jobs, watch, say, ask, grip: float, voice=None, store=None, *, card, screen=None, plugger=None, feeder=None):
        """jobs: jobs.Jobs. voice: voice.Voice, 없으면 글로만. store: 저장한 탁자들 (tables.Tables). card: 고른 환자의 카드 (card.Card).
        screen: 글로 켰을 때의 환자 화면 (voice.Screen). plugger: 충전기 꽂기 (plugging.Plugger). feeder: 과자 먹여주기 (feeding.Feeding)."""
        self.arm, self.act, self.cfgs, self.table, self.jobs, self.watch = arm, act, cfgs, table, jobs, watch
        self.say, self.ask, self.grip, self.voice, self.store = say, ask, grip, voice, store
        self.card, self.screen, self.plugger, self.feeder = card, screen, plugger, feeder
        self.ok = False                                           # 마지막으로 가져다준 일이 다 됐는지
        self.halt = ""                                            # 팔이 멈춰 선 이유
        self.away = self.held = False                             # 멈춰 선 자리에 있는지, 그때 무언가를 쥐고 있는지

    def tell(self, text: str) -> None:
        """화면에도 쓰고 소리로도 말한다."""
        print("  " + text, flush=True)
        if self.voice:
            self.voice.speak(text)

    def show(self, name: str = "", step: str = "", result: str = "idle", reason: str = "") -> None:
        """환자 화면에 단계를 알린다."""
        if self.link:
            self.link.show({"꽂기": "plug", "과자": "feed"}.get(name) or LABELS.get(name, ""), step, result, reason)

    def confirm(self, text: str) -> bool:
        """로봇 옆 사람의 확인: 환자 화면이나 터미널에서."""
        return self.link.confirm(text) if self.link else rt.ask(text)

    @property
    def link(self):
        """환자 화면과 이어진 것: 음성으로 켰으면 voice, 글로 켰으면 screen."""
        return self.voice or self.screen

    def now(self):
        return self.store.clock().replace(tzinfo=None)

    # --- 팔이 움직이는 일 ---
    def _start(self) -> bool:
        """새로 시킨 일을 시작해도 되는지. 시킨 뒤에 말로 멈추라고 했으면 시작하지 않는다."""
        if self.watch.why != CTRL_C:                              # 방금 누른 Ctrl+C는 지우지 않는다
            self.watch.why = self.link.why() if self.link else ""
        if self.watch.why:
            self.say(f"{self.watch.why}. 시작하지 않았습니다")
        return not self.watch.why

    def _open(self) -> bool:
        """그리퍼를 연다. 컵이나 병을 쥐고 있으면 떨어뜨리지 않게 열지 않고 False. 멈춰 선 자리면 먼저 홈으로 간다."""
        self.halt = ""
        if self.away and not rt.at_home(self.arm, self.act):
            self.tell("먼저 홈으로 가요. 팔 근처를 비워 주세요")
            self.halt = self._homing()
            if self.halt:
                self.tell(f"홈으로 가지 못했어요: {self.halt}")
                return False
        self.away = False
        if self.arm.width() < THIN:                               # 빈손이거나 휴지다 (컵과 병은 이보다 두껍다). 떨어뜨려도 되니 열고 시작한다 (2026-12-29 사용자 요청)
            self.say("그리퍼가 닫혀 있어 엽니다")
            self.jobs._use(self.act, self.grip)
            self.arm.open_gripper()
        if self.arm.width() < self.act["gripper"]["open_min"]:
            self.say("그리퍼가 무언가를 쥐고 있어 시작하지 않습니다. 쥔 것을 받고: tools/robot/tissue.sh --open (홈에서)")
            return False
        return True

    def _homing(self) -> str:
        """멈춰 선 자리에서 홈으로. 왜 섰든 묻지 않고 간다 (2026-12-31 사용자). 먹이다 선 자리에서만 옆 사람이 확인한 뒤에. 못 갔으면 이유."""
        meal = feeding.MARK.exists() and not rt.at_home(self.arm, self.act)      # 먹이다 선 자리. 얼굴 앞일 수 있다
        if meal and not self.confirm(feeding.AGAIN):
            return self.watch() or UNSURE
        why = self._from_meal() if meal else self.jobs.home()
        if not why:
            self.away = False
            if meal:
                feeding.MARK.unlink(missing_ok=True)
            if self.feeder:
                self.feeder.feeder = None                         # 온 길은 이제 쓰지 않는다
        return why

    def cancel(self) -> bool:
        """팔이 멈춰 선 뒤: 정말 섰으면 하던 일만 취소하고 True. 까닭이 무엇이든 프로그램은 켜 둔다 (2026-12-30, 12-31 사용자).
        팔은 선 자리에 있다. 다음 일을 시키면 묻지 않고 홈부터 간다.
        False(프로그램을 끝낸다): Ctrl+C, 음성이 끊겨 "멈춰"를 못 들음, 멈춘 것을 확인하지 못함 (로봇이 스스로 안전 정지한 것 포함)."""
        if not self.link or CTRL_C in (self.halt, self.watch.why) or getattr(self.link, "lost", lambda: False)():
            return False
        pressed = self.link.by_screen and ears.Screen.STOPPED in self.halt
        try:
            self.arm.stop()                                       # 다시 보내고 멈춘 것을 확인한다. 확인하지 못하면 예외
            if hasattr(self.arm, "ready"):
                self.arm.ready()                                  # 로봇이 스스로 멈춘 상태(충돌 감지 등)면 예외
            self.held = THIN <= self.arm.width() < self.act["gripper"]["open_min"]
        except Exception as e:
            print(f"  멈춘 것을 확인하지 못했습니다: {e}", flush=True)
            return False
        if self.feeder and self.feeder.standing:                  # 얼굴 앞일 수 있다. 다음 일을 골라도 저절로 홈으로 가지 않게, 먼저 물러난다
            return self.step_back()
        self.away = True
        self.link.show("", "", "cancelled", "화면 정지" if pressed else self.halt)
        self.tell("하던 일을 취소했어요. 팔은 이 자리에 있어요" if pressed else f"멈췄어요{': ' + self.halt if self.halt else ''}. 팔은 이 자리에 있어요. 다음 일을 고르면 바로 홈부터 가요")
        if self.held:
            self.link.holds()
            self.tell("쥔 것을 손으로 받치고 화면의 놓기를 눌러 주세요")
        return True

    def step_back(self) -> bool:
        """먹이다가 선 뒤: 옆 사람이 확인할 때까지 기다렸다가 온 길로 홈에 간다. 다른 까닭으로 또 서면 온 길은 버리고 cancel()처럼 그 자리에 둔다."""
        self.tell("멈췄어요. 옆 사람이 화면에서 확인하면 물러날게요")
        while True:
            self.link.mark()                                      # 이제부터의 [멈춤]만 물러나는 것을 세운다
            self.link.busy, self.watch.why = True, ""
            with self.watch:
                if self.feeder.recover():
                    self.show("", "", "cancelled", "화면 정지")
                    self.tell("홈으로 물러났어요")
                    return True
                why = self.watch()
            if why and not self.link.by_screen or not why and not self.feeder.no:      # 말, Ctrl+C, 힘, 오류
                self.halt = why or "온 길로 돌아가지 못했어요"
                self.show("과자", "back", "stopped")
                print(f"{self.halt}. {STANDING}", flush=True)
                self.feeder.feeder = None                         # 온 길로는 못 간다. 먹이던 자리라는 표시(MARK)는 남아 있어 다음에는 _homing이 묻는다
                return self.cancel()

    def let_go(self) -> None:
        """사람이 받친 것을 놓는다. 그리퍼만 연다."""
        if not self.held:
            return
        self.jobs._use(self.act, self.grip)
        self.arm.open_gripper()
        self.held = self.arm.width() < self.act["gripper"]["open_min"]
        if self.held:
            self.tell("그리퍼가 다 열리지 않았어요. 다시 눌러 주세요")
            return
        self.show()
        self.tell("놓았어요. 필요한 것을 다시 골라 주세요")

    def allowed(self, names) -> list:
        """고른 환자에게 줘도 되는 것만. 안 되는 것은 이유를 말한다."""
        out, who = [], self.card.name()
        for n in names:
            why = self.card.refuse(n) or (n == "충전기" and self.cfgs.get("charger", {}).get("blocked", ""))
            if why:
                self.tell(f"{who + ' 님, ' if who else ''}{why}. {TOPIC[n]} 가져다드릴 수 없어요")
                self.show(n, "safety", "refused", why)
            else:
                out.append(n)
        return out

    def _checked(self, name: str, todo):
        """todo 바로 앞에서 카드를 다시 보고, 건넨 마실 것은 마신 양에 적는다."""
        def run() -> tuple:
            whose, why = self.card.patient(), self.card.refuse(name)
            if why:
                self.show(name, "safety", "refused", why)
                return "refused", why
            self.show(name, "grasp", "running")
            got = todo()
            self.show(name, *ended(*got))
            lost = self.card.record(name, whose) if given(*got) else ""
            if lost:
                self.tell(f"마신 양을 적지 못했어요. 직접 적어 주세요 ({lost})")
            return got
        return run

    def fetch(self, names) -> bool:
        """고른 것을 차례로 가져다준다. 로봇이 멈춰 섰으면 False."""
        self.ok = False
        asked, names = names, self.allowed(names)
        if not names:
            return True
        self.show(names[0], "find", "running")
        with self.watch:
            if not self._start():
                self.show(names[0], "find", "cancelled")
                return True
            if not self._open():
                self.show(names[0], "grasp", "stopped")
                return False
            j = self.jobs
            out = run_all(names, self.table, {n: self._checked(n, f) for n, f in (("휴지", j.pull), ("컵", j.mug), ("물", j.water), ("충전기", j.cable))}, self.say, self.ask, j.home)
            bad = any(r == "halted" for r, _ in out.values())
            why = "" if bad else j.home()
        if bad or why:
            self.halt = why or out[list(out)[-1]][1]
            self.show(list(out)[-1], "grasp", "stopped")
            print(f"{why + '. ' if why else ''}{STANDING}", flush=True)
            return False
        self.ok = len(out) == len(asked) and all(r in ("done", "poured") for r, _ in out.values())
        if self.voice:
            self.voice.speak("다 했어요" if self.ok else "가져오지 못했어요. 화면에 이유가 있어요")
        return True

    def insert(self, spoken: bool = False) -> bool:
        """충전기를 멀티탭에 꽂는다. 환자에게 건네는 것이 없어 카드는 보지 않는다. 로봇이 멈춰 섰으면 False."""
        self.ok = False
        if not self.plugger:
            self.tell("여기서는 충전기를 꽂지 못해요")
            return True
        self.show("꽂기", "find", "running")
        if spoken and not self.link.soon("충전기를 꽂을게요", ears.SAY_S):
            self.say(f"{self.link.why()}. 시작하지 않았습니다")
            self.show("꽂기", "find", "cancelled")
            return True
        with self.watch:
            if not self._start():
                self.show("꽂기", "find", "cancelled")
                return True
            if not self._open():
                self.show("꽂기", "find", "stopped")
                return False
            why = self.jobs.home()
            result, why = ("halted", f"홈으로 가지 못함: {why}") if why else self.plugger.do()
        if result == "halted":
            self.halt = why
            self.show("꽂기", self.plugger.step, "stopped")
            print(f"{why}. {STANDING}", flush=True)
            return False
        self.ok = result == "done"
        if self.ok:
            self.show("꽂기", "done", "done")
            self.tell("충전기를 꽂았어요")
        elif result == "refused" and (why == QUIT or self.watch.why):
            self.show("꽂기", "find", "cancelled")
            self.tell("충전기를 꽂지 않았어요")
        else:
            self.show("꽂기", *(("find", "refused") if result == "refused" else (self.plugger.step, "failed")), why)
            self.tell(f"충전기를 꽂지 못했어요: {why}")
            self.held = THIN <= self.arm.width() < self.act["gripper"]["open_min"]      # 고정대에 도로 넣지 못하면 쥔 채 홈에 있다 (plug.Kept)
            if self.held:
                self.tell("충전기를 손으로 받치고 화면의 놓기를 눌러 주세요")
                if self.link:
                    self.link.show("", "", "cancelled")                # 화면의 [놓기]는 하던 일이 없는 화면에만 나온다
                    self.link.holds()
        return True

    def feed(self, spoken=False) -> bool:
        """과자를 먹여 준다. 출발 전에 환자 카드를 보고, 묻지 않고 알린 뒤 간다 (2026-12-31 사용자). 로봇이 멈춰 섰으면 False."""
        self.ok = False
        if not self.feeder:
            self.tell("여기서는 과자를 먹여 드리지 못해요")
            return True
        if not self.allowed(["과자"]):
            return True
        self.feeder.note = self.card.note("과자")
        self.show("과자", "find", "running")
        if spoken and not self.link.soon("과자를 드릴게요", ears.SAY_S):
            self.say(f"{self.link.why()}. 시작하지 않았습니다")
            self.show("과자", "find", "cancelled")
            return True
        with self.watch:
            if not self._start():
                self.show("과자", "find", "cancelled")
                return True
            if not self._open():
                self.show("과자", "find", "stopped")
                return False
            why = self.jobs.home()
            result, why = ("halted", f"홈으로 가지 못함: {why}") if why else self.feeder.do()
        if result == "halted":
            self.halt = why
            self.show("과자", self.feeder.step, "stopped")
            print(f"{why}. {STANDING}", flush=True)
            return False
        self.ok = result == "done"
        if self.ok:
            self.show("과자", "done", "done")
            self.tell("맛있게 드세요")
        elif result == "refused" and (why == QUIT or self.watch.why) or result == "missed" and self.link and self.link.full:
            self.show("과자", self.feeder.step, "cancelled")
            self.tell("과자를 접시에 두었어요" if result == "missed" else "과자를 드리지 않았어요")
        else:
            self.show("과자", *(("find", "refused") if result == "refused" else (self.feeder.step, "failed")), why)
            self.tell(f"과자를 드리지 못했어요: {why}")
        return True

    def back(self, entry: dict) -> bool:
        """저장한 자리로 되돌린다. 로봇이 멈춰 섰으면 False."""
        with self.watch:
            if not self._start():
                return True
            self.show("", "grasp", "running")                     # 되돌리는 동안에도 팔이 움직인다: 화면에 "손은 가만히"와 [멈춤]
            if not self._open():
                self.show("", "grasp", "stopped" if self.halt else "cancelled")
                return not self.halt
            why = self.jobs.home()
            force = {self.table.cup: self.cfgs["cup"]["things"]["cup"]["force_n"], self.table.bottle: self.cfgs["bottle_open"]["side"]["pour"]["force_n"]}

            def no(text: str) -> None:
                self.undone = False
                self.tell(text)
            if not why and memory.undo(self.table, memory.unpack(entry["objects"]), lambda st: self.jobs._use(st.cfg, force[st]), self.say, no):
                self.show()
                return True
            self.halt = why or self.watch.why
        self.show("", "grasp", "stopped")
        print(f"{why + '. ' if why else ''}{STANDING}", flush=True)
        return False

    def _from_meal(self) -> str:
        """먹이다 끝난 자리에서 홈으로. 손을 눕힌 자세는 휴지·컵의 관절 범위 밖이라 jobs.home()은 늘 거부했다 (실물 2026-12-30). 먹여주기의 한계로 보고 간다."""
        from bedside_robot.feeding.run import Feeder
        c, old = feeding.path.settings(feeding.ROOT, self.act), getattr(self.arm, "speed", None)
        if c["approved"] is not True:
            return self.jobs.home()
        self.arm.speed = c["speed"]
        try:
            return Feeder(self.arm, c, None).homeward(self.watch)
        except feeding.path.NoWay as e:
            return self.jobs.home() and f"{e}"                    # 둘 다 안 되면 먹여주기 쪽 이유를 말한다
        finally:
            self.arm.speed = old

    def homeward(self) -> bool:
        """켤 때 홈이 아니면 알리고 바로 홈으로 간다 (2026-12-30 사용자. 기다리지 않는다). 가다가 섰거나 갈 수 없으면 False.
        이미 멈추라고 했거나 무언가를 쥐고 있으면 움직이지 않고 True."""
        if rt.at_home(self.arm, self.act):
            return True
        if THIN <= self.arm.width() < self.act["gripper"]["open_min"]:      # 컵이나 병. 물이 들었을 수 있다
            self.tell("그리퍼가 무언가를 쥐고 있어 홈으로 가지 않아요. 쥔 것을 먼저 받아 주세요")
            return True
        link = self.link
        if link:
            link.mark()                                           # 이보다 앞의 "멈춰"는 지난 일이다
            link.busy = True                                      # 움직이는 동안: 말이 끝나기 전에도 "멈춰"를 찾고, 음성이 끊기면 선다
        try:
            with self.watch:
                self.watch.why = ""
                if feeding.MARK.exists():                         # 먹이다가 끝났다. 얼굴 앞일 수 있다
                    self.show("과자", "back_check", "running")
                    if not self.confirm(feeding.AGAIN):
                        self.halt = self.watch() or "먹이다가 멈춘 자리에서 확인을 받지 못했어요"
                        self.show("과자", "back", "stopped")
                        print(f"홈으로 가지 않았습니다. {STANDING}", flush=True)
                        return False
                    self.show("과자", "back", "running")
                self.tell("지금 홈으로 가요. 팔 근처를 비워 주세요")
                if self.watch():
                    self.tell("홈으로 가지 않았어요")
                    return True
                why = self._from_meal() if feeding.MARK.exists() else self.jobs.home()
        finally:
            if link:
                link.busy = False
        self.halt = why
        if not why and feeding.MARK.exists():
            feeding.MARK.unlink()
            self.show()
        print(f"홈으로 가지 못함: {why}. {STANDING}" if why else "홈에 왔습니다", flush=True)
        return not why

    def begin(self) -> None:
        """켤 때 홈에서 한 번: 물건 자리를 재어 할 수 없는 일을 알리고, 그 자리를 저장한다. 팔은 움직이지 않는다."""
        t = self.table
        places = [st for st in (t.bottle, t.cup, t.charger) if st]
        was = [st.search for st in places]
        for st in places:
            st.search = False                                     # 안 보여도 둘러보지 않는다 (둘러보면 팔이 돈다)
        try:
            bad = t.survey(JOBS, ways=False)                      # 길은 일을 시킬 때 찾는다. 여기서 다 찾느라 켜고 2분 넘게 버튼을 못 받았다 (실물 2026-12-31 16:01)
        finally:
            for st, search in zip(places, was):
                st.search = search
        bad += [why for why in map(t.outside, JOBS) if why]
        blocked = self.cfgs.get("charger", {}).get("blocked", "")
        bad += [blocked] if blocked else []
        print("\n".join(["지금 자리로는 할 수 없는 것 (일부러 안 놓은 물건이면 그대로 써도 됩니다):", *("  - " + b for b in bad)]) if bad else f"{', '.join(JOBS)} 모두 할 수 있는 자리입니다", flush=True)
        self.keep(seen=True)

    def keep(self, name: str = "", seen: bool = False) -> None:
        """지금 컵과 병의 자리를 저장한다. 홈에서만 잴 수 있어, 홈이 아니면 먼저 홈으로 간다. seen: 홈에서 방금 탁자를 쟀다."""
        away = not rt.at_home(self.arm, self.act)
        if away:
            self.show("", "grasp", "running")
        why = "" if not away else self._homing() if self._start() else self.watch.why
        if away:
            self.show()
        goals = {} if why else memory.remember(self.table, self.say, seen)
        if goals:
            self.tell(tables.say_table(self.store.save(name, memory.pack(goals)), self.now()) + "로 기억했어요")
        else:
            self.tell(f"저장하지 못했어요{': ' + why if why else ''}")

    # --- 대화 ---
    def sure(self, text: str, names=()) -> bool:
        """잘못 알아들었을 수 있어, 움직이기 전에 한 번 묻는다."""
        return self.voice.sure(text, names) if self.voice else rp.wait(f"  {text} (Enter = 네, q = 아니오)") in ("", "네", "응", "예")

    def told(self, when) -> None:
        """저장한 것이 있는지, 언제 것인지 알려 준다."""
        w = when and replace(when, last=False)                    # "아까 저장했어?"에도 있는 것을 다 알려 준다
        got = tables.match(self.store.all(), w) if w else sorted(self.store.all(), key=tables.time_of, reverse=True)
        self.tell(f"네, {len(got)}개 있어요. 가장 최근은 {tables.say_table(got[0], self.now())}이에요" if got else "그때 저장한 것은 없어요" if w else "아직 저장한 것이 없어요")
        for line in memory.listing(got, self.now()):
            self.say(line)

    def undo(self, want, ask: bool) -> bool:
        got = tables.match(self.store.all(), want.when or tables.When(last=True))
        if not got:
            self.tell("그때 저장한 것이 없어요" if want.kind == "load" else "저장한 것이 없어요. 먼저 저장해야 해요")
            return True
        if len(got) > 1:
            self.say(f"맞는 것이 {len(got)}개라 가장 최근 것을 골랐어요")
        if ask and not self.sure(f"{tables.say_table(got[0], self.now())}로 되돌릴까요?"):
            return True
        return self.restore(got[0])

    def picked(self, i: str) -> bool:
        """화면의 목록에서 고른 저장으로. 물건을 고른 것처럼 다시 묻지 않고, 알린 뒤 움직인다."""
        entry = self.store.get(i)
        if not entry:
            self.tell("고른 저장을 찾지 못했어요. 다시 골라 주세요")
            return True
        if not self.link.soon(f"{tables.say_table(entry, self.now())}로 되돌릴게요", ears.SAY_S):
            self.say(f"{self.link.why()}. 시작하지 않았습니다")
            return True
        return self.restore(entry)

    undone = True                                                 # 방금 되돌리기에서 못 옮긴 것이 없는지

    def restore(self, entry: dict) -> bool:
        self.undone = True
        if not self.back(entry):
            return False
        if self.voice and self.undone:                            # 못 되돌린 것이 있으면 이미 말했다
            self.voice.speak("끝났어요")
        return True

    def meant(self, text: str, spoken: bool) -> tuple:
        """(가져다줄 것들, 저장·되돌리기 쪽 뜻). 로봇에게 한 말이 아니면 (None, None)."""
        names = (ears.wanted(text) or (ears.mentioned(text) if spoken is True else [])) if spoken else chosen(text)
        if names:
            return names, None
        if spoken and not ears.about_table(text):                 # 호출어 없이 들으므로 잡담도 온다. LLM에 보내지도, 되묻지도 않는다
            return None, None
        want = understand.Want({"저장": "save", "되돌리기": "undo"}.get(text, ""))
        if not want.kind:                                         # LLM은 저장과 되돌리기에만 쓴다 (2026-12-29 사용자 결정)
            want = understand.ask(text)
        return (None, None) if spoken and want.kind == "unknown" and not want.why else ([], want)

    def once(self, text: str, spoken: bool) -> bool | None:
        """말 하나를 한다. spoken: True면 말 (묻고 나서 움직인다), "screen"이면 화면에서 고른 것 (알리고 바로), False면 친 글. 로봇이 멈춰 섰으면 False, 로봇에게 한 말이 아니면 None."""
        if spoken and ears.helps(text):                           # 물건 이름이 섞여 있어도 가져다주지 않는다
            self.tell("여기서는 간호사를 부르지 못해요. 옆 사람을 직접 불러야 해요")
            return True
        if text == ears.RELEASE and spoken is not True:           # 화면의 [놓기]나 친 글만. 옆 사람의 말로는 놓지 않는다
            self.let_go()
            return True
        if self.held:                                             # 쥔 채로는 어떤 일도 시작하지 않는다
            if spoken and not (ears.wanted(text) or ears.plugs(text) or ears.feeds(text) or ears.about_table(text)):
                return None
            self.tell("아직 물건을 쥐고 있어요. 손으로 받치고 화면의 놓기를 눌러 주세요")
            self.link.holds()
            return True
        why = harmful(text)                                       # 게이트 1. 카드, LLM, 팔보다 먼저
        if why:
            names = ears.wanted(text) or ears.mentioned(text)
            if spoken and not (names or ears.plugs(text) or ears.feeds(text) or ears.about_table(text)):
                return None                                       # 로봇에게 한 말이 아니다. 어차피 움직이지 않는다
            print(f"  거절 (게이트 1): {text}", flush=True)
            name = "꽂기" if ears.plugs(text) else "과자" if ears.feeds(text) else names[0] if names else ""
            if name:
                self.show(name, "safety", "refused", why)
            self.tell(why)
            return True
        if spoken == "screen" and ears.chosen_table(text):
            return self.picked(ears.chosen_table(text))
        if ears.feeds(text):
            if spoken:
                print(f"  들음: {text}", flush=True)
            if any(w in ears.compact(text) for words in ears.ITEMS.values() for w in words):
                self.tell("과자는 따로 시켜 주세요")
                return True
            return self.feed(spoken)
        if ears.plugs(text):
            if spoken:
                print(f"  들음: {text}", flush=True)
            if any(w in ears.compact(text) for job, words in ears.ITEMS.items() if job != "충전기" for w in words):
                self.tell("충전기 꽂기는 따로 시켜 주세요")
                return True
            return self.insert(spoken)
        names, want = self.meant(text, spoken)
        if names is None:
            return None
        if spoken:
            print(f"  들음: {text}", flush=True)
        if names:
            names = self.allowed(names)                           # 가져다드린다고 말하기 전에
            if not names:
                return True
            if spoken is True:                                    # 누구 목소리인지 가리지 않으므로 묻는다 (2026-12-29 사용자)
                self.show(names[0], "confirm", "running")
                if not self.sure(f"{', '.join(names)} 드릴까요?", names):
                    self.show(names[0], "confirm", "cancelled")
                    return True
            self.show(names[0], "find", "running")
            if spoken and not self.link.soon(f"{', '.join(names)} 가져다드릴게요", 0 if spoken is True else ears.SAY_S):
                self.say(f"{self.link.why()}. 시작하지 않았습니다")
                self.show(names[0], "find", "cancelled")
                return True
            return self.fetch(names)
        if want.why:
            self.say(f"LLM을 부르지 못했어요 ({want.why}). {', '.join(JOBS)}, 저장, 되돌리기는 그대로 됩니다")
        elif want.kind == "save":
            if text == "저장" or rt.at_home(self.arm, self.act) or self.sure("홈으로 가서 저장할까요?"):
                self.keep(want.name)
        elif want.kind == "list":
            self.told(want.when)
        elif want.kind in ("undo", "load"):
            return self.undo(want, bool(spoken) or text != ears.BACK)
        else:
            self.say("저장이나 되돌리기로 알아듣지 못했어요. 움직이지 않았습니다 (휴지, 컵, 물, 충전기는 그 글자 그대로 쳐 주세요)")
        return True

    def run(self) -> int:
        again = True                                              # 안내를 다시 적을지. 상관없는 말을 넘긴 뒤에는 조용히 계속 듣는다
        while True:
            if self.watch.why == CTRL_C:                          # 일하는 중이나 묻는 중에 누른 Ctrl+C
                print("Ctrl+C를 눌러 끝냅니다", flush=True)
                return 0 if rt.at_home(self.arm, self.act) else 1
            try:
                if self.voice:
                    self.voice.forget()                           # 움직이는 동안 들은 말로 또 움직이지 않는다
                    text, spoken = self.voice.hear(SPEAK if again else "")
                elif self.screen:
                    text, spoken = self.screen.hear(TYPE)         # 환자 화면에서 눈으로 고른 것도 온다
                else:
                    text, spoken = rp.wait(TYPE).strip(), False   # 움직이는 동안 미리 친 글은 버린다
                if text in ("q", "Q"):
                    return 0
                try:
                    done = self.once(text, spoken) if text else True
                except Exception as e:                            # 생각 못 한 오류. 팔을 세우고 다음 일을 받는다
                    import traceback
                    traceback.print_exc()
                    self.halt, done = str(e) or type(e).__name__, False
                    try:
                        self.arm.stop()
                    except Exception as bad:                      # cancel()이 다시 세워 보고, 안 되면 끝낸다
                        print(f"  멈춘 것을 확인하지 못했습니다: {bad}. 비상정지를 누르세요", flush=True)
                    self.show("", "grasp", "stopped")
                if done is False and not self.cancel():
                    return 1
                again = done is not None
            except KeyboardInterrupt:
                return 0
