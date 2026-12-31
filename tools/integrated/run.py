"""휴지, 컵, 물, 충전기를 말이나 글로 시키면 그것만 가져다주고, 탁자를 저장했다가 되돌린다. 켜는 파일은 이것 하나다.

    tools/robot/arm_run.sh tools/integrated/run.py --voice       # ⚠ 움직임: 전부 말로 (누구 말이든. 묻고 "응"이면 간다). "컵 갖다줘", "충전기 꽂아 줘", "저장해", "아까처럼 해 줘", "멈춰"
    tools/robot/arm_run.sh tools/integrated/run.py               # ⚠ 움직임: 글로 친다
    tools/robot/arm_run.sh tools/integrated/run.py 컵            # ⚠ 움직임: 몇 초 뒤 그것만 하고 끝난다
    뒤에 --check                                                 # 안 움직임 (홈에서만): 할 수 있는 자리인지 본다
    뒤에 --heard                                                 # --voice에서 들은 말과 버린 이유도 보여 준다
    뒤에 --step                                                  # 모델이 움직이기 전마다 Enter

먼저 켤 것과 파일별 일은 README.md. 사람이 비상정지 옆에서 직접 실행한다. 병은 빈 병. 사람 감시가 없으니 팔 근처에 아무도 없을 때만.
"""
from __future__ import annotations

import argparse
import copy
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import integrated  # noqa: E402,F401  (tools/act를 찾게)
import pour_trial as pt  # noqa: E402
import record_pick as rp  # noqa: E402
import spotlight  # noqa: E402
from integrated.card import open_card  # noqa: E402
from integrated.jobs import Jobs, chosen  # noqa: E402
from integrated.plugging import Plugger  # noqa: E402
from integrated.feeding import Feeding  # noqa: E402
from integrated.session import Session  # noqa: E402
from integrated.settings import C  # noqa: E402
from integrated.snacks import with_snack  # noqa: E402
from integrated.stations import Station, Trial  # noqa: E402
from integrated.table import JOBS, Table, fixtures  # noqa: E402

ROOT, rt = rp.ROOT, rp.rt


def options():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", nargs="*", help="휴지, 컵, 물, 충전기 가운데 할 것. 비우면 켜 둔 채 하나씩 묻는다")
    ap.add_argument("--voice", action="store_true", help="전부 말로 (글로 쳐도 된다)")
    ap.add_argument("--heard", action="store_true", help="--voice에서 들은 말과 버린 이유도 보여 준다 (말이 안 먹힐 때)")
    ap.add_argument("--check", action="store_true", help="움직이지 않고 재기만 (홈에서)")
    ap.add_argument("--step", action="store_true", help="모델이 움직이기 전마다 Enter")
    a = ap.parse_args()
    a.whole = C["model"]["whole"]                                 # False: 모델은 다가가기만, 맞추기·잡기·붓기는 잰 자리와 코드로 (2026-12-31 사용자). True: 배운 구간은 모두 모델이
    a.names = chosen(" ".join(a.jobs))
    if a.jobs and not a.names:
        raise SystemExit(f"{', '.join(JOBS)} 가운데에서 골라 주세요")
    return a


def configs(a) -> tuple:
    """(휴지 설정, {"cup", "bottle_open", "charger", "adapter"} 설정). adapter: 충전기 꽂기. 충전기 설정의 blocked: 실제 팔에서 못 하는 이유 (승인 전)."""
    from fetch_server import thing_config, zones
    files = [rp.load_config(rp.config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")]
    act = zones(copy.deepcopy(files[0]), "real")
    act["speed"] = rt.pick_speed(act["speed"], True)
    cfgs = {"cup": zones(rp.top_pick.setup(*copy.deepcopy(files), "cup", moves=not a.check), "real")}
    cfgs["cup"]["speed"] = rt.pick_speed(cfgs["cup"]["speed"], True)
    cfgs["bottle_open"] = pt.config("check" if a.check else "real", None, not a.step)
    cfgs["charger"] = zones(rp.top_pick.setup(*copy.deepcopy(files), "charger", moves=False), "real")
    cfgs["charger"]["speed"] = rt.pick_speed(cfgs["charger"]["speed"], True)
    try:                                                          # 승인 전이어도 다른 일은 할 수 있게 켜고, 충전기만 거절한다
        rp.top_pick.setup(*copy.deepcopy(files), "charger")
    except rp.top_pick.NotApproved:
        cfgs["charger"]["blocked"] = "충전기는 아직 실제 로봇 사용 승인 전이에요 (top.yaml charger approved)"
    try:
        cfgs["adapter"] = thing_config("adapter", moves=True)
    except rp.top_pick.NotApproved:
        cfgs["adapter"] = {**zones(thing_config("adapter", moves=False), "real"), "blocked": "충전기 꽂기는 아직 실제 로봇 사용 승인 전이에요 (top.yaml adapter approved)"}
    for k in ("cup", "bottle_open"):                              # 모델이 하는 컵과 물만, 녹화할 때와 같은 틈으로
        cfgs[k]["side"]["space"] = C["paths"]["space"]
    for c in (act, cfgs["cup"], cfgs["charger"]):                 # 붓기(40N)와 꽂기(누르는 힘)는 그대로
        c["force"]["open_above"], c["give"]["force_n"] = C["move"]["open_above"], C["move"]["give_n"]
    if a.step:
        act["loop"]["max_s"] = cfgs["cup"]["loop"]["max_s"] = 1800            # 사람이 Enter를 누르기까지 기다리는 시간도 들어간다
    return act, cfgs


def models(act: dict, cfgs: dict):
    """휴지, 컵, 물의 모델 (act.yaml mix). 셋 다 spot-smolvla v1, 한 번만 켠다 (2026-12-31 사용자)."""
    return pt.mixed({**cfgs["bottle_open"], "mix": act["mix"]})


def look(arm, act, table, names) -> int:
    """--check: 재기만 한다."""
    if not rt.at_home(arm, act):
        print("홈 자세가 아니라서 잴 수 없습니다 (움직이지 않았습니다)")
        return 1
    bad = table.survey(names)
    if "충전기" in names and table.charger.cfg.get("blocked"):
        bad.append(table.charger.cfg["blocked"])
    if table.box:
        print(table.told())
    print("\n".join(["이대로는 할 수 없습니다:", *("  - " + b for b in bad)]) if bad else f"{', '.join(names)} 할 수 있는 자리입니다. 확인만 했고 움직이지 않았습니다")
    return 1 if bad else 0


def main() -> int:
    a = options()
    act, cfgs = configs(a)
    rt.warn_zones()
    voice = screen = arm = cam = eyes = tasks = meal = None
    card = None if a.check else open_card(ROOT)                   # 로봇에 연결하기 전에. DB 비밀번호가 없으면 여기서 끝난다
    if card:
        stop = card.refuse("물")
        print(f"환자: {card.name() or '고르지 않음 (설정값의 환자)'}. 지금 물은 {'거절: ' + stop if stop else '줄 수 있음'} (환자 화면에서 바꾸면 바로 따라 바뀝니다)", flush=True)

    def say(text: str) -> None:
        print("  " + text, flush=True)
        with open(ROOT / "logs/integrated/said.log", "a", encoding="utf-8") as f:      # 막힌 이유를 나중에 볼 수 있게 (2026-12-31)
            f.write(f"{time.strftime('%F %T')} {text}\n")
        if voice or screen:
            (voice or screen).aloud(text)
    ask = (lambda text: "" if rp.wait(f"  다음: {text} (Enter = 예, q = 그만)") == "" else "사람이 그만둠") if a.step else (lambda text: "")
    try:
        if not (a.voice or a.check or a.names):
            from integrated.voice import Screen
            screen = Screen()                                     # 글로 켜도 환자 화면에 단계를 보이고 [멈춤]을 받는다
        if a.voice and not (a.check or a.names):
            from integrated.voice import Voice
            print("음성을 켭니다 (마이크가 켜집니다. 들은 말은 저장하지 않습니다)", flush=True)
            voice = Voice(ROOT, a.heard)
        tasks = models(act, cfgs)                                 # 모델이 없으면 로봇에 연결하기 전에 끝난다
        cam = rt.topic_camera()
        if cam is None:
            raise SystemExit("카메라 토픽이 없습니다. 다른 터미널에서 먼저: CAM_FPS=30 tools/robot/camera_topic.sh")
        eyes, det = with_snack(rp.settings()["eyes"]), None      # det: 휴지 갑을 또 보던 YOLOE. 이제 쓰지 않는다 (jobs.py _pull)
        if tasks.spots and getattr(eyes, "snack", None) is None:
            raise SystemExit("모델에 줄 물건 표시 사진을 만들 수 없습니다 (objects-rfdetr v4가 켜지지 않음)")
        real = rp.load_config(rp.config_path(ROOT, "real.yaml"))
        grip = real["gripper"]["force_n"]
        arm = rt.connect(act, real)

        def make(label: str, task: str):
            return Station(arm, cam, eyes, cfgs[label], label, None, ROOT / "logs/integrated", "fetch", tasks.at(task))
        bottle, cup = make("bottle_open", "grasp"), make("cup", "cup")
        charger = Station(arm, cam, eyes, cfgs["charger"], "charger", None, ROOT / "logs/integrated", "fetch")      # 모델 없이
        if tasks.spots:                                           # 이미 켠 과자 모델(objects-rfdetr v4)이 표시 사진을 만들 때 쓴 것과 같다 (spotlight.MODEL)
            tasks.show(spotlight.seer(eyes.snack, bottle.links, bottle.hand, bottle.tcp, bottle.k))
        cup.watch = charger.watch = watch = bottle.watch                          # 정지(Ctrl+C, 화면, 말)는 하나로 모은다
        watch.window = False                                      # 카메라 창은 띄우지 않는다 (2026-12-29 사용자). 환자 화면이 있다
        for st in (bottle, cup, charger):
            st.rescue, st.whole, st.search, st.tell = not a.whole, a.whole, not a.check, say
            st.fixed = [*st.fixed, *fixtures()]
            st.c = {**st.c, "paper": {**st.c["paper"], "up": C["see"]["paper_up"]}}
        table = Table(bottle, cup, charger)
        table.trial = Trial(bottle, ask, say)
        table.learned = C["model"]["learned"] if a.whole else {}
        table.trial.model = tasks if a.whole else None            # 든 병을 옮기고, 기울이고, 세우는 것도 모델이 (vla_pour.py)
        bottle.policy, cup.policy = table.alone(bottle.policy, "물"), table.alone(cup.policy, "컵")
        if a.check:
            return look(arm, act, table, a.names or JOBS)
        if voice or screen:
            (voice or screen).watch, watch.ear = watch, (voice or screen).why
        jobs = Jobs(arm, cam, det, act, cfgs, table.alone(tasks.at("tissue"), "휴지"), table, watch, say, ask, grip, rt.box_finder(cam, act), rt.aimer(cam, act))
        jobs.whole, jobs.hands, jobs.search = a.whole, True, True

        print("⚠ 고르면 팔이 움직입니다. 비상정지 옆에 서고, 팔 근처를 비우고, 병은 빈 병. 멈추기: 비상정지, Ctrl+C", flush=True)
        if a.names:
            print(f"{act['go_wait_s']}초 뒤 {', '.join(a.names)}만 합니다 (그만두기: Ctrl+C)", flush=True)
            try:
                time.sleep(act["go_wait_s"])
            except KeyboardInterrupt:
                return 0
            s = Session(arm, act, cfgs, table, jobs, watch, say, ask, grip, card=card)
            return 0 if s.homeward() and s.fetch(a.names) and s.ok else 1
        from bedside_core.env import load_env
        from bedside_core.memory import tables
        load_env(ROOT / ".env")
        s = Session(arm, act, cfgs, table, jobs, watch, say, ask, grip, voice, tables.Tables(ROOT / "data"), card=card, screen=screen)
        s.plugger = Plugger(arm, cfgs["adapter"], table, watch, say, lambda step: s.show("꽂기", step, "running"), lambda text: "화면으로 함 (눈으로 본 것은 적지 않음)")
        s.feeder = meal = Feeding(arm, act, cam, table, watch, s.tell, lambda step: s.show("과자", step, "running"), s.confirm, s.link)
        signal.signal(signal.SIGTSTP, lambda *_: setattr(watch, "why", "사람이 멈춤"))      # 그냥 두면 Ctrl+Z에 감시하는 프로그램만 얼고 팔은 계속 간다
        if voice:                                                 # 홈으로 갈 때도 "멈춰"를 듣게 먼저 기다린다
            print("음성 모델을 기다립니다", flush=True)
            if not voice.ready():
                raise SystemExit("음성이 켜지지 않았습니다. 마이크를 확인하세요. 글로 하려면 --voice를 빼세요")
        if not s.homeward() and not s.cancel():
            return 1
        if rt.at_home(arm, act):
            print("물건 자리를 재고 기억합니다 (안 움직임)", flush=True)
            s.begin()
        (ROOT / "logs/integrated/ready").touch()                  # start.sh가 이것을 보고 환자 화면을 켠다. 이보다 먼저 누른 것은 run()이 버린다
        return s.run()
    finally:
        for x in (eyes, meal, cam, tasks, voice, screen):
            if x is not None:
                x.close()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)          # 로봇 연결의 스레드가 남아 있으면 끝날 때 죽는다 (record_pick.py와 같음)
