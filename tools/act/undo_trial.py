#!/usr/bin/env python3
"""⚠ 팔이 움직인다. 되돌리기만 해 보는 프로그램. 켤 때 컵과 병의 자리를 기억하고, "되돌리기"라고 치면 그 자리로 옮긴다. 사람이 비상정지 옆에서 직접 실행한다.

    tools/robot/arm_run.sh tools/act/undo_trial.py            # 자리 기억(안 움직임) → 물건을 옮긴다 → "되돌리기"
    tools/robot/arm_run.sh tools/act/undo_trial.py --check    # 안 움직임: 자리를 잴 수 있는지만

모델을 쓰지 않는다. 옮기는 것은 fetch_thing.put_back 그대로다 (길 검사, 힘·속도 감시, 원래 자리가 비었는지). 휴지 갑은 옮기지 않고 피해 가기만 한다.
멈추기: 비상정지, Ctrl+C. Ctrl+Z도 멈춤으로 받는다 (그냥 두면 감시하는 프로그램만 얼고 팔은 계속 간다).
"""
from __future__ import annotations

import argparse
import copy
import os
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import all_vla as av  # noqa: E402
import go_home  # noqa: E402
import table_memory as tm  # noqa: E402

rp, pt, rt, ROOT = av.rp, av.pt, av.rt, av.ROOT


def say(text: str) -> None:
    print("  " + text, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="움직이지 않고 자리만 잰다 (홈에서)")
    a = ap.parse_args()
    from fetch_server import zones
    files = [rp.load_config(rp.config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")]
    act = zones(copy.deepcopy(files[0]), "real")
    act["speed"] = rt.pick_speed(act["speed"], True)
    cfgs = {"cup": zones(rp.top_pick.setup(*copy.deepcopy(files), "cup", moves=not a.check), "real"), "bottle_open": pt.config("check" if a.check else "real", None, True)}
    cfgs["cup"]["speed"] = rt.pick_speed(cfgs["cup"]["speed"], True)
    force = {"cup": cfgs["cup"]["things"]["cup"]["force_n"], "bottle_open": cfgs["bottle_open"]["side"]["pour"]["force_n"]}
    rt.warn_zones()
    arm = cam = eyes = None
    try:
        cam = rt.topic_camera()
        if cam is None:
            raise SystemExit("카메라 토픽이 없습니다. 다른 터미널에서 먼저: CAM_FPS=30 tools/robot/camera_topic.sh")
        eyes = rp.open_eyes(rp.settings()["eyes"])
        arm = rt.connect(act, rp.load_config(rp.config_path(ROOT, "real.yaml")))
        st = {k: av.Station(arm, cam, eyes, c, k, None, ROOT / "logs/all_vla", "fetch", None) for k, c in cfgs.items()}
        for s in st.values():
            s.c = {**s.c, "paper": {**s.c["paper"], "up": av.PAPER_UP}}
        watch = st["cup"].watch = st["bottle_open"].watch
        signal.signal(signal.SIGTSTP, lambda *_: setattr(watch, "why", "사람이 멈춤"))
        table = av.Table(st["bottle_open"], st["cup"])

        def use(s) -> None:
            arm.speed = s.cfg["speed"]
            if hasattr(arm, "g"):
                arm.g.g["force_n"] = force[s.key]

        if not rt.at_home(arm, act):
            if a.check:
                print("홈 자세가 아니라서 잴 수 없습니다 (움직이지 않았습니다)")
                return 1
            tilted = cfgs["cup"]
            with watch:
                if go_home.home(arm, act, watch, tilted=tilted) or not rt.at_home(arm, act):
                    return 1
        print("지금 자리를 기억합니다 (안 움직임)", flush=True)
        goals = tm.remember(table, say)
        if a.check or not goals:
            return 0 if goals else 1
        print("⚠ 이제 컵이나 병을 손으로 다른 자리에 옮기세요. 다 옮기고 손을 뺀 뒤 되돌리기를 치면 팔이 바로 움직입니다", flush=True)
        while True:
            try:
                text = rp.wait("\n되돌리기 (치고 Enter하면 바로 움직입니다, q = 끝):")
            except KeyboardInterrupt:
                return 0
            if text in ("q", "Q"):
                return 0
            if text != "되돌리기":
                print("'되돌리기'라고 치거나 q를 치세요. 움직이지 않았습니다")
                continue
            with watch:
                watch.why = ""
                if arm.width() < av.THIN:
                    arm.open_gripper()
                if arm.width() < act["gripper"]["open_min"]:
                    print("그리퍼가 무언가를 쥐고 있어 시작하지 않습니다")
                    continue
                if not tm.undo(table, goals, use, say):
                    print("로봇은 그 자리에 서 있습니다. 더 움직이지 말고 알려 주세요", flush=True)
                    return 1
    finally:
        for x in (eyes, cam):
            if x is not None:
                x.close()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)          # 로봇 연결의 스레드가 남아 있으면 끝날 때 죽는다
