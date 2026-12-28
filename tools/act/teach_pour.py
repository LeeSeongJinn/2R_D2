"""직접교시로 병 잡기와 붓기 자세를 알려 준다. 이 프로그램은 팔에 이동 명령을 보내지 않는다. 팔은 사람이 손으로 끈다.
⚠ 그리퍼는 물어본 뒤 두 번 움직인다 (닫기 40N, 열기). 그래서 사람이 직접 실행한다.

    tools/robot/arm_run.sh tools/act/teach_pour.py

순서: 홈에서 병과 컵을 카메라로 재기 → 잡는 자세 → 그리퍼 닫기 → 붓기 시작 자세(병을 세운 채 컵 옆) → 다 기울인 자세 → 병을 책상에 세우고 그리퍼 열기.
세 자세만 쓴다. 끌고 간 길, 멈춰 있는 동안의 떨림, 손의 작은 기울어짐은 버리고, 길은 pour_trial.py가 부딪힘을 검사하며 새로 만든다.
결과는 bedside_robot/config/pour_taught.yaml, 앞서 쓰던 것과 끌고 간 기록은 logs/pour/에 남는다. 병과 컵은 재고 나서 옮기면 안 된다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pour_trial as pt  # noqa: E402

rp, rt, sp = pt.rp, pt.rt, pt.sp
pour, pour_taught, side_pick = pt.pour, pt.pour_taught, pt.side_pick
STILL = math.radians(0.2)          # 이보다 흔들리면 다시 잰다


class Quit(Exception):
    pass


class Teach:
    def __init__(self, trial, ask, say=print):
        """ask(글, 기다리는 동안 부를 것): 사람이 친 글. ""이면 다음."""
        self.trial, self.st, self.ask, self.say, self.trace, self.holding = trial, trial.st, ask, say, [], False

    def _joints(self) -> np.ndarray:
        return np.asarray(self.st.arm.joints_at()[1] if hasattr(self.st.arm, "joints_at") else self.st.arm.joints(), float)

    def _log(self) -> None:
        now = time.monotonic()
        if not self.trace or now - self.trace[-1][0] >= 0.1:
            self.trace.append((now, *np.round(self._joints(), 5).tolist()))

    def _next(self, text: str) -> None:
        if self.ask(text + " (Enter = 다음, q = 그만)", self._log) != "":
            raise Quit()

    def pose(self, text: str, last=None, for_s: float = 0.5) -> np.ndarray:
        """사람이 끌어 놓고 Enter를 누른 자세. 0.5초의 가운데 값을 쓰고, 흔들리거나 앞 자세에서 안 움직였으면 다시 묻는다."""
        while True:
            self._next(text)
            end, got = time.monotonic() + for_s, []
            while not got or time.monotonic() < end:
                got.append(self._joints())
                time.sleep(0.02)
            q = np.median(got, axis=0)
            if np.ptp(got, axis=0).max() > STILL:
                self.say("  팔이 아직 움직입니다. 버튼을 놓고 멈춘 뒤 다시 눌러 주세요")
            elif last is not None and np.abs(q - last).max() < math.radians(2):
                self.say("  팔이 움직이지 않았습니다. 직접교시 버튼을 누른 채 끌어 주세요. 안 끌리면 펜던트를 수동 모드로 바꿔 주세요")
            else:
                return q

    def run(self) -> tuple:
        """(교시값, 고친 것들, 병 자리)."""
        spot, _ = self.trial.measure()
        table = spot.table
        cup = pour.cup_of(pt.on_table(self.trial.cup, self.trial.thing, table), self.trial.thing)
        thing, arm = self.st.thing, self.st.arm
        self.say(f"  병과 컵을 쟀습니다. 병: 앞으로 {spot.x * 100:.1f}, 왼쪽으로 {spot.y * 100:.1f}cm. 컵: 앞으로 {cup.x * 100:.1f}, 왼쪽으로 {cup.y * 100:.1f}cm. 이제 병과 컵을 옮기지 마세요")
        grasp = self.pose("1/5 벌린 손가락 사이에 병이 오게 끌어 주세요. 병을 밀지 마세요", self._joints())
        self._next("2/5 ⚠ 그리퍼가 닫힙니다. 손가락 사이에서 손을 빼 주세요")
        grasp = self._still(grasp)
        arm.close_gripper()
        self.holding = True
        lo, hi = thing["hold"]
        if not lo <= arm.width() <= hi:
            raise ValueError(f"병이 잡히지 않았어요 (그리퍼 폭 {arm.width() * 1000:.0f}mm)")
        start = self.pose("3/5 병을 세운 채 들어, 붓기 시작할 자리(컵 옆 위)로 끌어 주세요", grasp)
        tilted = self.pose("4/5 부을 만큼 기울여, 입구를 컵 위 원하는 곳에 맞춰 주세요", start)
        taught, notes = pour_taught.learn(grasp, start, tilted, spot, cup, self.st.cfg, thing)
        return taught, notes, spot

    def _still(self, was) -> np.ndarray:
        """그리퍼를 닫기 직전의 자세. 물어보는 동안 팔을 더 끌었으면 그 자세로 잡는다."""
        q = self._joints()
        if np.abs(q - was).max() > math.radians(0.5):
            self.say("  그 사이에 팔이 움직여, 지금 자세로 잡습니다")
        return q

    def put_down(self) -> None:
        if self.holding:
            self._next("5/5 ⚠ 그리퍼가 열립니다. 병을 책상에 세우고 병 위쪽을 잡아 주세요")
            self.st.arm.open_gripper()
            self.holding = False


def tried(st, taught: dict, spot, cup, bottle: str, angle=None) -> str:
    """교시값으로 이 자리에서 집고 붓는 길이 있는지 (계산만). 있으면 ""."""
    cfg = pt.config("check", angle, True, bottle, taught)
    cfg["others"] = st.cfg.get("others", [])
    thing = sp.sized(cfg["things"][bottle], spot)
    s = side_pick.Spot(spot.x, spot.y, side_pick.grip_z(spot.table, spot.top, thing), spot.yaw, spot.top, spot.table)
    links, post = cfg["limits"]["links"], pour.cup_of(cup, cfg["things"]["cup"])

    try:                                                      # pour_trial.py와 같게: 잡는 방향을 먼저 고르고, 거기서 부을 수 있는지 본다
        p = side_pick.plan(s, thing, cfg)
        pour.plan(p.legs["up"][-1], side_pick.held_by(p, s, thing, links), pour.mouth_in_hand(s, p.legs["up"][0], links), post, cfg)
    except side_pick.NoWay as e:
        return str(e)
    return ""


def save(taught: dict, path: Path, old: Path) -> None:
    import yaml
    if path.exists():
        old.parent.mkdir(parents=True, exist_ok=True)
        old.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# 직접교시한 값 (tools/act/teach_pour.py가 씀, 뜻은 bedside_robot/pour_taught.py). 길이 m, 각도 rad\n" + yaml.safe_dump(taught, allow_unicode=True, sort_keys=False), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bottle", choices=["bottle_open", "bottle"], default="bottle_open")
    a = ap.parse_args()
    cfg, name, eyes, teach = pt.config("real", None, False, a.bottle), f"{datetime.now():%Y%m%d_%H%M%S}", None, None
    cam = rp.topic_camera()
    if cam is None:
        raise SystemExit("카메라 토픽이 없습니다. 다른 터미널에서 먼저: CAM_FPS=30 tools/robot/camera_topic.sh")
    try:
        eyes = rp.open_eyes(rp.settings()["eyes"])
        real = rp.load_config(rp.config_path(rp.ROOT, "real.yaml"))
        real["gripper"]["force_n"] = cfg["things"][a.bottle]["force_n"]
        arm = rt.connect(cfg, real)
        if arm.width() < cfg["gripper"]["open_min"]:
            print("그리퍼가 닫혀 있어 시작하지 않습니다")
            return 1
        st = rp.Station(arm, cam, eyes, cfg, a.bottle, None, pt.OUT, "fetch")
        trial = pt.Trial(st, lambda text: "")
        teach = Teach(trial, lambda text, show: rp.wait(text, show))
        print("이 프로그램은 팔을 움직이지 않습니다. 직접교시 버튼을 누른 채 손으로 끌어 주세요. 비상정지는 손 닿는 곳에 두세요")
        why, taught = "", None
        try:
            taught, notes, spot = teach.run()
        except (sp.NotYet, side_pick.NoWay, ValueError, RuntimeError) as e:
            why = str(e)
        if teach.trace:
            pt.OUT.mkdir(parents=True, exist_ok=True)
            (pt.OUT / f"{name}_teach.json").write_text(json.dumps({"taught": taught, "why": why, "trace": teach.trace}, ensure_ascii=False))
        teach.put_down()
        if why:
            print(f"저장하지 않음: {why}")
            return 1
        print("교시한 값\n  " + pour_taught.told(taught))
        for n in notes:
            print(f"  고침: {n}")
        taught = {"time": f"{datetime.now():%Y-%m-%d %H:%M}", "bottle": a.bottle, **taught}
        why = tried(st, taught, spot, pt.on_table(trial.cup, trial.thing, spot.table), a.bottle)
        if why:
            print(f"저장하지 않음: 이 자세로는 안전하게 갈 길이 없어요: {why}\n기록: {pt.OUT / (name + '_teach.json')}")
            return 1
        save(taught, pt.TAUGHT, pt.OUT / f"{name}_before.yaml")
        print(f"저장했습니다: {pt.TAUGHT}\n팔을 병에서 빼 홈 가까이 두고, 펜던트를 수동으로 바꿨으면 자동 모드로 돌려 주세요")
        return 0
    except (Quit, KeyboardInterrupt):
        print("\n그만뒀습니다. 저장하지 않았습니다")
        if teach and teach.holding:
            print("⚠ 그리퍼가 아직 병을 쥐고 있습니다")
        return 1
    finally:
        for x in (eyes, cam):
            if x is not None:
                x.close()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
