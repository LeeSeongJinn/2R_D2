#!/usr/bin/env python3
"""⚠ 팔이 움직인다. 홈 자세로만 간다. 그리퍼는 건드리지 않는다. 사람이 비상정지 옆에서 직접 실행한다.

    tools/robot/arm_run.sh tools/act/go_home.py            # 5초 뒤 느리게: 낮으면 먼저 위로, 그다음 홈으로
    tools/robot/arm_run.sh tools/act/go_home.py --check    # 안 움직임: 갈 수 있는 길인지만 본다

탁자 위 물건은 보지 않는다. 팔과 홈 사이는 사람이 비운다. 멈추기: 비상정지, Ctrl+C.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/act"), str(ROOT / "tools/robot")]
import real_trial as rt  # noqa: E402

from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot import side_pick, top_pick  # noqa: E402


class Stop(rt.Watch):
    """카메라 창 없이 Ctrl+C만 본다."""

    def __init__(self):
        self.cam, self.why, self.text = None, "", ""

    def __call__(self) -> str:
        return self.why


def blocked(arm, cfg: dict) -> str:
    """홈까지 갈 수 없는 이유. 갈 수 있으면 ""."""
    now, paths = arm.joints(), rt.home_paths(arm.joints(), cfg)
    if isinstance(paths, str):
        return paths
    for p in paths:
        why = joint_path.check(now, p, cfg["limits"]) or (side_pick.guard(now, p, cfg) if "side" in cfg else "")
        if why:
            return why
        now = p[-1]
    return ""


def home(arm, cfg: dict, watch, check: bool = False, tilted: dict | None = None) -> int:
    if rt.at_home(arm, cfg):
        print("이미 홈입니다")
        return 0
    why = blocked(arm, cfg)
    if why and tilted and not blocked(arm, tilted):               # 컵·병을 잡느라 손이 기운 자세는 휴지 기준의 범위 밖이다. 컵 기준으로 똑같이 검사한다
        cfg, why = tilted, ""
    if why or check:
        print(f"홈으로 갈 수 없습니다: {why}. 움직이지 않았습니다" if why else "홈으로 갈 수 있습니다. 확인만 했고 움직이지 않았습니다")
        return 1 if why else 0
    print(f"⚠ {cfg['go_wait_s']}초 뒤 홈으로 갑니다. 비상정지 옆에 서고 팔 근처를 비워 주세요 (멈추기: Ctrl+C)", flush=True)
    try:
        time.sleep(cfg["go_wait_s"])
    except KeyboardInterrupt:
        print("움직이지 않았습니다")
        return 0
    why = rt.go_home(arm, cfg, watch)
    print("홈에 왔습니다" if not why else f"홈으로 가지 못함: {why}. 로봇은 그 자리에 있습니다. 더 움직이지 말고 알려 주세요")
    return 1 if why else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="움직이지 않고 갈 수 있는지만")
    a = ap.parse_args()
    from fetch_server import zones
    files = [rt.load_config(rt.config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")]
    cup = zones(top_pick.setup(*copy.deepcopy(files), "cup", moves=not a.check), "real")
    cfg = zones(files[0], "real")
    for c in (cfg, cup):
        c["speed"] = rt.pick_speed(c["speed"], True)
    arm = rt.connect(cfg, rt.load_config(rt.config_path(ROOT, "real.yaml")))
    print(f"홈과 차이 {np.degrees(np.abs(arm.joints() - cfg['start_joints']).max()):.0f}도, 그리퍼 {arm.width() * 1000:.0f}mm", flush=True)
    return home(arm, cfg, Stop(), a.check, cup)


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)          # 로봇 연결의 스레드가 남아 있으면 끝날 때 죽는다
