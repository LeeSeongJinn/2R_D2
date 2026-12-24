"""이 스크립트는 로봇을 움직이지 않는다. 충전기 꽂기(top.yaml adapter.plug)에 쓸 자리를 관절값으로 잰다.

  1. 어댑터를 거치대에 세우고, 사람이 팔을 손으로 끌어 그리퍼를 수직으로 세운 채 어댑터를 쥔다 (윗면에서 bite만큼 아래)
       python tools/probe/plug_points.py holder
  2. 멀티탭의 전원을 빼고, 어댑터를 끝까지 꽂은 채로 같은 방법으로 쥔다
       python tools/probe/plug_points.py socket
  3. 나온 줄을 top.yaml에 옮겨 적고 (strip은 자로 잰다)
       python tools/probe/plug_points.py --check      로봇 없이: 적은 자리로 갈 수 있는지 계산만 한다
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("bedside_core", "bedside_robot", "bedside_vla"):
    sys.path.insert(0, str(ROOT / "ros2_ws/src" / p))
sys.path.insert(0, str(ROOT / "tools/act"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402

LEAN, SHAKE = math.radians(3.0), 0.0005        # 이보다 기울었거나 재는 동안 움직였으면 다시


def measure(joints, links) -> list:
    """관절값들 → [x, y, z, 손가락이 벌어지는 방향]. 기울었거나 흔들렸으면 ValueError."""
    got = [joint_path.frame(q, links) for q in joints]
    p, r = np.array([g[0] for g in got]), got[-1][1]
    lean = math.acos(max(-1.0, min(1.0, -float(r[2, 2]))))
    if np.ptp(p, axis=0).max() > SHAKE:
        raise ValueError(f"재는 동안 팔이 움직였어요 ({np.ptp(p, axis=0).max() * 1000:.1f}mm)")
    if lean > LEAN:
        raise ValueError(f"그리퍼가 {math.degrees(lean):.1f}도 기울었어요. {math.degrees(LEAN):.0f}도 안으로 세워 주세요")
    x, y, z = p.mean(0).tolist()
    return [round(x, 4), round(y, 4), round(z, 4), round(math.atan2(r[1, 0], r[0, 0]) % math.pi, 4)]


def check(cfg: dict) -> str:
    """top.yaml의 자리로 집고 옮기고 꽂는 길이 있으면 "", 아니면 이유."""
    from bedside_robot import plug
    from bedside_robot.give import slow_cfg
    from bedside_robot.side_pick import NoWay
    thing = cfg["things"]["adapter"]
    if plug.missing(thing):
        return plug.missing(thing)
    a, b = thing["plug"]["holder"], thing["plug"]["socket"]
    if math.hypot(a[0] - b[0], a[1] - b[1]) < 0.10:
        return "거치대와 멀티탭 구멍이 10cm보다 가까워요"
    try:
        plug.plan(thing, slow_cfg(cfg))
    except NoWay as e:
        return str(e)
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("where", nargs="?", choices=("holder", "socket"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    from bedside_robot import top_pick
    cfg = top_pick.setup(*(load_config(config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")), "adapter", moves=False)
    if a.check or not a.where:
        why = check(cfg)
        print(why or "길이 있어요 (계산만 했고 실물은 확인하지 않음)")
        return 1 if why else 0
    from act_look import Joints
    joints = Joints(load_config(config_path(ROOT, "real.yaml"))["arm"]["id"])
    got = [joints.read() for _ in range(20) if not time.sleep(0.05)]
    try:
        print(f"      {a.where}: {measure(got, cfg['limits']['links'])}")
    except ValueError as e:
        print(e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
