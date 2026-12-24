"""진짜 모델을 가짜 팔에 연결해 뽑기를 처음부터 끝까지 해 본다. 이 스크립트는 로봇을 움직이지 않는다.
  (먼저 policy_server.py를 켠 뒤)  venvs/act/bin/python tools/act/mock_run.py [val|train] [회 수] [smolvla]
카메라 사진은 녹화에서 지금 자세와 가장 비슷한 장면으로 대신한다. 실제 화면과 다르므로 성공률이 아니라 연결과 안전 검사 확인용이다.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import ROOT, settings  # noqa: E402

for p in ("bedside_core", "bedside_robot", "bedside_vla"):
    sys.path.insert(0, str(ROOT / "ros2_ws/src" / p))
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot.act_mock import MockJointArm, ReplayCamera  # noqa: E402
from bedside_robot.act_run import ActRun  # noqa: E402
from bedside_vla.client import PolicyClient, pick_model  # noqa: E402


def main(split: str = "val", count: str = "5", kind: str = "act") -> int:
    c, cfg = settings(), load_config(config_path(ROOT, "act.yaml"))
    cfg["model"] = pick_model(cfg, kind == "smolvla")
    sp = json.loads((ROOT / c["out"] / "split.json").read_text(encoding="utf-8"))
    done, cfg["loop"]["settle_s"], cfg["speed"]["tip_max"], cfg["speed"]["low"]["tip_max"] = 0, 0.0, 1e9, 1e9
    for e in sp[split][:int(count)]:
        d = ROOT / c["raw"] / sp["source"][e]["name"]
        rows = [json.loads(x) for x in (d / "synced.jsonl").read_text(encoding="utf-8").splitlines()]
        rows = [(np.radians(r["joint"]), r["grip_cmd"] == "close", f) for r, f in zip(rows, sorted((d / "frames").glob("*.jpg")))]
        real = joint_path.pose(next(q for q, shut, _ in rows if shut), cfg["limits"]["links"])[0] * 1000
        arm = MockJointArm(cfg["start_joints"], fast=30.0)
        r = ActRun(cfg, arm, ReplayCamera(arm, rows), PolicyClient(cfg["model"], cfg["limits"]["links"])).run()
        slow, done = sum(s for _, _, s in arm.log), done + r.ok
        off = np.array(r.closed_at) * 1000 - real if r.closed_at else None
        print(f"{d.name} ({real[0]:.0f},{real[1]:.0f}): {'끝까지 감' if r.ok else '멈춤: ' + r.reason} | {r.segments}번 나눠 이동, 실제 속도면 {slow:.0f}초"
              + (f" | 닫은 자리 차이 옆 {np.hypot(*off[:2]):.0f}mm 높이 {off[2]:+.0f}mm" if off is not None else ""), flush=True)
    print(f"끝까지 간 것 {done}/{len(sp[split][:int(count)])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
