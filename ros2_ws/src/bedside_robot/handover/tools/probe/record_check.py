"""이 스크립트는 로봇을 움직이지 않는다. 녹화기를 5초 돌려 그림·깊이·로봇 값이 같은 시각으로 저장되는지 본다.
  source tools/robot_env.sh && python tools/probe/record_check.py
시험 녹화는 임시 폴더에 만들고 지운다 (학습 데이터에 섞이지 않는다).
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from leash_arm.config import load_config  # noqa: E402
from leash_arm.hw.record import Recorder  # noqa: E402
from leash_arm.hw.stream import RobotStream  # noqa: E402
from leash_arm.hw.view import SharedCamera  # noqa: E402
from leash_arm.hw.wrist import open_camera  # noqa: E402
from leash_arm.robot import init_dsr  # noqa: E402


def main(seconds: float = 5.0) -> int:
    cfg = load_config()
    w = cfg["wrist"]
    cfg["camera"].update(width=w["width"], height=w["height"])
    _, _, dr = init_dsr(cfg, "leash_probe_record")
    stream = RobotStream(hz=w["record"]["force_hz"])
    cam = SharedCamera(open_camera(cfg))
    try:
        with tempfile.TemporaryDirectory() as tmp:
            r = Recorder(tmp, cam.read_t, w["record"]["fps"], stream=stream, fk=lambda q: dr.fkin(q, 0), info={"camera_clock": cam.clock})
            r.begin(task="시험")
            time.sleep(seconds)
            t0 = time.monotonic()
            r.end("fail")
            took, d = time.monotonic() - t0, r.last
            m = json.loads((d / "meta.json").read_text())

            def rows(n):
                return [json.loads(x) for x in (d / n).read_text().splitlines()] if (d / n).exists() else []
            sy, st, fo = rows("synced.jsonl"), rows("states.jsonl"), rows("forces.jsonl")
            mb = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6
        gap = [np.diff([x["t"] for x in k]) * 1000 for k in (sy, st, fo)]
        for name, g in zip(("그림", "관절", "힘·토크"), gap, strict=True):
            print(f"{name}: {len(g) + 1}개, 간격 중앙 {np.median(g):.1f}ms, 최대 {g.max():.1f}ms")
        empty = sum(any(v is None for k, v in x.items() if k != "width") for x in sy)
        off = float(np.abs(np.array(sy[-1]["tcp"][:3]) - np.array(dr.get_current_posx()[0][:3])).max())
        print(f"그림 시각: {m['camera_clock']}, 깊이 {m['depth']}장, 로봇 값이 빈 그림 {empty}장, 손끝 위치 차이 {off:.2f}mm")
        print(f"마무리 {took:.1f}초, 크기 {mb / seconds:.1f}MB/초, 오류 {m['error']}")
        ok = m["error"] is None and m["camera_clock"] == "capture" and m["depth"] == len(sy) == m["frames"] and not empty and off < 1
        print("✅ 녹화 준비됨" if ok else "❌ 문제가 있음")
        return 0 if ok else 1
    finally:
        stream.close()
        cam.close()


if __name__ == "__main__":
    sys.exit(main())
