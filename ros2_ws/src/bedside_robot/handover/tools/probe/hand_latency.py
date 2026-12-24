"""손 인식 지연 측정 (P6) → executor.stop_latency_s 추천. 로봇은 움직이지 않는다.
  python tools/probe/hand_latency.py --frames 300 --case 일반          # 손을 화면에서 계속 움직이기
  python tools/probe/hand_latency.py --frames 100 --case 팔아래        # 어려운 경우들도 각각
  python tools/probe/hand_latency.py --dry-run
RealSense 전역 시간(global_time_enabled)으로 촬영 시각을 컴퓨터 시계에 맞춘다.
"""
import json

import numpy as np
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import load, parser  # noqa: E402

from leash_arm.hw.latency import recommend, summarize  # noqa: E402


def measure_real(cfg, n):
    import cv2
    import mediapipe as mp
    import pyrealsense2 as rs
    c = cfg["camera"]
    pipe, conf = rs.pipeline(), rs.config()
    conf.enable_stream(rs.stream.color, c["width"], c["height"], rs.format.bgr8, c["fps"])
    prof = pipe.start(conf)
    for s in prof.get_device().query_sensors():
        if s.supports(rs.option.global_time_enabled):
            s.set_option(rs.option.global_time_enabled, 1)
    hands = mp.solutions.hands.Hands(max_num_hands=cfg["perception"]["max_hands"],
                                     min_detection_confidence=cfg["perception"]["hand_conf"])
    for _ in range(c["warmup_frames"]):
        pipe.wait_for_frames()
    out = []
    try:
        for _ in range(n):
            f = pipe.wait_for_frames().get_color_frame()
            frame_ts = f.get_timestamp() / 1000.0           # 전역 시간(ms) → 초, 컴퓨터 시계 기준
            img = cv2.cvtColor(np.asanyarray(f.get_data()), cv2.COLOR_BGR2RGB)
            r = hands.process(img)
            out.append({"frame_ts": frame_ts, "done_ts": time.time(), "detected": bool(r.multi_hand_landmarks)})
    finally:
        pipe.stop()
    return out


def synthetic(n, fps=30, lat=0.045, miss_every=25, seed=0):
    import random
    rng = random.Random(seed)
    out, t = [], 1000.0
    for i in range(n):
        t += 1 / fps
        det = not (i % miss_every in (0, 1))                  # 가끔 2프레임 연속 놓침
        out.append({"frame_ts": t, "done_ts": t + lat + rng.uniform(0, 0.02), "detected": det})
    return out


def main(argv=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--case", default="일반")
    ap.add_argument("--max-stop-mm", type=float, default=6.7, help="H3에서 잰 최대 정지 거리")
    ap.add_argument("--save", help="원시 측정값 JSON 저장 경로")
    a = ap.parse_args(argv)
    cfg = load(a)
    samples = synthetic(a.frames) if a.dry_run else measure_real(cfg, a.frames)
    st = summarize(samples)
    rec = recommend(cfg, st, a.max_stop_mm)
    print(f"[{a.case}] 프레임 {st['n']} / 손 찾음 {st['detected']} (놓침 {st['miss_ratio']:.1%}) / FPS {st['fps']}")
    print(f"  처리 지연: 평균 {st['lat_mean_s']}s, 95% {st['lat_p95_s']}s, 최대 {st['lat_max_s']}s")
    print(f"  가장 길게 연속으로 놓친 시간: {st['longest_miss_s']}s")
    print(f"  → 실효 인식 지연 {rec['effective_detect_s']}s")
    print(f"  → 추천 stop_latency_s {rec['stop_latency_s']} (현재 {rec['current_stop_latency_s']}) — {rec['note']}")
    print(f"  → 여유 {rec['margin_mm']}mm + 기본 {rec['guard_mm']}mm = 경로에서 {rec['total_stop_zone_mm']}mm 안의 손 끝이면 정지")
    if a.save:
        with open(a.save, "w", encoding="utf-8") as f:
            json.dump({"case": a.case, "stats": st, "recommend": rec, "samples": samples}, f, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
