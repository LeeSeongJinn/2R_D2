"""손 인식 지연 통계와 stop_latency_s 추천 (P6). 순수 계산 — 카메라 없이 테스트한다.

실효 인식 지연 = 처리 지연(95%) + 가장 길게 연속으로 손을 놓친 시간
  (손을 3프레임 연속 놓치면 그만큼 늦게 알아챈다 — 처리 지연만 재면 과소평가)
stop_latency_s = 실효 인식 지연 + (최대 정지 거리 / 속도) × 여유배
여유 거리 = 속도 × (1/monitor_hz + stop_latency_s)
"""
from __future__ import annotations

import numpy as np


def summarize(samples: list) -> dict:
    """samples: [{"frame_ts": 촬영 시각(초), "done_ts": 결과 시각(초), "detected": bool}, ...] (시간순)"""
    if len(samples) < 2:
        raise ValueError("표본이 너무 적습니다")
    det = [s for s in samples if s["detected"]]
    lat = np.array([s["done_ts"] - s["frame_ts"] for s in det]) if det else np.array([])
    if lat.size and lat.min() < 0:
        raise ValueError("결과 시각이 촬영 시각보다 빠릅니다 (시계 기준이 다름 — RealSense 전역 시간 켜기)")
    longest, start = 0.0, None
    for s in samples:
        if not s["detected"]:
            start = s["frame_ts"] if start is None else start
        elif start is not None:
            longest = max(longest, s["frame_ts"] - start)
            start = None
    if start is not None:
        longest = max(longest, samples[-1]["frame_ts"] - start)
    ts = np.array([s["frame_ts"] for s in samples])
    fps = (len(ts) - 1) / (ts[-1] - ts[0]) if ts[-1] > ts[0] else 0.0
    return {"n": len(samples), "detected": len(det), "miss_ratio": round(1 - len(det) / len(samples), 4),
            "lat_mean_s": round(float(lat.mean()), 4) if lat.size else None,
            "lat_p95_s": round(float(np.percentile(lat, 95)), 4) if lat.size else None,
            "lat_max_s": round(float(lat.max()), 4) if lat.size else None,
            "longest_miss_s": round(float(longest), 4), "fps": round(float(fps), 1)}


def recommend(cfg: dict, stats: dict, max_stop_mm: float, vel: float | None = None, factor: float = 2.0) -> dict:
    if stats["lat_p95_s"] is None:
        raise ValueError("손을 한 번도 못 찾았습니다")
    v = float(vel or cfg["robot"]["vel_default"])
    eff = stats["lat_p95_s"] + stats["longest_miss_s"]
    stop_lat = eff + (max_stop_mm / v) * factor
    hz = cfg["executor"]["monitor_hz"]
    margin = v * (1.0 / hz + stop_lat)
    s = cfg["safety"]
    guard = s["commit_hand_clearance"] + s["hand_radius_mm"]
    return {"effective_detect_s": round(eff, 4), "stop_latency_s": round(stop_lat, 3),
            "current_stop_latency_s": cfg["executor"]["stop_latency_s"],
            "margin_mm": round(margin, 1), "guard_mm": guard, "total_stop_zone_mm": round(guard + margin, 1),
            "note": ("현재 값보다 큼 → 올려야 안전" if stop_lat > cfg["executor"]["stop_latency_s"]
                     else "현재 값으로 충분")}
