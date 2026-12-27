"""화자 점수 계산. 장치와 모델 없이 시험할 수 있는 부분만 둔다."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ros2_ws/src/bedside_voice"))
from bedside_voice.voice_id import speech_only, unit, voiceprint  # noqa: E402,F401

CHUNK = 512
BUCKETS = (("0.6초 미만", 0.0, 0.6), ("0.6~1.2초", 0.6, 1.2), ("1.2초 이상", 1.2, float("inf")))
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)


def too_long(say: str, seconds: float) -> bool:
    """읽은 문장에 비해 소리가 너무 길면 주변 소리가 섞인 것으로 본다. 한 글자 0.35초에 여유 1.2초."""
    return seconds > 0.35 * sum(c.isalnum() for c in say) + 1.2


def score(print_: np.ndarray, embedding) -> float:
    return float(np.dot(print_, unit(embedding)))


def summarize(rows: list) -> list:
    """rows: {model, target, speaker, seconds, score}. score가 None이면 판별 불가.

    target == speaker면 본인. 모델·길이별로 본인 거부율과 타인 통과율을 낸다.
    """
    lines = []
    for model in dict.fromkeys(r["model"] for r in rows):
        lines.append(f"\n== {model}")
        for name, low, high in BUCKETS:
            here = [r for r in rows if r["model"] == model and low <= r["seconds"] < high]
            own = [r["score"] for r in here if r["speaker"] == r["target"]]
            other = [r["score"] for r in here if r["speaker"] != r["target"]]
            if not own and not other:
                continue
            lines.append(f"  [{name}] 본인 {len(own)}건 {_range(own)} / 타인 {len(other)}건 {_range(other)}")
            for t in THRESHOLDS:
                rejected = sum(s is None or s < t for s in own)
                passed = sum(s is not None and s >= t for s in other)
                lines.append(f"     기준 {t:.1f}: 본인 거부 {rejected}/{len(own)}, 타인 통과 {passed}/{len(other)}")
    return lines


def rank(rows: list) -> list:
    """방식마다 타인이 한 번도 통과하지 못하는 가장 낮은 기준과, 그때 본인이 거부되는 수. 거부가 적은 순서."""
    table = []
    for model in dict.fromkeys(r["model"] for r in rows):
        here = [r for r in rows if r["model"] == model]
        own = [r["score"] for r in here if r["speaker"] == r["target"]]
        other = [r["score"] for r in here if r["speaker"] != r["target"] and r["score"] is not None]
        if not own or not other:
            continue
        bar = max(other)
        rejected = sum(s is None or s <= bar for s in own)
        gap = float(np.median([s for s in own if s is not None] or [0])) - float(np.median(other))
        table.append({"model": model, "bar": bar, "rejected": rejected, "own": len(own), "gap": round(gap, 3)})
    return sorted(table, key=lambda t: (t["rejected"] / t["own"], -t["gap"]))


def _range(scores: list) -> str:
    got = [s for s in scores if s is not None]
    return f"(점수 {min(got):.2f}~{max(got):.2f}, 중앙 {float(np.median(got)):.2f})" if got else "(점수 없음)"
