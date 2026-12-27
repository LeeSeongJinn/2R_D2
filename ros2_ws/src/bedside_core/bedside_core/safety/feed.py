"""막대과자를 입 앞에 대 줄 때의 계산과 과자 끝 검사. ROS 없음, 길이 m.

로봇은 과자를 수평으로 사람 쪽(toward, 길이 1인 수평 벡터)에 내민다. 과자 끝은 손끝(TCP)보다 stick만큼 그쪽 앞에 있다.
설계: docs/superpowers/specs/2026-12-25-stick-snack-design.md
"""
from __future__ import annotations

import math

from .path import seg_point_dist


def _along(p, toward, d: float) -> tuple:
    return tuple(a + d * u for a, u in zip(p, toward))


def stop_point(mouth, gap: float, stick: float, toward=(1.0, 0.0, 0.0)) -> tuple:
    """과자 끝이 입에서 gap 앞에 오는 손끝 위치."""
    return _along(mouth, toward, -(gap + stick))


def _known(p) -> bool:
    return p is not None and len(p) == 3 and all(math.isfinite(v) for v in p)


def clear(tips: list, mouth, min_gap: float) -> tuple:
    """과자 끝이 tips를 차례로 지날 때 입에서 min_gap보다 가까워지지 않는지. 과자의 방향이 바뀌는 길에도 쓴다."""
    if not _known(mouth) or not len(tips) or not all(_known(p) for p in tips):
        return False, "입 위치를 확인할 수 없어요"
    segments = list(zip(tips, tips[1:])) or [(tips[0], tips[0])]
    if min(seg_point_dist(mouth, a, b) for a, b in segments) < min_gap:
        return False, "과자 끝이 입에 너무 가까워져요"
    return True, ""


def check_tip(points: list, stick: float, mouth, min_gap: float, toward=(1.0, 0.0, 0.0)) -> tuple:
    """손끝이 points를 차례로 지날 때 과자 끝이 입에서 min_gap보다 가까워지지 않는지."""
    if not all(_known(p) for p in points):
        return False, "입 위치를 확인할 수 없어요"
    return clear([_along(p, toward, stick) for p in points], mouth, min_gap)


def mouth_moved(start, now, limit: float) -> bool:
    """잰 뒤 입이 limit보다 움직였는지. 지금 위치를 모르면 움직인 것으로 본다."""
    return not _known(now) or math.dist(start, now) > limit
