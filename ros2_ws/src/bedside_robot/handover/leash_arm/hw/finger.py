"""그리퍼 손가락 방향 → plan.grasp_yaw_offset 판정 (로봇을 움직이지 않는 순수 계산).

플래너는 물체 긴 축 yaw θ에 대해 손목 yaw를 g = θ + grasp_yaw_offset으로 둔다.
그리퍼가 아래(B=180)를 볼 때 손목 yaw g에서
  - 손가락이 툴 x축으로 닫히면 닫히는 방향(로봇 좌표) φ ≡ g        (mod 180) → offset 90이어야 긴 축에 직각
  - 손가락이 툴 y축으로 닫히면                        φ ≡ g + 90   (mod 180) → offset 0이어야 긴 축에 직각
그래서 홈 자세의 손목 yaw g와, 홈에서 눈으로 본 닫히는 방향 φ(x축 0°, y축 90°)만 알면 offset이 정해진다.
"""
from __future__ import annotations

from ..geom import abc_to_yaw

AXIS_DEG = {"x": 0.0, "y": 90.0}


def _mod180(a: float) -> float:
    return float(a) % 180.0


def _near(a: float, b: float, tol: float) -> bool:
    d = abs(_mod180(a) - _mod180(b))
    return min(d, 180.0 - d) <= tol


def decide_grasp_offset(home_abc, closing_axis: str, tol_deg: float = 20.0) -> dict:
    """home_abc: 홈 자세 posx의 (A, B, C). closing_axis: 홈에서 손가락이 닫히는 방향 'x'(앞뒤) 또는 'y'(좌우)."""
    if closing_axis not in AXIS_DEG:
        raise ValueError("closing_axis는 'x'(사람 쪽 앞뒤) 또는 'y'(좌우)")
    g = abc_to_yaw(home_abc)
    phi = AXIS_DEG[closing_axis]
    if _near(phi, g, tol_deg):
        tool_axis, offset = "x", 90.0
    elif _near(phi, g + 90.0, tol_deg):
        tool_axis, offset = "y", 0.0
    else:
        return {"ok": False, "home_yaw": round(g, 2), "phi": phi,
                "reason": f"홈 손목 yaw {g:.1f}°가 x·y축과 {tol_deg}° 넘게 어긋나 판정할 수 없어요. "
                          "손목 yaw가 0° 또는 90° 근처인 자세에서 다시 보세요."}
    return {"ok": True, "home_yaw": round(g, 2), "phi": phi, "tool_axis": tool_axis, "offset": offset,
            "reason": f"홈 손목 yaw {g:.1f}°에서 손가락이 {'앞뒤(x)' if closing_axis == 'x' else '좌우(y)'}로 닫힘 "
                      f"→ 손가락은 툴 {tool_axis}축 → plan.grasp_yaw_offset = {offset:.0f}"}


def closing_angle(wrist_yaw: float, tool_axis: str) -> float:
    """손목 yaw와 손가락이 닫히는 툴 축 → 로봇 좌표에서 닫히는 방향(0~180°)."""
    return _mod180(wrist_yaw + (0.0 if tool_axis == "x" else 90.0))
