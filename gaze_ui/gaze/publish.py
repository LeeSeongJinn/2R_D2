"""시선에서 고른 물건 이름과 시선 직선을 gaze 노드(ros2_ws/src/bedside_gaze)로 보낸다. 영상은 보내지 않는다."""
import json
import math
import urllib.request


def looked_name(ang, items: list, limit: float, apart) -> str:
    """시선에 가장 가까운 물건 이름. limit도 밖이면 ""."""
    best = min(items, key=lambda i: apart(ang, i["angle"]), default=None)
    return best["name"] if best is not None and apart(ang, best["angle"]) < limit else ""


def line(ang, eye) -> dict:
    """시선 각도(도)와 눈 위치(책상 cm) → 보낼 직선 (책상 좌표, m)."""
    yaw, pitch = (math.radians(float(a)) for a in ang)
    return {"eye": [float(v) / 100 for v in eye],
            "to": [math.cos(pitch) * math.sin(yaw), math.cos(pitch) * math.cos(yaw), math.sin(pitch)]}


def send(url: str, name: str, timeout: float = 0.3, **more) -> bool:
    try:
        req = urllib.request.Request(url.rstrip("/") + "/gaze", json.dumps({"name": name, **more}).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except (OSError, ValueError):
        return False
