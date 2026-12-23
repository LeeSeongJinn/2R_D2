"""정지 유지, 감시 끊김, 출발 전 검사. cause 값은 RobotStatus.CAUSE_*와 같다."""
from __future__ import annotations

VOICE_STOP, EMERGENCY, SAFETY, LOST = 1, 2, 3, 4


class StopLatch:
    def __init__(self):
        self.stopped, self.cause, self.reason = False, 0, ""

    def trip(self, cause: int, reason: str) -> None:
        if self.stopped and (self.cause == EMERGENCY or cause != EMERGENCY):
            return                        # 처음 원인을 남긴다. 긴급만 덮어쓴다
        self.stopped, self.cause, self.reason = True, cause, reason

    def release(self, faults: list) -> tuple:
        if faults:
            return False, ", ".join(faults)
        self.stopped, self.cause, self.reason = False, 0, ""
        return True, ""


class Watch:
    SOURCES = ("voice", "gaze")

    def __init__(self, heartbeat_lost_s: float, monitor_stale_s: float):
        self.lost_s, self.stale_s = heartbeat_lost_s, monitor_stale_s
        self.beats: dict = {}
        self.seen = None                  # (valid, 시각)

    def beat(self, source: str, now: float) -> None:
        self.beats[source] = now

    def human(self, valid: bool, now: float) -> None:
        self.seen = (valid, now)

    def faults(self, now: float) -> list:
        out = [f"{s} 생존 신호 끊김" for s in self.SOURCES
               if s not in self.beats or now - self.beats[s] > self.lost_s]
        if self.seen is None or not self.seen[0] or now - self.seen[1] > self.stale_s:
            out.append("사람 감시 끊김")
        return out


def _inside(p, lo, hi) -> bool:
    return all(a <= v <= b for v, a, b in zip(p, lo, hi))


def precheck(object_id: str, label: str, destination: str, objects: dict, frame: str, cfg: dict) -> tuple:
    """objects: id -> (label, (x, y, z)). 필요한 설정값이 없으면 거부한다."""
    place = (cfg.get("places") or {}).get(destination)
    ws = cfg.get("workspace") or {}
    boxes = cfg.get("forbidden_boxes")
    if place is None or ws.get("min") is None or ws.get("max") is None or boxes is None:
        return False, "설정값이 없어요"
    if frame != cfg["frames"]["base"]:
        return False, f"좌표 기준이 달라요: {frame}"
    if object_id not in objects:
        return False, "물체가 보이지 않아요"
    seen_label, position = objects[object_id]
    if seen_label != label:
        return False, "물체와 이름이 달라요"
    for p in (position, place):
        if not _inside(p, ws["min"], ws["max"]):
            return False, "작업 영역 밖이에요"
        if any(_inside(p, b["min"], b["max"]) for b in boxes):
            return False, "금지 구역이에요"
    return True, ""
