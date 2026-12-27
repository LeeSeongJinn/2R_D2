"""정지 유지, 감시 끊김, 출발 전 검사. cause 값은 RobotStatus.CAUSE_*와 같다."""
from __future__ import annotations

from . import path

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
    SOURCES = {"voice": "음성(마이크)", "gaze": "시선"}

    def __init__(self, heartbeat_lost_s: float, monitor_stale_s: float, people: bool = True):
        """people=False: 사람 감시 없이 (시선 신호도 감시 프로그램이 보낸다). 음성은 그대로 본다."""
        self.people = people
        self.lost_s, self.stale_s = heartbeat_lost_s, monitor_stale_s
        self.beats: dict = {}
        self.seen = None                  # (valid, 시각)

    def beat(self, source: str, now: float) -> None:
        self.beats[source] = now

    def human(self, valid: bool, now: float) -> None:
        self.seen = (valid, now)

    def faults(self, now: float) -> list:
        out = [f"{name} 생존 신호 끊김" for s, name in self.SOURCES.items()
               if (self.people or s != "gaze") and (s not in self.beats or now - self.beats[s] > self.lost_s)]
        if self.people and (self.seen is None or not self.seen[0] or now - self.seen[1] > self.stale_s):
            out.append("사람 감시 끊김")
        return out


def precheck(object_id: str, label: str, destination: str, objects: dict, frame: str, cfg: dict,
             start=None) -> tuple:
    """objects: id -> (label, (x, y, z)). start는 팔의 지금 위치. 필요한 설정값이 없으면 거부한다."""
    place = (cfg.get("places") or {}).get(destination)
    motion = cfg.get("motion") or {}
    if place is None or motion.get("travel_z") is None or motion.get("approach_dz") is None:
        return False, "설정값이 없어요"
    if frame != cfg["frames"]["base"]:
        return False, f"좌표 기준이 달라요: {frame}"
    if object_id not in objects:
        return False, "물체가 보이지 않아요"
    seen_label, position = objects[object_id]
    if seen_label != label:
        return False, "물체와 이름이 달라요"
    route = [] if start is None else [tuple(start)]
    for points in path.waypoints(position, place, motion).values():
        route += points
    return path.check_path(route, cfg)
