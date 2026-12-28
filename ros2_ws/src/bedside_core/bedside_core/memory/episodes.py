"""로봇이 한 일과, 하기 전의 테이블 (되돌리기용). ROS 없음, 길이 m, 각도 rad.

폴더 안에 두 가지를 남긴다. 사진과 환자 정보는 넣지 않는다.
  scenes/<id>.json   움직이기 전의 테이블: 물건마다 이름, 자리, 방향, 크기. rel을 주면 서로의 자리(relations)도
  episodes.jsonl     한 일 한 줄씩: 무엇을, 어디서, 어디로, 결과. 되돌린 것은 undo_of에 원래 일의 id
되돌릴 일은 이 기록에서 다시 계산하므로 프로그램을 껐다 켜도 이어진다.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

HANDED, RETURNED, ALREADY = "handed", "returned", "already"          # 건넴, 제자리에 돌려놓음, 이미 제자리였음
CUT = "table"                                                       # 저장한 테이블로 되돌림


class Episodes:
    def __init__(self, folder: Path, max_age_s: float, most: int, clock=time.time, rel=None):
        self.dir, self.max_age_s, self.most, self.clock = Path(folder), max_age_s, most, clock
        self.rel = rel                                                # 물건들 → [(a, 어디, b)] (scene/graph.py)
        self.open: dict = {}                                          # 시작했고 아직 안 끝난 일
        self.done = self._read()

    def _read(self) -> list:
        try:
            lines = (self.dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        out = []
        for line in lines:
            try:
                e = json.loads(line)
                e["id"], e["t"], e["result"]
                out.append(e)
            except (ValueError, KeyError, TypeError):
                continue                                              # 쓰다가 꺼져 잘린 줄
        return out

    def begin(self, item: str, label: str, name: str, start: dict, scene: list, undo_of: str = "") -> str:
        """움직이기 바로 전에 부른다. 테이블을 저장하고 id를 돌려준다. start: 물건의 지금 자리 (side_pick.Spot의 값)."""
        i = time.strftime("%Y%m%d_%H%M%S_", time.localtime(self.clock())) + uuid.uuid4().hex[:4]
        (self.dir / "scenes").mkdir(parents=True, exist_ok=True)
        e = {"id": i, "t": self.clock(), "item": item, "label": label, "name": name, "from": start, "scene": f"scenes/{i}.json", **({"undo_of": undo_of} if undo_of else {})}
        (self.dir / e["scene"]).write_text(json.dumps({"id": i, "t": e["t"], "objects": scene, **({"relations": self.rel(scene)} if self.rel else {})}, ensure_ascii=False, indent=1), encoding="utf-8")
        self.open[i] = e
        return i

    def end(self, i: str, result: str, to) -> None:
        """to: "patient" 또는 내려놓은 자리."""
        e = {**self.open.pop(i), "to": to, "result": result}
        with (self.dir / "episodes.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
        self.done.append(e)

    def cut(self) -> None:
        """저장한 테이블로 되돌렸다. 그 앞의 일은 더 되돌리지 않는다 (물건의 원래 자리가 달라졌다)."""
        e = {"id": uuid.uuid4().hex[:8], "t": self.clock(), "result": CUT}
        self.done.append(e)
        self.dir.mkdir(parents=True, exist_ok=True)
        with (self.dir / "episodes.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(e) + "\n")

    def scene(self, e: dict) -> list | None:
        """그 일을 하기 전에 저장한 테이블의 물건들. 읽을 수 없으면 None."""
        try:
            objects = json.loads((self.dir / e["scene"]).read_text(encoding="utf-8"))["objects"]
            return objects if isinstance(objects, list) and all(isinstance(o, dict) for o in objects) else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def stack(self) -> list:
        """되돌릴 수 있는 일들, 오래된 것부터. 이미 되돌린 것과 너무 오래된 것은 뺀다."""
        done = self.done[max((n + 1 for n, e in enumerate(self.done) if e["result"] == CUT), default=0):]
        back = {e["undo_of"] for e in self.done if e.get("undo_of") and e["result"] in (RETURNED, ALREADY)}
        young = self.clock() - self.max_age_s
        return [e for e in done if e["result"] == HANDED and not e.get("undo_of") and e["id"] not in back and e["t"] >= young][-self.most:]

    def last(self) -> dict | None:
        """다음에 "되돌려줘"라고 하면 되돌릴 일."""
        s = self.stack()
        return s[-1] if s else None
