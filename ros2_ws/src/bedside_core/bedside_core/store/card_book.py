"""환자 카드 파일(YAML) 고치기. 간호사 화면(backend)만 부른다. 읽는 쪽은 file_store.FileStore.

빈 값(None)은 "입력 안 됨"이고 safety/patient.py가 거부한다. 기본값을 채워 주지 않는다.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path

import yaml

FIELDS = ("patient", "npo", "swallow", "head_up", "fluid_limit_ml", "allergies")
NAMES = {"patient": "환자(가명)", "npo": "금식", "swallow": "삼킴", "head_up": "상체 세움", "fluid_limit_ml": "수분 한도", "allergies": "알레르기"}


def problem(form: dict) -> str:
    """잘못 적은 값이 있으면 그 이유. 비워 둔 것(None)은 받는다."""
    if set(form) != set(FIELDS):
        return "카드 항목이 달라요"
    if not isinstance(form["patient"], str) or not form["patient"].strip():
        return "환자(가명)를 적어 주세요"
    for k in ("npo", "head_up"):
        if form[k] not in (True, False, None) or isinstance(form[k], (int, float)) and not isinstance(form[k], bool):
            return f"{NAMES[k]} 값이 잘못됐어요"
    if form["swallow"] not in ("normal", "impaired", None):
        return "삼킴 값이 잘못됐어요"
    v = form["fluid_limit_ml"]
    if v not in ("unlimited", None) and (isinstance(v, (bool, str)) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 10000):
        return "수분 한도는 0~10000 사이의 숫자예요"
    a = form["allergies"]
    if a is not None and (not isinstance(a, list) or not all(isinstance(x, str) and x.strip() for x in a)):
        return "알레르기 값이 잘못됐어요"
    return ""


class CardBook:
    def __init__(self, card_path, history_path, clock=datetime.now):
        self.card_path, self.history_path, self.clock = Path(card_path), Path(history_path), clock

    def read(self) -> dict:
        """화면에 보일 값. 카드가 없거나 깨졌으면 모두 빈 값이고 updated_at이 ""."""
        try:
            d = yaml.safe_load(self.card_path.read_text(encoding="utf-8"))
            return {**{k: d.get(k) for k in FIELDS}, "updated_at": str(d["updated_at"]), "updated_by": str(d.get("updated_by") or "")}
        except (OSError, yaml.YAMLError, AttributeError, KeyError, TypeError):
            return {**dict.fromkeys(FIELDS), "updated_at": "", "updated_by": ""}

    def save(self, form: dict, by: str, seen: str) -> str:
        """저장하면 "", 아니면 이유. seen: 화면이 읽었을 때의 updated_at. 그 사이 다른 사람이 고쳤으면 저장하지 않는다."""
        if not by.strip():
            return "고친 사람을 적어 주세요"
        why = problem(form)
        if why:
            return why
        old = self.read()
        if seen != old["updated_at"]:
            return "그 사이 다른 사람이 고쳤어요. 새로 읽은 값을 확인해 주세요"
        now = self.clock().replace(microsecond=0)
        if str(now) == old["updated_at"]:
            return "방금 저장했어요. 잠시 뒤에 다시 해 주세요"          # 같은 초의 두 저장을 구분하지 못한다
        changed = {k: [old[k], form[k]] for k in FIELDS if old[k] != form[k]}
        try:                                             # 이력을 먼저 쓴다. 누가 바꿨는지 모르는 카드가 생기지 않게
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            with self.history_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"t": str(now), "by": by.strip(), "changed": changed}, ensure_ascii=False) + "\n")
            self.card_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.card_path.with_suffix(".tmp")          # 읽는 쪽이 반쯤 쓴 카드를 보지 않게 바꿔 끼운다
            with tmp.open("w", encoding="utf-8") as f:
                yaml.safe_dump({**{k: form[k] for k in FIELDS}, "updated_at": now, "updated_by": by.strip()}, f, allow_unicode=True, sort_keys=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.card_path)
        except OSError as e:
            return f"저장하지 못했어요 ({e.strerror}). 이전 카드가 그대로 쓰입니다"
        return ""

    def history(self, n: int = 20) -> list:
        """최근 것부터."""
        try:
            lines = self.history_path.read_text(encoding="utf-8").splitlines()[-n:]
        except OSError:
            return []
        out = []
        for x in reversed(lines):
            try:
                out.append(json.loads(x))
            except ValueError:
                pass                                     # 쓰다가 꺼진 줄
        return out
