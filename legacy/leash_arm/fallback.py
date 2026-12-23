"""대체 모드 설정 만들기 — 장애가 났을 때 config.yaml을 손대지 않고, 바꿀 수 있는 두 값만 바꾼 사본을 만든다.

  python -m leash_arm.fallback --llm              # 인터넷·LLM 장애 → 규칙 기반 모의 LLM
  python -m leash_arm.fallback --camera           # 카메라 장애 → 고정 배치 파일 (테이프 자리)
  python -m leash_arm.fallback --llm --camera     # 둘 다
  → config/config_fallback.yaml 생성. 실행할 때 --config config/config_fallback.yaml

바꿀 수 있는 값은 llm.provider와 perception.detector 둘뿐이다. 안전 설정은 이 도구로 절대 바뀌지 않는다
(만든 뒤 원본과 비교해서 다른 곳이 하나라도 다르면 저장하지 않는다).
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import yaml

from .config import ROOT, ConfigError, load_config, resolve, validate_config

ALLOWED = {("llm", "provider"), ("perception", "detector")}
OUT_DEFAULT = "config/config_fallback.yaml"


def make_fallback(cfg: dict, llm: bool = False, camera: bool = False) -> dict:
    if not (llm or camera):
        raise ValueError("--llm 또는 --camera 중 하나 이상을 고르세요")
    out = copy.deepcopy(cfg)
    if llm:
        out["llm"]["provider"] = "mock"
    if camera:
        p = Path(resolve(cfg, cfg["perception"]["static_layout_file"]))
        if not p.exists():
            raise FileNotFoundError(f"고정 배치 파일이 없습니다: {p} (tools/record_layout.py로 먼저 만드세요)")
        out["perception"]["detector"] = "static"
    return out


def changed_paths(a, b, prefix=()) -> list:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in set(a) | set(b):
            out += changed_paths(a.get(k), b.get(k), (*prefix, k))
        return out
    return [prefix] if a != b else []


def write_fallback(base: dict, fb: dict, out_path: str) -> Path:
    diff = [p for p in changed_paths(fb, base) if p != ("_root",)]
    bad = [".".join(map(str, p)) for p in diff if p not in ALLOWED]
    if bad:
        raise RuntimeError(f"허용되지 않은 값이 바뀌었습니다 (저장 안 함): {bad}")
    validate_config(fb)
    data = {k: v for k, v in fb.items() if k != "_root"}
    p = Path(out_path)
    if not p.is_absolute():
        p = Path(base.get("_root", ROOT)) / p
    head = ("# 대체 모드 설정 — leash_arm.fallback이 자동 생성. 직접 고치지 마세요.\n"
            f"# 원본과 다른 값: {', '.join('.'.join(x) for x in sorted(diff)) or '없음'}\n")
    p.write_text(head + yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="대체 모드 설정 만들기 (안전 설정은 못 바꿈)")
    ap.add_argument("--llm", action="store_true", help="LLM → 규칙 기반 모의")
    ap.add_argument("--camera", action="store_true", help="카메라 → 고정 배치 파일")
    ap.add_argument("--config", help="원본 설정 (기본 config/config.yaml)")
    ap.add_argument("--out", default=OUT_DEFAULT)
    a = ap.parse_args(argv)
    try:
        base = load_config(a.config)
        fb = make_fallback(base, llm=a.llm, camera=a.camera)
        p = write_fallback(base, fb, a.out)
    except (ValueError, FileNotFoundError, RuntimeError, ConfigError) as e:
        print(f"❌ {e}")
        return 2
    # 저장한 파일을 다시 읽어 원본과 비교 (yaml 왕복에서 값이 변하지 않았는지)
    again = load_config(str(p))
    diff = [x for x in changed_paths(again, fb) if x != ("_root",)]
    if diff:
        p.unlink()
        print(f"❌ 저장한 파일이 원본과 다르게 읽힙니다: {diff} — 삭제했습니다")
        return 2
    rel = p.relative_to(base["_root"]) if str(p).startswith(base["_root"]) else p
    print(f"✅ {rel} 생성 (LLM: {fb['llm']['provider']}, 인식: {fb['perception']['detector']})")
    print(f"   실행: python -m leash_arm.run --config {rel}")
    print(f"         python tools/run_live.py --config {rel}   (patches/s9_run_flags.patch 적용 후)")
    if a.camera:
        print("   ⚠ 물체를 테이프 표시 자리에 정확히 두세요.")
        print("   ⚠ 손을 볼 수 없습니다: D2(건네기)·D6(손 넣기)는 하지 않습니다. 로봇이 움직일 때 작업 공간에 손을 넣지 마세요.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
