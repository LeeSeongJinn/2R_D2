#!/usr/bin/env python3
"""섞인 소리에서 내 목소리만 뽑아내면 나아지는지 마이크로 잰다. 로봇을 움직이지 않는다. 녹음은 저장하지 않는다.

  env -u PYTHONPATH /home/rokey/project/2R_D2/venvs/bedside/bin/python tools/voice_id/extract_check.py            # 나만
  env -u PYTHONPATH /home/rokey/project/2R_D2/venvs/bedside/bin/python tools/voice_id/extract_check.py --friend   # 친구 말이 걸러지는지도

먼저 enroll.py로 등록해 둔다. 처음 두 문장은 TV를 끄고, 그다음부터 TV를 켜고 말한다.
모델: models/tse/model.onnx (WeSep BSRNN 비공식 ONNX 변환. 가중치 라이선스 미확인, 이 PC 시험용)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime

import numpy as np

from check import COMMANDS, ENROLL, ROOT, Mic, take

sys.path.insert(0, str(ROOT / "ros2_ws/src/bedside_core"))

from bedside_voice.voice_id import load_voice_id, speech_only
from bedside_voice.stt import WhisperSTT
from bedside_voice.vad import SR, SileroVAD

SAY = [c for c in COMMANDS if len(c) > 1] + ["멈춰", "아파"]     # "응"·"어"는 글자 비교가 어려워 뺀다


def compact(text: str) -> str:
    return "".join(c for c in text if c.isalnum())


class Extractor:
    def __init__(self, path, reference: np.ndarray):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.reference = reference[None].astype(np.float32)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {"mixture": audio[None].astype(np.float32), "reference": self.reference})[0][0]
        return np.clip(out, -1, 1)


def main() -> None:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--friend", action="store_true")
    args = ap.parse_args()
    with open(ROOT / "ros2_ws/src/bedside_voice/config/voice.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    speaker_cfg = {**cfg["voice_id"], "model": str(ROOT / cfg["voice_id"]["model"]),
                   "voiceprint": str(ROOT / cfg["voice_id"]["voiceprint"])}
    speaker = load_voice_id(speaker_cfg)
    if speaker is None:
        raise SystemExit("먼저 tools/voice_id/enroll.py로 등록해 주세요")
    vad = SileroVAD()
    stt = WhisperSTT(cfg["stt"])
    mic = Mic(vad, cfg["vad"])
    rows = []
    with mic.stream:
        print("=== TV를 끄고 두 문장 (뽑아낼 때 쓰는 내 목소리) ===")
        parts = []
        for say in ENROLL[:2]:
            cut, seconds = take(mic, vad, "나", say)
            if seconds:
                parts.append(cut)
        reference = np.concatenate(parts)[:10 * SR] if parts else np.zeros(0, np.float32)
        if len(reference) < 3 * SR:
            raise SystemExit("목소리가 3초보다 짧게 녹음됐어요. 다시 실행해 주세요")
        extract = Extractor(ROOT / "models/tse/model.onnx", reference)

        input("\n이제 TV를 켜고 Enter를 누르세요 ")
        for who in ["나", *(["친구"] if args.friend else [])]:
            for say in SAY:
                cut, seconds = take(mic, vad, who, say, check_length=False)
                if not seconds:
                    continue
                started = time.monotonic()
                extracted = extract(cut)
                took = time.monotonic() - started
                for kind, audio in (("원본", cut), ("추출", extracted)):
                    text = stt(audio)[0]
                    vad.reset()
                    score = speaker.check(audio, False)[1] if speech_only(audio, vad)[1] else None
                    rows.append({"who": who, "phrase": say, "kind": kind, "text": text,
                                 "correct": compact(say) in compact(text), "score": score,
                                 "seconds": round(len(cut) / SR, 1), "extract_s": round(took, 2)})
                    print(f"    {kind}: '{text}' 점수 {score}")

    if not rows:
        raise SystemExit("잰 것이 없습니다")
    bar = cfg["voice_id"]["min_score"]
    print(f"\n######## 결과 (글자 맞음 / 목소리 통과 {bar} 이상)")
    for who in dict.fromkeys(r["who"] for r in rows):
        for kind in ("원본", "추출"):
            here = [r for r in rows if r["who"] == who and r["kind"] == kind]
            print(f"  {who} {kind}: 글자 {sum(r['correct'] for r in here)}/{len(here)}, "
                  f"통과 {sum(r['score'] is not None and r['score'] >= bar for r in here)}/{len(here)}")
    print(f"  추출 시간 중앙값 {np.median([r['extract_s'] for r in rows]):.2f}초")
    out = ROOT / "logs" / f"extract_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"점수표: {out}")


if __name__ == "__main__":
    main()
