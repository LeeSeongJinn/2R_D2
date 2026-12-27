#!/usr/bin/env python3
"""내 목소리를 등록한다. 로봇을 움직이지 않는다. 녹음은 저장하지 않고 숫자 견본만 저장한다.

  env -u PYTHONPATH venvs/speaker/bin/python tools/voice_id/enroll.py
  env -u PYTHONPATH venvs/speaker/bin/python tools/voice_id/enroll.py --delete     # 견본 지우기

저장 위치와 모델은 voice.yaml의 speaker (저장소 최상위 기준).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from check import COMMANDS, ENROLL, ROOT, Mic, take

from bedside_voice.voice_id import Embedder, save, voiceprint
from bedside_voice.vad import SileroVAD


def main() -> None:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delete", action="store_true")
    args = ap.parse_args()
    with open(ROOT / "ros2_ws/src/bedside_voice/config/voice.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model, target = ROOT / cfg["voice_id"]["model"], ROOT / cfg["voice_id"]["voiceprint"]
    if args.delete:
        target.unlink(missing_ok=True)
        print(f"지웠어요: {target}")
        return

    vad = SileroVAD()
    embed = Embedder(model)
    mic = Mic(vad, cfg["vad"])
    groups = (ENROLL, COMMANDS)             # 긴 문장과 짧은 명령을 따로 평균 낸다
    got = [[] for _ in groups]
    with mic.stream:
        for says, embeddings in zip(groups, got):
            for say in says:
                cut, seconds = take(mic, vad, "나", say)
                embedding = embed(cut) if seconds else None
                if embedding is not None:
                    embeddings.append(embedding)
    done, total = sum(map(len, got)), sum(map(len, groups))
    if done < total:
        raise SystemExit(f"{total}개 중 {done}개만 녹음됐어요. 저장하지 않았습니다. 다시 실행해 주세요")
    save(target, [voiceprint(g) for g in got], model.name)
    print(f"\n등록했어요: {target}")


if __name__ == "__main__":
    main()
