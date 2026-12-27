#!/usr/bin/env python3
"""목소리를 등록한다. 여러 명을 이름별로 등록할 수 있고, 등록한 사람이면 누구든 명령할 수 있다. 로봇을 움직이지 않는다. 녹음은 저장하지 않고 숫자 견본만 저장한다.

  env -u PYTHONPATH venvs/speaker/bin/python tools/voice_id/enroll.py --name 홍길동      # 추가 (같은 이름이면 그 사람만 다시)
  env -u PYTHONPATH venvs/speaker/bin/python tools/voice_id/enroll.py --list             # 등록한 이름 보기
  env -u PYTHONPATH venvs/speaker/bin/python tools/voice_id/enroll.py --delete --name 홍길동
  env -u PYTHONPATH venvs/speaker/bin/python tools/voice_id/enroll.py --delete           # 모두 지우기

저장 위치와 모델은 voice.yaml의 speaker (저장소 최상위 기준).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from check import COMMANDS, ENROLL, ROOT, Mic, take

from bedside_voice.voice_id import Embedder, people, remove_person, save_person, voiceprint
from bedside_voice.vad import SileroVAD


def main() -> None:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="등록하거나 지울 사람 (기본: 나)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--delete", action="store_true")
    args = ap.parse_args()
    with open(ROOT / "ros2_ws/src/bedside_voice/config/voice.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model, target = ROOT / cfg["voice_id"]["model"], ROOT / cfg["voice_id"]["voiceprint"]
    if args.list:
        print(f"등록한 사람: {', '.join(people(target)) or '없음'}")
        return
    if args.delete:
        if args.name:
            print(f"{args.name}: {'지웠어요' if remove_person(target, args.name) else '등록되어 있지 않아요'}")
        else:
            target.unlink(missing_ok=True)
            print(f"모두 지웠어요: {target}")
        return
    name = args.name or "나"

    vad = SileroVAD()
    embed = Embedder(model)
    mic = Mic(vad, cfg["vad"])
    groups = (ENROLL, COMMANDS)             # 긴 문장과 짧은 명령을 따로 평균 낸다
    got = [[] for _ in groups]
    with mic.stream:
        for says, embeddings in zip(groups, got):
            for say in says:
                cut, seconds = take(mic, vad, name, say)
                embedding = embed(cut) if seconds else None
                if embedding is not None:
                    embeddings.append(embedding)
    done, total = sum(map(len, got)), sum(map(len, groups))
    if done < total:
        raise SystemExit(f"{total}개 중 {done}개만 녹음됐어요. 저장하지 않았습니다. 다시 실행해 주세요")
    save_person(target, name, [voiceprint(g) for g in got], model.name)
    print(f"\n{name} 등록했어요. 등록한 사람: {', '.join(people(target))}")


if __name__ == "__main__":
    main()
