#!/usr/bin/env python3
"""말할 때마다 등록한 사람별 점수를 보여 준다. 로봇을 움직이지 않고 아무것도 저장하지 않는다.

  env -u PYTHONPATH venvs/speaker/bin/python tools/voice_id/score.py
"""
from __future__ import annotations

import numpy as np

from check import ROOT, Mic, take

from bedside_voice.voice_id import Embedder, unit
from bedside_voice.vad import SileroVAD


def main() -> None:
    import yaml

    with open(ROOT / "ros2_ws/src/bedside_voice/config/voice.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    bar = cfg["voice_id"]["min_score"]
    with np.load(ROOT / cfg["voice_id"]["voiceprint"]) as saved:
        rows = list(zip((str(n) for n in saved["names"]), saved["prints"]))
    vad = SileroVAD()
    embed = Embedder(ROOT / cfg["voice_id"]["model"])
    mic = Mic(vad, cfg["vad"])
    print(f"등록한 사람: {', '.join(dict.fromkeys(n for n, _ in rows))} / 기준 {bar}. 끝내려면 Ctrl+C")
    try:
        with mic.stream:
            while True:
                cut, seconds = take(mic, vad, "시험", "아무 말 (예: 귀요미 물 줘)", check_length=False)
                embedding = embed(cut) if seconds else None
                if embedding is None:
                    continue
                best: dict = {}
                for name, print_ in rows:           # 사람마다 견본 중 가장 높은 점수 (음성 노드와 같은 방식)
                    s = float(np.dot(unit(print_), unit(embedding)))
                    best[name] = max(s, best.get(name, -1.0))
                for name, s in sorted(best.items(), key=lambda x: -x[1]):
                    print(f"    {name}: {s:.3f}  {'통과' if s >= bar else '거부'}")
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
