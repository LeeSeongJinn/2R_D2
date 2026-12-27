#!/usr/bin/env python3
"""목소리로 사람을 구별할 수 있는지 마이크로 재 본다. 로봇을 움직이지 않는다. 소리와 목소리 특징값은 저장하지 않는다.

  env -u PYTHONPATH venvs/speaker/bin/python tools/voice_id/check.py --enroll 홍길동 --others 김철수
  env -u PYTHONPATH venvs/speaker/bin/python tools/voice_id/check.py --enroll 홍길동 --others 김철수 --robot      # 로봇 목소리도 잰다

--enroll: 목소리를 등록할 사람. --others: 등록하지 않고 시험만 하는 사람. 파일에는 점수표(CSV)만 남는다.
"""
from __future__ import annotations

import argparse
import csv
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ros2_ws/src/bedside_voice"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bedside_voice.voice_id import Embedder  # noqa: E402
from bedside_voice.vad import CHUNK, SR, Endpointer, SileroVAD  # noqa: E402
from scoring import rank, score, speech_only, summarize, too_long, voiceprint  # noqa: E402

ENROLL = ["오늘은 날씨가 참 좋아서 창문을 열고 싶어요", "귀요미 물 한 잔만 가져다 주세요",
          "저기 탁자 위에 있는 휴지를 건네 주세요", "충전기가 필요한데 가까이 옮겨 줄래요",
          "점심을 먹고 나니까 조금 졸리네요"]
COMMANDS = ["물 줘", "휴지 달라고", "저거 줘", "응", "어", "아니", "귀요미", "귀요미 충전기 갖다 줘"]
ROBOT = ["물 드릴까요?", "네, 말씀하세요", "드릴지 말지 말씀해 주세요", "가져다 드릴게요"]
ROBOT_NAME = "로봇"
TTS_VOICES = {"합성남1": "ko-KR-InJoonNeural", "합성남2": "ko-KR-HyunsuMultilingualNeural",      # 다른 사람 대신 스피커로 트는 남성 목소리
              "합성남3": "en-US-AndrewMultilingualNeural", "합성남4": "en-US-BrianMultilingualNeural"}


class Mic:
    def __init__(self, vad: SileroVAD, cfg: dict):
        import sounddevice as sd
        self.vad, self.cfg = vad, {**cfg, "min_speech_s": 0.1}      # "어"처럼 짧은 말도 잰다
        self.chunks: queue.Queue = queue.Queue()
        self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=CHUNK,
                                     callback=lambda d, *_: self.chunks.put(d[:, 0].copy()))

    def record(self, wait_s: float = 12.0, play=None):
        """말 한마디. 없으면 None. play: 녹음하는 동안 함께 틀 소리."""
        self.vad.reset()
        end = Endpointer(self.vad, self.cfg)
        while not self.chunks.empty():
            self.chunks.get()
        player = threading.Thread(target=play) if play else None
        if player:
            player.start()
        until = time.monotonic() + wait_s
        audio = None
        while audio is None and time.monotonic() < until:
            try:
                audio = end.feed(self.chunks.get(timeout=1.0))
            except queue.Empty:
                continue
        if player:
            player.join()
        return audio


def take(mic: Mic, vad: SileroVAD, who: str, say: str, play=None, check_length: bool = True, ask: bool = True):
    """한 마디를 받아 (말 부분, 길이). 안 잡히거나 다른 소리가 섞이면 다시 받는다."""
    for _ in range(3):
        if ask:
            input(f"\n[{who}] Enter를 누르고 말하세요:  {say}")
        else:
            print(f"\n[{who}] 트는 중:  {say}")
        audio = mic.record(play=play)
        if audio is not None:
            vad.reset()
            cut, seconds = speech_only(audio, vad)
            if seconds and check_length and too_long(say, seconds):
                print(f"    {seconds:.1f}초는 너무 길어요. 주변 소리가 섞인 것 같으니 조용할 때 다시 해 주세요")
                continue
            if seconds:
                print(f"    들었어요 ({seconds:.1f}초)")
                return cut, seconds
        print("    말소리를 못 잡았어요")
    return None, 0.0


def main() -> None:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enroll", nargs="+", required=True)
    ap.add_argument("--others", nargs="*", default=[])
    ap.add_argument("--robot", action="store_true", help="안내 목소리를 스피커로 틀어 점수를 잰다 (인터넷 필요)")
    ap.add_argument("--tts-others", action="store_true", help="다른 사람 대신 합성 목소리를 스피커로 틀어 잰다 (인터넷 필요, 음소거를 풀고)")
    ap.add_argument("--repeat", type=int, default=2, help="명령마다 말하는 횟수")
    ap.add_argument("--models", nargs="*", type=Path, default=sorted((ROOT / "models/speaker").glob("*.onnx")))
    ap.add_argument("--out", type=Path, default=ROOT / "logs" / f"voice_id_{datetime.now():%Y%m%d_%H%M%S}.csv")
    args = ap.parse_args()
    if not args.models:
        raise SystemExit("models/speaker에 모델이 없습니다")

    with open(ROOT / "ros2_ws/src/bedside_voice/config/voice.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    vad = SileroVAD()
    embedders = [Embedder(p) for p in args.models]
    mic = Mic(vad, cfg["vad"])
    prints, rows = {}, []

    def test(speaker: str, phrase: str, cut, seconds: float, condition: str = "단독") -> None:
        shown = []
        for e in embedders:
            emb = e(cut)
            for target, both in prints[e.name].items():
                long_s = None if emb is None else score(both["long"], emb)
                cmd_s = None if emb is None else score(both["command"], emb)
                for way, s in (("긴말 등록", long_s), ("긴말+명령 등록", None if emb is None else max(long_s, cmd_s))):
                    rows.append({"condition": condition, "model": f"{e.name} / {way}", "target": target, "speaker": speaker,
                                 "phrase": phrase, "seconds": round(seconds, 2), "score": None if s is None else round(s, 3)})
                if e is embedders[0]:
                    shown.append(f"{target} {'불가' if long_s is None else round(long_s, 2)}")
        print(f"    점수: {', '.join(shown)}")

    with mic.stream:
        print("=== 등록 (긴 문장, 이어서 짧은 명령) ===")
        enrolled: dict = {e.name: {n: {"long": [], "command": []} for n in args.enroll} for e in embedders}
        for name in args.enroll:
            for kind, say in [("long", s) for s in ENROLL] + [("command", s) for s in COMMANDS]:
                cut, seconds = take(mic, vad, name, say)
                for e in embedders:
                    emb = e(cut) if seconds else None
                    if emb is not None:
                        enrolled[e.name][name][kind].append(emb)
        for e in embedders:
            if not all(both["long"] and both["command"] for both in enrolled[e.name].values()):
                raise SystemExit("등록이 안 된 말이 있습니다. 다시 실행해 주세요")
            prints[e.name] = {n: {k: voiceprint(v) for k, v in both.items()} for n, both in enrolled[e.name].items()}
        print("\n=== 시험 ===")
        for name in [*args.enroll, *args.others]:
            for say in COMMANDS * args.repeat:
                cut, seconds = take(mic, vad, name, say)
                if seconds:
                    test(name, say, cut, seconds)

        if args.tts_others:
            from bedside_voice import tts
            print("\n=== 합성 목소리 (말하지 말고 조용히) ===")
            for who, voice in TTS_VOICES.items():
                for say in COMMANDS:
                    play = lambda t=say, v=voice: tts.speak(t, {**cfg["tts"], "edge_voice": v})
                    cut, seconds = take(mic, vad, who, say, play=play, check_length=False, ask=False)
                    if seconds:
                        test(who, say, cut, seconds)

        if args.robot:
            from bedside_voice import tts
            print("\n=== 로봇 목소리 (말하지 말고 조용히) ===")
            alone = {}                  # 로봇 문장의 길이. 겹침 녹음이 로봇 소리를 담았는지 볼 때 쓴다
            for say in ROBOT:
                cut, seconds = take(mic, vad, ROBOT_NAME, f"(조용히) {say}", play=lambda t=say: tts.speak(t, cfg["tts"]), check_length=False)
                if seconds:
                    alone[say] = seconds
                    test(ROBOT_NAME, say, cut, seconds, "로봇 단독")
            print("\n=== 로봇이 말하는 동안 같이 말하기 ===")
            for name in args.enroll:
                for say in ROBOT:
                    for _ in range(3):
                        cut, seconds = take(mic, vad, name, f"'{say}' 소리가 들리기 시작하면 바로 '물 줘'",
                                            play=lambda t=say: tts.speak(t, cfg["tts"]), check_length=False)
                        if not seconds or seconds >= 0.8 * alone.get(say, 0.0):
                            break
                        print("    로봇 소리가 나기 전에 녹음이 끝났어요. 다시 할게요")
                        seconds = 0.0
                    if seconds:
                        test(name, say, cut, seconds, "로봇과 겹침")

    if not rows:
        raise SystemExit("잰 것이 없습니다")
    for condition in dict.fromkeys(r["condition"] for r in rows):
        print(f"\n######## {condition}")
        print("\n".join(summarize([r for r in rows if r["condition"] == condition])))
    alone = [r for r in rows if r["condition"] == "단독"]
    if rank(alone):
        print("\n######## 비교 (타인이 한 번도 통과 못 하는 기준에서, 본인 거부가 적은 순서)")
        for t in rank(alone):
            print(f"  거부 {t['rejected']:>2}/{t['own']}  기준 {t['bar']:.2f} 초과  차이 {t['gap']:.2f}  {t['model']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n점수표: {args.out}")


if __name__ == "__main__":
    main()
