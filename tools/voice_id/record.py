#!/usr/bin/env python3
"""목소리 비교 시험에 쓸 소리를 녹음해 파일로 저장한다. 로봇을 움직이지 않는다.

  env -u PYTHONPATH venvs/bedside/bin/python tools/voice_id/record.py --devices                            # 마이크 번호 보기
  env -u PYTHONPATH venvs/bedside/bin/python tools/voice_id/record.py --name 선우 --others 성진 승우
  env -u PYTHONPATH venvs/bedside/bin/python tools/voice_id/record.py --name 선우 --others 성진 --mic 헤드셋 --device 5

--name: 알아들어야 할 사람. --others: 걸러야 할 사람. --mic: 마이크 이름표 (마이크끼리 비교할 때).
저장: data/voice_rec/날짜_시각_마이크/ (wav와 목록 clips.csv). git에 올라가지 않는다. 한 개마다 바로 저장하므로 중간에 Ctrl+C로 끝내도 남는다.
말 구간을 자르지 않고 정해진 시간을 통째로 저장한다 (시끄러운 소리도 비교에 필요하다).
"""
from __future__ import annotations

import argparse
import csv
import os
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SR = 16000
ENROLL = ["오늘은 날씨가 참 좋아서 창문을 열고 싶어요", "귀요미 물 한 잔만 가져다 주세요",
          "저기 탁자 위에 있는 휴지를 건네 주세요", "충전기가 필요한데 가까이 옮겨 줄래요",
          "점심을 먹고 나니까 조금 졸리네요"]
COMMANDS = ["물 줘", "휴지 줘", "충전기 갖다 줘", "응", "멈춰"]
CHAT = "어제 친구를 만나서 밥을 먹고 영화를 보고 늦게 집에 들어왔어요"
FIELDS = ["file", "condition", "speaker", "text", "background", "seconds", "rms", "peak"]


def plan(name: str, others: list[str]) -> list[dict]:
    """녹음할 차례. speaker가 비면 아무도 말하지 않는 소리."""
    def clip(condition, speaker, text, seconds, background=""):
        return {"condition": condition, "speaker": speaker, "text": text, "seconds": seconds, "background": background}

    out = [clip("등록", who, t, 6.0) for who in [name, *others] for t in ENROLL]
    for condition in ("조용", "소음"):
        out.append(clip(condition, "", "", 5.0))
        out += [clip(condition, who, t, 4.0) for who in [name, *others] for t in COMMANDS]
    out += [clip("겹침", name, t, 5.0, who) for who in others for t in COMMANDS]
    return out


def ask_text(c: dict) -> str:
    if not c["speaker"]:
        return f"[아무도 말하지 않기] {c['seconds']:.0f}초"
    line = f"[{c['speaker']}] {c['text']}"
    return line + (f"\n    동시에 [{c['background']}] {CHAT}" if c["background"] else "")


def save_wav(path: Path, audio: np.ndarray) -> None:
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f, wave.open(f, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def run(clips: list[dict], folder: Path, record, ask=input) -> int:
    """차례대로 녹음해 바로 저장한다. 저장한 개수를 돌려준다."""
    folder.mkdir(parents=True, mode=0o700)
    before, done = None, 0
    with open(folder / "clips.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, FIELDS)
        table.writeheader()
        for i, c in enumerate(clips, 1):
            if c["condition"] != before:
                before = c["condition"]
                print(f"\n=== {before} ===" + {"소음": " TV나 음악, 주변 대화를 켜 두세요", "겹침": " 두 사람이 동시에 말합니다"}.get(before, " 주변을 조용히 해 주세요"))
            while True:
                ask(f"\n({i}/{len(clips)}) Enter를 누르고 바로 말하세요\n    {ask_text(c)}\n")
                audio = record(c["seconds"])
                rms, peak = float(np.sqrt(np.mean(audio ** 2))), float(np.abs(audio).max())
                note = "  소리가 거의 없어요. 마이크를 확인하세요" if peak < 0.001 else "  소리가 너무 커서 깨졌어요" if peak >= 0.99 else ""
                print(f"    크기 {rms:.4f}, 최대 {peak:.3f}{note}")
                if ask("    Enter: 다음, r: 다시  ").strip().lower() != "r":
                    break
            file = f"{i:03d}.wav"
            save_wav(folder / file, audio)
            table.writerow({**c, "file": file, "rms": round(rms, 5), "peak": round(peak, 4)})
            f.flush()
            done += 1
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name")
    ap.add_argument("--others", nargs="*", default=[])
    ap.add_argument("--mic", default="웹캠", help="마이크 이름표")
    ap.add_argument("--device", type=int, help="마이크 번호 (기본: 이 PC의 기본 마이크)")
    ap.add_argument("--devices", action="store_true", help="마이크 번호만 보고 끝낸다")
    args = ap.parse_args()
    import sounddevice as sd
    if args.devices:
        print(sd.query_devices())
        return
    if not args.name:
        ap.error("--name이 필요합니다")
    if "/" in args.mic:
        ap.error("--mic에는 /를 쓸 수 없습니다")

    def record(seconds: float) -> np.ndarray:
        audio = sd.rec(round(seconds * SR), samplerate=SR, channels=1, dtype="float32", device=args.device)
        sd.wait()
        return audio[:, 0]

    print(f"마이크: {sd.query_devices(args.device, 'input')['name']}")
    folder = ROOT / "data/voice_rec" / f"{datetime.now():%Y%m%d_%H%M%S}_{args.mic}"
    clips = plan(args.name, args.others)
    try:
        run(clips, folder, record)
    except KeyboardInterrupt:
        print("\n중간에 끝냈어요")
    print(f"\n저장한 곳: {folder}")


if __name__ == "__main__":
    main()
