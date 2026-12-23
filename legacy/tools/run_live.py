"""음성 + 대시보드로 실행.
  python tools/run_live.py --mock                       # 텍스트 입력, 모의 로봇, 지도 그림
  python tools/run_live.py --mock --scenario all        # D1~D7을 대시보드에 보여 주며 재생
  python tools/run_live.py --voice                      # 실제 로봇 + 말로 명령 (Enter로 녹음 시작/끝)
  python tools/run_live.py --config config/config_fallback.yaml   # 대체 모드 (python -m leash_arm.fallback)
  (다른 터미널) streamlit run dashboard/app.py -- --log-dir logs
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leash_arm.action_judge import install_default as install_judge  # noqa: E402
from leash_arm.config import load_config  # noqa: E402
from leash_arm.dash import load_dash_config  # noqa: E402
from leash_arm.liquid import install_default as install_liquid  # noqa: E402
from leash_arm.live import install_live_view  # noqa: E402
from leash_arm.logger import EpisodeLogger  # noqa: E402
from leash_arm.pipeline import Pipeline  # noqa: E402
from leash_arm.scenarios import SCENARIOS  # noqa: E402
from leash_arm.voice import PrintTTS, Speaker, load_voice_config  # noqa: E402


def build(cfg, log_dir, speaker, mock, setup=None):
    logger = EpisodeLogger(cfg, log_dir)
    p = Pipeline.mock(cfg, logger=logger, say=speaker) if mock else Pipeline(cfg, logger=logger, say=speaker)
    if setup is not None and getattr(p, "world", None) is not None:
        setup(p.world, cfg)
    install_liquid(p)                       # config/liquid.yaml이 켜져 있으면 컵의 물 상태를 실시간으로 본다
    install_judge(p)                        # config/action_judge.yaml이 켜져 있으면 2단 게이트에 LLM 의미 판정
    install_live_view(p, os.path.join(logger.dir, "topdown.png"), load_dash_config())
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--voice", action="store_true", help="마이크로 명령 (faster-whisper)")
    ap.add_argument("--no-tts", action="store_true", help="말하지 않고 화면에만")
    ap.add_argument("--scenario", help="D1~D7 또는 all (모의에서만)")
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--config", help="설정 파일 (대체 모드: config/config_fallback.yaml)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.mock:
        cfg["mode"] = "mock"
    vcfg = load_voice_config()
    speaker = Speaker(vcfg, engines=[PrintTTS()] if a.no_tts else None, log=print)
    if a.scenario:
        if cfg["mode"] != "mock":
            print("시나리오 재생은 --mock에서만")
            return 2
        ids = list(SCENARIOS) if a.scenario.lower() == "all" else [a.scenario.upper()]
        fails = 0
        for sid in ids:
            sc = SCENARIOS[sid]
            print(f"━━ {sid}. {sc.title}")
            p = build(cfg, a.log_dir, speaker, True, sc.setup)
            for text, exp in zip(sc.inputs, sc.expect, strict=True):
                ep = p.handle(text)
                ok = ep.decision == exp and ep.success is not False
                fails += not ok
                print(f"  🗣 {text} → {ep.decision.value} {'✅' if ok else '❌'}")
        return 1 if fails else 0
    p = build(cfg, a.log_dir, speaker, cfg["mode"] == "mock")
    stt = None
    if a.voice:
        from leash_arm.voice import WhisperSTT
        stt = WhisperSTT(vcfg)
    print("명령 (q: 종료)" + (" — Enter를 누르고 말한 뒤 다시 Enter" if stt else ""))
    while True:
        if stt:
            if input("🎤 Enter로 녹음 시작 (q+Enter 종료) ").strip() == "q":
                break
            while speaker.speaking:
                pass
            text = stt.transcribe(stt.record())
            print(f"🗣 {text or '(못 들음)'}")
        else:
            try:
                text = input("🗣 ").strip()
            except EOFError:
                break
            if text == "q":
                break
        p.handle(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
