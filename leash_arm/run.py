"""터미널 실행.

  python -m leash_arm.run --mock                     # 텍스트로 명령 입력 (q로 종료)
  python -m leash_arm.run --mock --scenario D2       # 데모 시나리오 하나
  python -m leash_arm.run --mock --scenario all      # D1~D7 전부, 실패가 있으면 종료 코드 1
  python -m leash_arm.run --selftest                 # 데모 전 자가 점검 (로봇을 움직이지 않음)
  python -m leash_arm.run --replay logs/episodes.jsonl   # 지난 기록을 대시보드에 재생 (→ logs_replay/)
"""
from __future__ import annotations

import argparse
import sys

from .config import load_config
from .logger import EpisodeLogger
from .pipeline import Pipeline
from .scenarios import SCENARIOS, run_scenario
from .signals import guarded


def _print_episode(ep, verbose: bool) -> None:
    print(f"  ▶ 판정: {ep.decision.value}   ({ep.latency.get('total_s', 0):.2f}초)")
    print(f"  🔊 {ep.message}")
    for g in ep.gates:
        print(f"     [{g['gate']}] {g['decision']} 위험 {g['risk']:.2f} — {'; '.join(g['reasons'])[:120]}")
    if verbose:
        for e in ep.events:
            if e["kind"] != "move":
                print(f"     t={e['t']:.1f}s {e['kind']:8s} {e['msg']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="거부할 줄 아는 로봇팔")
    ap.add_argument("--mock", action="store_true", help="하드웨어 없이 모의 모드로")
    ap.add_argument("--scenario", help="D1~D7 또는 all")
    ap.add_argument("--config", help="설정 파일 경로")
    ap.add_argument("--log-dir", help="로그 폴더 (기본: config.logging.dir)")
    ap.add_argument("-q", "--quiet", action="store_true", help="실행 사건 목록 숨기기")
    ap.add_argument("--selftest", action="store_true", help="자가 점검만 하고 끝냄")
    ap.add_argument("--patient", action="store_true", help="환자 상태 카드로 판단 (config/patient.yaml)")
    ap.add_argument("--replay", metavar="EPISODES", help="기록 재생만 하고 끝냄")
    a = ap.parse_args(argv)
    if a.selftest:
        from . import selftest
        return selftest.main((["--mock"] if a.mock else []) + (["--config", a.config] if a.config else [])
                             + (["--log-dir", a.log_dir] if a.log_dir else []))
    if a.replay:
        from . import replay
        return replay.main([a.replay] + (["--config", a.config] if a.config else []))

    cfg = load_config(a.config)
    if a.mock:
        cfg["mode"] = "mock"
    logger = EpisodeLogger(cfg, a.log_dir)

    if a.scenario:
        if cfg["mode"] != "mock":
            print("시나리오 재생은 --mock에서만 됩니다 (실제 로봇은 사람이 직접 명령)")
            return 2
        ids = list(SCENARIOS) if a.scenario.lower() == "all" else [a.scenario.upper()]
        n_fail = 0
        for sid in ids:
            sc = SCENARIOS[sid]
            print(f"\n━━ {sid}. {sc.title}")
            ok, eps, fails, _ = run_scenario(sid, cfg, logger=logger)
            for text, ep in zip(sc.inputs, eps, strict=True):
                print(f"  🗣 \"{text}\"")
                _print_episode(ep, not a.quiet)
            print(f"  {'✅ 통과' if ok else '❌ 실패'}" + ("" if ok else ": " + "; ".join(fails)))
            n_fail += not ok
        print(f"\n결과: {len(ids) - n_fail}/{len(ids)} 통과   로그: {logger.episodes_path}")
        return 1 if n_fail else 0

    guard, layout = None, None
    if a.patient:
        from .patient import PatientGuard, load_patient_config
        cfg = PatientGuard.with_trays(cfg)
        layout = load_patient_config()["mock_layout"]
        guard = PatientGuard(cfg, on_call=lambda c: print(f"  🚨 간호사 호출{' (긴급)' if c['urgent'] else ''}: {c['reason']}"))
    else:
        print("⚠ 환자 판단이 꺼져 있습니다. 환자 장면에는 --patient를 붙이세요.")
    if cfg["mode"] == "mock":
        p = Pipeline.mock(cfg, layout, logger=logger, say=lambda s: None, patient=guard)
    else:
        p = Pipeline(cfg, logger=logger, say=lambda s: None, patient=guard)
    print("명령을 입력하세요 (q: 종료)")
    while True:
        try:
            text = input("🗣 ").strip()
        except EOFError:
            break
        if text in ("q", "quit", "exit", "종료"):
            break
        if text:
            _print_episode(p.handle(text), not a.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(guarded(main))
