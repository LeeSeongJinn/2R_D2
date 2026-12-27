# Speaker-only Voice Commands Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (inline).

**Goal:** 등록한 한 사람의 말만 로봇 명령으로 받는다.
**Architecture:** `bedside_voice/speaker.py`가 견본과 점수를 맡고 `VoiceNode`는 `check(audio, short) -> (ok, score)`만 부른다. 등록은 `tools/voice_id/enroll.py`.
**Spec:** docs/superpowers/specs/2026-12-27-speaker-only-design.md

## Global Constraints
- 정지·긴급·도움·간호사 말은 화자 확인보다 먼저. min_score 0.4, short_min_score 0.25 (voice.yaml).
- 녹음 저장 금지. 견본만 data/voice_id/. 화자 확인 실패는 경고 후 지금처럼 동작.

## Review Focus
- 옆 사람의 "귀요미"만: 대답도 게이트도 열지 않는다.
- 확인 코드 예외: 듣기 스레드가 죽지 않는다.
- 견본을 다른 모델로 만든 경우: 끄고 경고.
- 로봇 말과 겹친 내 대답: 점수가 낮아질 수 있다 (실측 필요, 시험 불가).
- 질문 중이 아닌 짧은 말: 0.4를 적용.

### Task 1: speaker.py
**Files:** Create `bedside_voice/speaker.py`, `test/test_speaker.py`; `tools/voice_id/scoring.py`는 speech_only·unit·voiceprint를 여기서 가져온다.
**Produces:** `Speaker(embed, prob_factory, print_, min_score, short_min_score).check(audio, short)`, `save(path, print_, model)`, `load_speaker(cfg, warn) -> Speaker | None`
- [ ] 실패하는 시험: 본인/타인/짧은 기준/말 없음 거부, 견본 없음·모델 불일치는 None
- [ ] 구현, 통과

### Task 2: voice_node 연결
**Files:** Modify `voice_node.py`, `config/voice.yaml`, `test/test_voice_node.py`
**Produces:** `VoiceNode(..., detect=None, speaker=None)`
- [ ] 실패하는 시험: 타인 명령·호출어 버림, 타인 정지·긴급·간호사 통과, 질문 중 짧은 말은 short=True, 예외 때 통과
- [ ] 구현, 통과

### Task 3: enroll.py, 실행 확인
- [ ] `tools/voice_id/enroll.py` (check.py의 Mic·take·Embedder·ENROLL 재사용), 합성음으로 등록 → Speaker 확인
- [ ] bedside_voice 전체, tools/voice_id, handover 시험과 모의 데모
