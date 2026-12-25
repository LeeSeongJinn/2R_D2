# 취소 되돌리기 구현 계획
**Goal:** 전달 중 취소하면 물건을 원래 자리에 놓고 출발 위치로 돌아간다.
**Spec:** docs/superpowers/specs/2026-12-25-cancel-return-design.md
**실행:** 이 세션에서 직접 (사용자 승인). 하위 에이전트 없음.

## Task 1: robot (robot_node.py, test_robot_node.py)
- `_on_cancel`: phase가 "놓기"·"되돌리기"·"복귀"면 REJECT. 아니면 `cancelled=True`, halt.
- `_deliver`: 취소로 끊기면 `_return(handle, start, origin)`. 단계 이름: 쥠 → "되돌리기", "놓기", "복귀" / 안 쥠 → "복귀".
- 테스트: 접근 중 취소, 이동 중 취소(쥠 해제·출발 위치), 놓기 중 취소 거부, 두 번 취소, 되돌리는 중 정지(쥠 유지), 되돌리는 길에 손(쥠 유지·정지).

## Task 2: 대화 (fsm.py, manager_node.py, test_fsm.py)
- `Dialog.on_robot_phase(phase, holding)`; 취소 응답을 단계에 맞춤; 취소 결과는 "cancelled"; 취소 뒤 되돌리기 실패는 간호사 호출.

## Review Focus
되돌리는 중 정지 / 놓기 직전 취소 / 연속 "취소" / 되돌리는 길의 사람 / 취소 뒤 다음 요청이 받아들여지는지.
