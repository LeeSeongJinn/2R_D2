# 통합 프로그램 --mix: 일마다 전에 배운 모델
- 작업자: Kim Seon Woo (AI: Claude Code)
- 브랜치 / 시작 커밋: mix-models / 0ef88e1
- 환경: 로봇 PC, 로봇 없음
- 목표: 휴지는 ACT, 컵은 컵만 배운 SmolVLA, 붓기는 SmolVLA로 (사용자 요청)

## 기록

### 09:17 [변경] --mix 추가 (기본은 전과 같음)
- act.yaml mix: tissue-act v1(8791), cup-smolvla v1(8793), cup-pour-smolvla v1(8792). start.sh가 셋을 켜고 run.py에 --mix를 넘긴다. policy_server.py가 ACT도 켠다
- 붓기를 v1로 한 이유: 실물 붓기 5회 성공(12-29)이 모두 v1과 잰 자리로 맞추는 방식(--measured와 같은 방식)이었다. v3는 병 집기 0회 성공
- 사진은 바꾸지 않는다 (see.hide false, 사용자 결정). 셋 다 물건을 하나씩 놓고 배워서 여럿이 보이면 엉뚱한 쪽으로 갈 수 있다

### 09:18 [실패] 공유 폴더에서 고치다 다른 세션의 병합과 겹침
- 원인: git status를 '^ M'으로만 걸러 병합 중(UU)인 것을 못 봄
- 조치: 내 수정만 worktree leash_arm_mix로 옮김. 그쪽 병합에 섞이지 않은 것을 상대 세션이 확인

### 09:22 [변경] place_1230_v1 학습 멈춤 (사용자 요청)
- 3391 / 20000. 5000번 전이라 저장본 없음. 다시 하려면 처음부터

### 09:2x [성공] 시험
- test_integrated_start 35 통과, bedside_vla 8 통과, mix 시험 통과
- test_one_model_is_asked… 실패는 이 변경 전에도 같음 (단계별 글). test_whole_tissue 2개는 FileNotFoundError (worktree에 녹화 자료가 없어서로 추정)
- 세 모델을 그래픽카드에 함께 켬: 358 + 1058 + 1058 MiB
- 실물: 실행 안 함

## 마무리
- 된 것: 코드와 로봇 없는 확인
- 안 된 것: 실물 확인, leash-arm에 합치기
- 다음 사람이 할 일: 물건 하나만 놓고 --mix --measured로 휴지부터 실물 확인
