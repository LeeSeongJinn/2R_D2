# main을 leash-arm에 합치기
- 작업자: Kim Seon Woo (Claude Code)
- 브랜치 / 시작 커밋: leash-arm / ddc75bd
- 환경: 로봇 없음
- 목표: 커밋 안 된 변경을 커밋하고 origin/main(98b5b35, 27개)을 합침. 푸시하지 않음

## 기록

### 08:59 [변경] 커밋 안 된 변경 43개 파일을 커밋 (0ef88e1)
- 여러 작업(과자, 먹여주기, 녹음 도구, 로그)이 한 커밋에 있음. 되돌릴 자리: 태그 before-main-merge-1231

### 09:00 [결정] 충돌 4개
- backend/app/input.py: 눈으로 먹여주기·꽂기 시작(EYE_JOBS, 2026-12-30 사용자 결정)을 유지하고 main의 "간식 먹여줘"(SNACK_SAID)를 더함
  - 고르지 않은 것: HANDS(손으로만). 공통 조상에 있던 줄로 main이 바꾼 것이 아니고, 이쪽에서 일부러 없앤 것
- backend/tests/test_input.py: 위에 맞춰 눈으로 고르는 시험을 두고 말만 "간식 먹여줘"로
- docs/MODELS.md, docs/RESULTS.md: 양쪽 기록을 모두 남김
- 관련 파일: 위 4개

### 09:01 [성공] 빌드와 시험 (병합한 코드)
- colcon 9개 패키지 완료. backend 124, core 526, perception과 gaze, feeding 99, handover 2865 passed, 모의 데모 7/7

### 09:16 [실패] 병합 전 코드(before-main-merge-1231)에서도 똑같이 실패한 시험 9개. 고치지 않음
- 음성 정지 4개: test_only_registered.py::test_anyone_stops_the_robot_whatever_the_voice_check_says ("아파", "살려 줘", "손이 끼어"), test_voice_node_motion.py::test_wait_is_a_stop_only_while_the_arm_moves. 원인 안 찾음
- 먹여주기 2개: test_fetch_arm.py의 front_of_the_mouth 2개. 오류: 작업 영역 밖이에요
- 카메라 표시 3개: test_desk_to_robot.py 2개, test_fixed_camera.py 1개. 오류: module 'cv2.aruco' has no attribute 'generateImageMarker'

### 09:22 [실패] 병합 전과 비교하지 못한 시험 2개
- test_fetch_server.py::test_real_arm_refuses_things_nobody_approved (2026-12-30_1802 로그에도 전부터 실패한다고 적혀 있음)
- test_many_things.py::test_the_robot_says_exactly_the_sentence_the_model_learned

### 09:23 [결정] 사용자: 시험을 그만두고 실물로 바로 확인
- 끝까지 돌리지 못함: tools 시험의 절반쯤, ROS robot·manager·vla·bringup

## 마무리
- 된 것: 병합, 충돌 4개, 빌드
- 안 된 것: 남은 시험, 실물 확인 (실행 안 함)
- 다시 시도하지 말 것과 이유: ROS 패키지의 시험을 pytest 한 번에 묶어 돌리기 (Context.init() 오류가 가짜로 30개 난다)
- 다음 사람이 할 일: 실물 확인. 음성 정지 시험 4개의 원인 찾기

## 이어서 한 것
### 09:27 [변경] 통합 프로그램은 늘 휴지 ACT, 컵 cup-smolvla v1, 물 cup-pour-smolvla v1 (사용자). --mix 옵션을 없앰
- start.sh, run.py, act.yaml 설명, README, 시험. 모델 셋(8791, 8792, 8793)을 함께 켠다
- 시험: 일마다 자기 모델에 묻는 것 1 passed. test_integrated_start.py는 프로그램이 켜져 있어 도중에 끔 (결과 모름)
### 09:27 [실패] 사용자가 09:26에 켠 start.sh를 실행 중에 고침
- 원인: 고치기 직전에만 켜졌는지 보고, 그 뒤 다시 보지 않음. bash는 파일을 읽어 가며 실행해 끝날 때의 정지·끄기가 꼬일 수 있었음
- 조치: 원래 내용으로 되돌린 뒤 새 파일은 mv로 바꿔 넣음 (켜져 있는 것은 옛 파일을 그대로 읽음)
- 다시 하지 말 것: start.sh를 제자리에서 고치기. 고치기 바로 전에 --status를 볼 것
- 09:26에 켠 것은 옛 설정(모델 하나 cup-pour-smolvla v3)으로 돌고 있음. 껐다 켜야 바뀜

### 10:00 [변경] 학습 PC(192.168.1.5): 1번(base_1230_v1)을 끄고 3번(spot3_1230_v1)을 바로 시작 (사용자 요청). 2번(place_1230)은 하지 않음
- 1번은 약 11500 / 20000에서 끔. 저장본 5000, 10000번은 학습 PC ~/leash_arm_train/data/act/runs/base_1230_v1에 남음
- 3번: 기본 SmolVLA에서 20000번, 5000번마다 저장. 사진 + 관절 + 손끝에서 물건까지 거리 + 시킨 물건 표시 사진. 깊이 사진은 넣지 않음. 자료 53개 파일이 이 PC와 같은 것을 확인
- 끝나면 할 일: MLflow에 올리기, 채점, 실물 확인과 승인
