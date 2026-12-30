# gaze_ui에서 쓰는 것만 옮기고 삭제
- 작업자: Kim Seon Woo (AI: Claude Code)
- 브랜치 / 시작 커밋: gaze-ui-remove (worktree `~/leash_arm_gazeui`. 환자 화면이 켜져 있고 다른 세션의 변경이 있어 나눔) / 512ffd3
- 환경: 로봇 없음, 카메라 없음. 시선 모델은 `~/gaze_gpu_env`에서 예제 얼굴 사진으로
- 목표: 필요한 것만 옮기고 나머지는 없애기 (사용자 요청)

## 기록 (작업이 끝날 무렵 한 번에 적음)

### [결정] 시선 계산은 frontend가 아니라 backend/gaze로
- 쓰는 곳이 둘: 환자 화면(`backend/app/desk_child.py`)과 "저거 줘"(`tools/robot/gaze.sh`)
- 옮김: 카메라(cams), 엔진 gazetorch_vit(engines), 책상 좌표와 보정(gaze_real, calib), 물건 찾기 RF-DETR(desk_seg), 보내기(publish), 화면용 고리(desk_loop, 전 fetch_app)
- 지움: 시선 웹 두 개(app, fetch_app의 화면), 고개짓, 과자 자리, 위에서 본 화면, 음성 대답, 표정 알림, 가짜 로봇, 다른 엔진 6가지와 비교, 손으로 그린 상자·YOLOE·YOLO 물건 찾기, `gaze_real.py`의 고르기·--test·--dots·--view·--robot
- 지운 것은 커밋 512ffd3의 `gaze_ui/`에 있다

### [성공] 시험
- backend 108개, frontend 30개, handover 2865개 통과, 모의 데모 7/7
- 옮기기 전과 후의 시선 각도 비교 (저장된 보정, 얼굴 자리 5가지): 차이 약 0.00001도. 전 코드를 두 번 돌린 차이와 같은 크기

### [실패] 비교를 처음 세 번은 잘못함
- 결과: 1, 2번째는 모두 얼굴을 못 찾음, 3번째는 둘째 장이 0.08도 다름
- 원인: 얼굴이 작았음 (확인됨, 키우니 찾음). 얼굴 추적과 떨림 필터가 실제 시각을 씀 (확인됨, 시계를 고정하니 같아짐)

## 마무리
- 된 것: 코드, 시험, 문서, 실행 스크립트를 새 위치로
- 안 된 것: 실제 카메라로 환자 화면의 눈으로 고르기와 `tools/robot/gaze.sh`를 켜 보지 않음. `backend/gaze/setup_gpu.sh`는 줄인 뒤 실행 안 함
- 다음 사람이 할 일: 합칠 때 보정과 모델을 옮긴다 (git에 없음). 안 옮기면 시선 맞추기를 다시 해야 하고 모델을 다시 받는다. 다른 PC도 같다
  ```
  mv gaze_ui/gaze/models backend/gaze/models
  ```
