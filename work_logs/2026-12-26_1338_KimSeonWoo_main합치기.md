# origin/main 16커밋을 leash-arm의 커밋 안 된 변경과 합치기
- 작업자: Kim Seon Woo (AI와 함께)
- 브랜치 / 시작 커밋: merge/main-20261226 / ce82b85 (따로 만든 worktree. `~/leash_arm`은 건드리지 않음)
- 환경: 로봇 PC. AI는 로봇을 움직이지 않음. 시험은 도메인 60과 떼어 놓음
- 목표: 커밋 안 된 변경을 커밋하고 `origin/main`(ac98573)을 합치기 (사용자 요청)

## 기록

### 13:38 [결정] `~/leash_arm`에서 바로 합치지 않고 worktree에서 합침
- 이유: 그 폴더에서 다른 세션이 시험을 돌리고 파일을 고치는 중이고, 그 코드로 `fetch_server.py --real`과 robot 노드(`arm:=fetch_real`)가 켜져 있음. 도중에 합치면 실물이 쓰는 코드가 섞임
- 고르지 않은 것: `~/leash_arm`에서 바로 커밋하고 병합하기

### 13:38 [변경] 13:38:15의 커밋 안 된 변경 28개 파일을 옮겨 커밋 3개로 나눔
- `screen_input` 버그 수정 / `common.yaml` 승인된 값 / 책상 카메라와 켜는 스크립트, 로그
- 책상 카메라는 `~/leash_arm`의 것을 씀 (13:32~13:36에 고친 것이 들어 있음. `~/leash_arm_desk`와는 설명 글의 경로만 다름)

### 13:39 [변경] `origin/main` 병합, 충돌 3개
- `test_fsm.py`: 두 쪽이 같은 자리에 시험을 더함 → 둘 다 남김
- `tools/screen_input.py`, `tools/tests/test_screen_input.py`: main에서 지움(607ee57, backend로 합침) → 지움. 고친 버그(`KeyError: 'items'`)는 main의 backend가 저장소에서 목록을 읽어 해당 없음
- `fsm.py`는 자동으로 합쳐짐. 정지 확인이 책상 카메라 판단보다 먼저인 것을 눈으로 확인
- 책상 카메라 설명의 `cam_stream.py` 경로를 `backend/`로 고침

### 13:47 [성공] 병합본 시험 1차 (따로 빌드, 도메인 분리, 89묶음 동시에 나눠 돌림)
- 빌드 9개 성공. 86묶음 통과, 모의 데모 7/7
- [실패] `test_desk_to_robot.py` 2개, `test_fixed_camera.py` 1개: `module 'cv2.aruco' has no attribute 'generateImageMarker'`. 병합 전 코드(ce82b85)에서도 똑같이 실패함. 이 PC의 OpenCV가 옛 판이라서 (확인됨). 고치지 않음
- [실패] `test_real_backend.py`: 11개 통과 뒤 400초 제한에 걸림 → 2차에서 시험 하나씩 나눠 돌림

### 13:48 [실패] 병합을 취소하지 않은 채 커밋해 잘못된 병합 커밋이 생김 → 다시 함
- 오류: `error: Entry 'docs/SETUP.md' not uptodate. Cannot merge.` (`git merge --abort`)
- 원인: 확인됨. 병합 중에 파일을 덮어써서 취소가 안 됐는데 이어서 커밋함
- 조치: 임시 브랜치만 382956e로 되돌리고 다시 병합. 푸시 전이었고 `~/leash_arm`은 그대로

### 13:49 [변경] 다른 세션의 휴지 집기 변경(`--go`, `tissue.sh`, 13:46까지)도 커밋하고, `docs/SETUP.md`에 두 PC 도식을 넣음 (사용자 요청)

### 13:49 [발견] 다른 PC의 환자 화면이 실제 도메인 60에 `utterance`, `emergency`를 보내고 있음 (읽기만)
- `/api/state`가 `mock: false, input: true`. git의 `--input`은 모의 전용(도메인 77 고정)이므로 그 PC에서 고친, 커밋되지 않은 코드로 추정
- 영향: 화면을 누르면 실제 로봇에 요청이 간다. manager의 확인과 robot의 검사는 거친다. 고치지 않음
- 13:58 바로잡음: 13:52에 main에 들어온 9635211("실제 로봇 화면에서 누르기를 연다")이 이 기능임. 올리기 전에 켜 둔 것으로 보임

### 13:57 [성공] 최종 병합본 시험 2차 (13:48 스냅샷 + ac98573, 도메인 20~29, 121묶음)
- 처음 117 통과, 4 실패. 혼자 다시 돌려 2개 통과(`test_stop_without_manager`, `test_look_then_fetch_goes_home_through_the_real_driver_code`). 처음 실패는 PC가 바빠서로 추정
- 남은 실패 2파일(시험 3개)은 위의 `generateImageMarker`. 이전 코드 시험과 모의 데모 7/7 통과

### 13:59 [결정] 13:48까지의 변경만 올림
- 그 뒤 `~/leash_arm`에서 다른 세션이 바꾼 것(`watch_people`, `direct`, `forbidden_boxes`, `--open` 등)은 아직 시험 중이라 넣지 않음
- main도 그사이 7커밋 앞서감(62387bf, 간호사 화면 삭제 등). 넣지 않음

## 마무리
- 된 것: 커밋 안 된 변경 커밋, `origin/main`(ac98573) 병합, 두 PC 도식, `origin/leash-arm`에 올림
- 안 된 것: `~/leash_arm`에 적용, main의 새 커밋 7개, 병합본을 실물에서 확인 (압축 카메라 토픽으로 받는 `tools/act/cam.py` 포함)
- 다시 시도하지 말 것과 이유: 병합 중에 파일을 덮어쓴 뒤 `git merge --abort` (취소되지 않고 다음 커밋이 병합 커밋이 됨)
- 다음 사람이 할 일: 로봇 프로그램과 다른 세션이 끝나면 `~/leash_arm`에서 `git reset 44f4607`(파일은 안 바뀜) → 남은 변경 커밋 → `git pull` → `colcon build`

## 이어서: main에 올림 (사용자 요청)

### 14:01 [변경] main의 새 커밋 7개(62387bf)를 합침, 충돌 2개
- `real.launch.py`, `test_ready.py`: main이 간호사 화면(`backend`)을 지움 → 지우고, 이쪽의 `wrist`, `vla`와 "음성·물체 인식은 pm2" 기본값은 남김
- `start.sh`의 `backend:=false`도 뺌 (없어진 옵션)

### 14:01 [실패] `test_ready.py.orig`가 `origin/leash-arm`에 올라가 있었음 → 지움
- 원인: 확인됨. 커밋을 나눌 때 `patch`가 만든 파일을 `git add -A`가 담음. 동작에는 영향 없음

### 14:01 [결정] 13:48 이후의 변경은 main에도 넣지 않음
- 다른 세션이 `~/leash_arm`에서 아직 시험 중이고 실물 확인 전 (사람 감시 끄기 포함)
- 주의: main에 들어가는 `common.yaml`의 `workspace`, `motion.vel`, 머리·몸 크기는 실물에서 잰 값이 아님. `forbidden_boxes`는 아직 비어 있어 전달은 거부됨

### 14:04 [변경] main의 새 커밋 2개(0d2722e, 정지 해제 버튼)도 합침. 충돌 없음

### 14:04 [변경] 안 쓰는 코드 정리 (사용자 요청)
- `tools/robot/share_values.py`와 시험을 지움: 2026-12-24부터 `arm_driver.sh`가 드라이버를 유선에 직접 공개해 필요 없음. 부르는 곳 없음
- 남긴 것: `evaluate_view.py`(`convert.py --view`의 채점), `handover/`(실물 확인 전). `gaze_ui/gaze/expression.py`는 알림을 받던 간호사 화면이 없어졌지만 `gaze_real.py`, `fetch_app.py`가 불러 써서 담당자 확인이 필요함

### 14:12 [성공] 올리기 전 시험 (62387bf까지 합친 것, 142묶음, 도메인 분리)
- 처음 136 통과, 6 실패 → 혼자 다시 돌려 3개 통과 (`test_npo`, `test_emergency_while_moving`, `test_manager_node.py`는 3번 모두). 처음 실패는 동시에 켜서로 추정
- 0d2722e와 정리한 뒤: backend 54, 환자 화면 18, `test_ready.py` 9 통과. 나머지 묶음은 바뀐 파일이 없어 다시 돌리지 않음
- 남은 실패 2파일(시험 3개)은 `generateImageMarker` (이 PC의 OpenCV)

### 14:12 [실패] `test_look_then_fetch_goes_home_through_the_real_driver_code`가 되다 안 되다 함 (main에 원래 있던 문제)
- 오류: `물통 높이가 147mm로 재졌어요 (정상 170~212mm). 가려졌거나 다른 물건일 수 있어요` → `refused`
- 결과: main(0d2722e) 2 / 3 실패, 합친 것 1 / 3 실패 (같은 때 나란히 돌림)
- 원인: 모름. 둘러본 뒤 홈으로 오면서 옛 사진이나 옛 자세로 재는 것으로 추정. 실물에서도 "저거" 뒤의 가져오기가 거부될 수 있음 (잘못 집는 쪽은 아님)
- 조치: 고치지 않음

## 마무리 (main)
- 된 것: `main`에 올림, 안 쓰는 코드 정리
- 안 된 것: 합친 코드를 실물에서 확인, `~/leash_arm`에 적용, 13:48 이후 변경
- 다음 사람이 할 일: 위 14:12 실패의 원인 찾기. `~/leash_arm`은 앞의 마무리대로 적용
