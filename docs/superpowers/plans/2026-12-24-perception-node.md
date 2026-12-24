# 물체 인식 노드 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 손목 D435에 보이는 물건을 로봇 베이스 좌표의 `DetectedObjects`로 낸다.

**Architecture:** 계산(`measure.py`, `tracker.py`)은 ROS·모델 없이 두고, `detector.py`가 학습한 모델을, `perception_node.py`가 카메라·TF·발행을 맡는다.

**Tech Stack:** ROS 2 Jazzy(rclpy), Python 3.12, ultralytics 8.4.254 (`venvs/detect`), numpy 2, OpenCV, pytest

**Spec:** docs/superpowers/specs/2026-12-24-perception-node-design.md

**겹치는 작업:** "저거 줘" 계획 Task 1이 `fake_inputs.py`, `mock.yaml`을 고친다. 이 계획의 Task 2는 그 뒤에 하거나 `git worktree`를 따로 쓴다.

## Global Constraints
- 좌표는 `frames.base`(`base_link`), 길이 m, 각도 rad. `flange_to_cam.npy`의 이동 값은 mm → m.
- 설정은 `bedside_perception/config/perception.yaml`의 `node:`에만: `rate_hz: 2.0`, `conf: 0.5`, `match_m: 0.03`, `forget_s: 5.0`, `min_points: 100`, `still_m: 0.001`, `still_rad: 0.005`, `still_s: 0.3`, `tf_wait_s: 0.3`, `mask_erode_px: 3`, `top_band_m: 0.02`, `max_frame_age_s: 1.0`, `labels: {cup: cup, bottle: water, tissue_box: tissue, charger: charger}`, `model_dir: vision/runs/detect/desk4_v1_yolo_1224_151823/model` (git에 없는 폴더. 다른 PC에서는 MLflow `objects-yolo` v1을 받아 둔다). `conf` 0.5는 채점 기준, 나머지는 임시값. 테이블 값은 같은 파일 `cup:`의 `area`, `table_z_range`, `table_min_ratio`를 쓴다.
- 로봇·그리퍼 명령을 만들지 않는다. 영상은 저장하지 않는다. `handover/`, `vision/`을 import하지 않는다.
- 시험은 mock 도메인과 다른 도메인에서 (`test/conftest.py`).
- 커밋 단계는 사용자가 허락한 경우에만. Task마다 결과 표를 쓰고 멈춘다. `work_logs/`에 로그.

## Review Focus
1. 깊이 값이 0인 곳(투명한 물통) → 점이 모자라면 그 물체를 빼고 노드는 계속 돈다 (Task 1).
2. 물건 두 개가 같은 label로 3cm 안 → 서로 다른 id (Task 1).
3. 화면 끝에 걸린 물건 → 중심이 틀리므로 뺀다 (Task 1).
4. 카메라 영상이 끊김 → 옛 영상을 다시 발행하지 않는다 (Task 2).
5. TF가 없음(드라이버 꺼짐) → 발행하지 않고 경고를 반복해서 쏟지 않는다 (Task 2).

---

### Task 0: `detect` 환경에서 ROS가 도는지 확인 — 완료 (2026-12-24)
- [x] `venvs/detect`(numpy 2.5.5, ultralytics 8.4.254)에서 `CameraInfo`(고정 배열), `Image`(16UC1), `DetectedObjects`를 발행·수신, `tf2_ros` import. 도메인 93, 루프백. 셋 다 값이 그대로 도착.

### Task 1: 위치 계산과 id

**Files:** Create `ros2_ws/src/bedside_perception/bedside_perception/{measure.py,tracker.py}`, `test/{test_measure.py,test_tracker.py}`

**Interfaces:**
- Consumes: `locate.cloud(depth, K, T)`, `locate.table_height`, `locate.on_table`.
- Produces: `measure.measure(mask: np.ndarray, depth: np.ndarray, K, T, table_z: float, min_points: int) -> Optional[Measured]`, `Measured(x, y, z, size_x, size_y, height, yaw)`. `depth`는 m, `T`는 base_T_camera(4x4, m).
  - 마스크를 `mask_erode_px`만큼 줄인 뒤, 테이블보다 1cm 넘게 위의 점만. `z`는 그 점 높이의 98백분위, `height = z - table_z`.
  - **윗면 중심:** `z`에서 `top_band_m` 안의 점만으로 xy 사각형(`cv2.minAreaRect`)을 구한다. 옆면이 섞여 카메라 쪽으로 쏠리지 않게. 낮은 물건(높이 < `top_band_m`)은 모든 점.
  - 사각형 전에 xy 중앙값에서 먼 점(거리의 98백분위 밖)을 버린다. `yaw`는 긴 축.
  - 곽티슈(`tissue_box`)는 솟은 티슈가 윗면이 되지 않게, 98백분위 대신 가장 점이 많은 2mm 높이 칸을 `z`로 쓴다.
  - 점이 `min_points`보다 적거나 마스크가 화면 끝 4화소 안에 닿으면 None.
- Produces: `tracker.Tracker(match_m, forget_s).assign(dets: list[tuple[str, float, float]], now: float) -> list[str]`. 입력은 (label, x, y), 같은 순서의 id(`"1"`, `"2"` …). 가까운 짝부터 맺고 한 id는 한 번만.

- [ ] **Step 1: 실패하는 시험.** `test_measure.py`는 `test_locate.py`의 `K`, `T`와 같은 방식으로 테이블과 직육면체(가로 0.20, 세로 0.10, 높이 0.09, 중심 (0.40, 0.0), 30도)를 그린 깊이로: 중심 오차 < 0.005, 크기 오차 < 0.01, yaw 오차 < 0.1. 카메라가 30도 기운 `T`(`test_locate.py`의 `T`는 수직이라 따로 만든다)에서도 중심 오차 < 0.01. 마스크 가장자리에 깊이가 튀는 점 1%를 넣어도 같은 기준. 직육면체 위에 좁게 솟은 부분이 있을 때 곽티슈의 `z`는 윗면. 마스크 깊이가 모두 0 → None. 화면 끝에 걸친 마스크 → None.
  `test_tracker.py`: 1cm 옮김 → 같은 id / 10cm → 새 id / 같은 label 2개가 2cm 간격 → 서로 다른 id / label이 다르면 다른 id / `forget_s` 뒤 → 새 id.
- [ ] **Step 2:** `env PYTHONPATH=ros2_ws/src/bedside_core:ros2_ws/src/bedside_perception venvs/bedside/bin/python -m pytest -q ros2_ws/src/bedside_perception/test` → 새 시험 FAIL.
- [ ] **Step 3:** 두 파일 구현.
- [ ] **Step 4:** 같은 명령 → 기존 시험까지 PASS.
- [ ] **Step 5 (허락 시):** 커밋.

### Task 2: 검출기와 노드

**Files:** Create `bedside_perception/{detector.py,perception_node.py}`, `test/{conftest.py,test_perception_node.py}`. Modify `setup.py`(executable `perception`), `package.xml`, `config/perception.yaml`, `bedside_bringup/fake_inputs.py`(파라미터 `objects`, 기본 true), `docs/SETUP.md`, `docs/INTERFACES.md`, `bedside_interfaces/msg/DetectedObject.msg`(주석: `position`은 윗면 중심, z는 윗면 높이), `bedside_perception/README.md`

**Interfaces:**
- Consumes: Task 1의 `measure`, `Tracker`.
- Produces: `detector.Detector(model_dir: Path, conf: float)`, `detect(bgr) -> list[tuple[str, float, np.ndarray]]` (학습 클래스 이름, 점수, 원본 크기 마스크). `model_dir`의 `info.json`에서 가중치 파일과 `imgsz`를 읽고, `info["dataset"]["keep_px"]`(848×480 기준 다각형) 밖을 `info["dataset"]["mask_gray"]` 값으로 가린 뒤 추론한다. 영상 크기가 다르면 시작을 거부한다. `kind`가 `yolo`가 아니면 시작을 거부한다. 시작할 때 가중치 sha256을 로그로 남긴다.
- 노드 `perception`. 구독 `/camera/color/image_raw`(rgb8), `/camera/aligned_depth_to_color/image_raw`(16UC1 mm), `/camera/color/camera_info`. 발행 `detected_objects` (`header.stamp` = 촬영 시각).
- base_T_flange는 촬영 시각의 TF `frames.base` ← `frames.flange`. 그 시각과 `still_s` 전의 차이가 위치 `still_m` 또는 회전 `still_rad`보다 크면 발행 안 함 (6번 관절만 돌면 위치는 그대로다).
- 컬러와 깊이는 촬영 시각이 같은 쌍만 쓴다. 영상이 TF보다 먼저 오면 `tf_wait_s`까지 기다린다. 기다리는 동안에도 TF를 받도록 `TransformListener`는 별도 스레드(`spin_thread=True`)로 둔다.
- 물체를 뺄 때는 이유(깊이 부족, 화면 끝)를 label마다 5초에 한 번만 로그로 남긴다.
- 카메라 토픽 이름은 `perception.yaml`의 `node:`에 둔다.
- 파라미터 `fixed_pose` (base_T_flange: x, y, z, qx, qy, qz, qw; 기본 없음): 드라이버 없이 개발할 때 TF 대신 쓴다. 실물 도메인(60)에서 주면 시작을 거부한다.
- 카메라 영상은 `cv_bridge` 없이 `np.frombuffer`로 읽는다.

- [ ] **Step 1: 실패하는 시험** `test_perception_node.py` (가짜 Detector를 주입, 가짜 Image·CameraInfo·static TF 발행):
  - 물건 하나 → `frame_id == "base_link"`, label `water`, 위치 오차 < 0.01.
  - 검출 0개 → 빈 목록 / TF 없음 → 아무것도 안 옴 / 영상이 `max_frame_age_s`보다 오래됨 → 안 옴 / TF가 움직이는 중 → 안 옴 / 제자리에서 회전만 하는 중 → 안 옴 / TF가 0.1초 늦게 옴 → 옴.
- [ ] **Step 2:** 실행 → FAIL.
- [ ] **Step 3:** 구현.
- [ ] **Step 4:** 시험 PASS, `colcon build`, 패키지별 pytest와 CLAUDE.md의 handover 시험·모의 데모 PASS.
- [ ] **Step 5:** 문서에 실행 명령을 적는다 (`venvs/detect/bin/python -m bedside_perception.perception_node --ros-args -p root:=$PWD`).
- [ ] **Step 6 (허락 시):** 커밋.

### Task 3: 실물 확인 (사람이 함. 로봇을 움직이지 않는다)
- [ ] 드라이버(`commands.txt`)와 `ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true rgb_camera.color_profile:=848x480x30 depth_module.depth_profile:=848x480x30`을 켠다. D435는 USB 3. (파라미터 이름은 설치된 버전에서 확인.)
- [ ] `ros2 topic list | grep camera`와 `ros2 topic echo --once <color camera_info>`로 토픽 이름(`/camera/...` 또는 `/camera/camera/...`)과 848×480을 확인하고 `perception.yaml`에 적는다.
- [ ] **플랜지 확인 (읽기만):** 같은 자세에서 `tf2_echo base_link link_6`과 `ros2 service call /dsr01/aux_control/get_current_tool_flange_posx dsr_msgs2/srv/GetCurrentToolFlangePosx`를 비교한다. 자세 3개에서 위치 3mm, 회전 0.5도 안 (임시). 다르면 보정값을 `link_6`에 그대로 쓸 수 없으므로 멈춘다.
- [ ] `ros2 run tf2_ros tf2_echo base_link link_6`로 프레임 이름 확인. 다르면 `common.yaml`을 고치고 기록.
- [ ] 팔을 내려다보는 자세로 둔 채(티치펜던트로 사람이), 네 물건을 놓고 `ros2 topic echo /detected_objects`.
- [ ] 물건 중심을 손끝을 대어 읽은 좌표와 비교. 임시 기준: 네 물건 모두 15mm 안. 결과를 작업 로그와 `docs/RESULTS.md`에.
