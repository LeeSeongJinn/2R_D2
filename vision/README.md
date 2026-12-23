# RGB 사진에서 물통 파지 후보와 컵 마스크 확인

이 도구는 로봇, 그리퍼, ROS 2에 연결하지 않는다. `legacy/leash_arm/hw/wrist.py`의 깊이 기반 컵 측정과 `grasp_plan.py`의 실제 파지 계획은 그대로 둔다.

## 바로 실행

팀 저장소 루트에서 `./vision/run.sh`를 실행하면 물통 예제를 볼 수 있다. 로컬 컵 사진은 `./vision/run.sh --target cup --image "사진 경로"`로 실행한다. 상대 경로는 명령을 실행한 곳 기준이다.

## 설치와 검증

모든 명령은 2R_D2/vision 안에서 실행한다. Ubuntu 24.04, Python 3.12, CPU 전용 환경에서 확인했다. 처음 설치할 때만 네트워크가 필요하다. 개인 폴더에 이미 `.venv`와 가중치가 준비돼 있으면 설치 명령은 건너뛴다.

```bash
bash setup.sh
```

새 터미널에서 아래 명령으로 개인 ROS 환경과 분리한다.

```bash
unset PYTHONPATH
source .venv/bin/activate
python tools/probe/vision_test.py
python tools/probe/check_model.py
python -m pytest -q tests
```

컵 사진은 경로를 지정한다. 컵 모델을 따로 학습할 필요 없이 동일한 YOLO11n-seg의 cup 클래스를 사용한다.

```bash
python tools/probe/vision_test.py --target cup --image "/path/to/cup.jpg"
python tools/probe/vision_test.py --target cup --camera 0
```

웹캠 번호는 PC마다 다르다. S로 저장하고 Q 또는 Esc로 종료한다. 이미 다른 프로그램이 사용 중인 카메라는 열지 않는다.

## 결과 해석

기본 결과는 `results/bottle/` 또는 `results/cup/`의 preview.jpg, mask.png, result.json이다. 같은 경로에서 재실행하면 파일을 갱신한다. 배치별로 남기려면 `--out results/scene_01`처럼 지정한다. 사진과 모델을 커밋하지 않는다.

- `mask_only`는 컵 한 개의 마스크를 얻었다는 뜻이다. 컵을 세워 놓았을 때 영상에서 보이는 윤곽을 그리퍼의 실제 접촉 폭으로 사용하지 않는다.
- `candidate_2d`는 물통 마스크 중앙부의 폭과 경계 변화가 작은 단면을 찾은 경우다. 청록색은 객체, 흰색은 장축, 주황색은 닫힘 축과 중심이다. `center_px`, `width_px`는 원본 사진 픽셀 기준이다. 두 각도는 오른쪽에서 시계방향으로 재며 180° 주기다.
- 검출 실패, 대상 여러 개, 마스크 없음은 좌표를 반환하지 않는다. 물통은 잘림, 원형, 불연속 단면도 보류한다. `count`는 요청한 클래스에서 검출된 개수다. 다른 장애물이 없는지 검사하지 않는다.
- `confidence`는 검출 신뢰도이며 파지 성공률과 별개다. 이 모델에는 곽티슈 클래스가 없다. 컵 미검출로 곽티슈를 판정할 수 없다.
- 후보의 3D 좌표, 로봇 손목 회전, 도달 범위, 접촉 안정성, 간섭 여부는 검증하지 않는다.

## RGB-D 장면 수집 (로봇 PC)

`tools/probe/capture.py`는 로봇을 움직이지 않는다. 손목 D435i의 컬러, 컬러에 정렬된 깊이 원본(uint16), K, 왜곡 계수, depth scale, 플랜지 자세, 팀 hand-eye(내용과 해시)를 장면마다 저장한다. ROS와 pyrealsense2가 필요하므로 로봇 PC의 팀 환경에서 실행한다. 로봇은 사람이 펜던트나 팀 도구로 미리 옮겨 둔다.

```bash
source legacy/tools/robot_env.sh                           # 저장소 루트에서
python vision/tools/probe/capture.py --list                # 오늘 세션 진행 상황
python vision/tools/probe/capture.py --scene cup_single    # Space/S 저장, Q/Esc 종료
python vision/tools/probe/capture.py --verify vision/datasets/raw/<세션>/cup_single/01
```

- 카메라는 켜진 `realsense2_camera` 노드(도메인 60)를 먼저 쓰고, 없으면 직접 연다(`--source`).
- 자세는 드라이버의 읽기 함수만 쓴다(`--pose dsr`). 드라이버가 없으면 `--pose none`, 펜던트 값을 적으려면 `--posx "x,y,z,a,b,c"`.
- 찍는 동안 플랜지가 0.5mm 넘게 움직이면 저장하지 않는다. 유효 깊이가 70% 미만이거나 자세 또는 hand-eye가 없으면 meta.json의 warnings에 남긴다.
- 팀 hand-eye는 `legacy/config/flange_to_cam.npy`를 읽는다. 팀이 새 구조로 옮기면 `capture.hand_eye_file`만 바꾼다.
- 저장 위치: `datasets/raw/<세션>/<장면>/<번호>/`의 color.png, depth.png(16bit 중앙값), frames.npz(원본 프레임), depth_view.jpg, meta.json. 불러오기와 점군 변환은 `dataset/scene_io.py`의 `load_capture`, `iter_captures`, `Capture.points(frame="base")`.
- 장면과 물체를 늘리려면 `config/config.yaml`의 `capture.scenes`, `capture.objects`에 항목을 추가한다. 물체 실제 크기는 줄자로 재서 `size_mm`에 적는다.

## 개인 개발 영역

- `config/config.yaml`은 이 폴더의 실험 전용이다. 팀 설정과 로봇 제어 코드는 불러오지 않는다.
- `datasets/`, `models/`, `results/`, `.venv/`는 로컬에만 둔다. 개인 데이터에는 식별 가능한 화면이나 환자 정보를 포함하지 않는다.
- `calibration/`, `scene_graph/`, `experiments/`는 후속 작업용 빈 폴더다. 이 프로젝트의 작업 기록은 팀 저장소의 `work_logs/`에 남긴다.
- 개인 테스트와 팀 테스트는 분리되어 있다. 팀 테스트는 `legacy/`에서 `env -u PYTHONPATH ../vision/.venv/bin/python -m pytest -q tests`로 실행한다 (팀 기준 환경은 venvs/bedside).

## 재현과 파일 위치

물통을 처음 검출하지 못했을 때만 여러 각도에서 재탐색한다. `--fast`로 단일 추론과 비교할 수 있다. `check_model.py`는 같은 샘플에서 원본 대비 회전 일관성을 평가해 `results/rotation/scores.csv`에 쓴다. 실제 촬영 정확도는 별개의 실험이 필요하다.

| 기능 | 파일 |
| --- | --- |
| YOLO 모델 로드, 마스크 원복 | detection/detector.py, segmentation/mask.py |
| 물통 PCA와 단면 후보 평가 | grasp/geometry.py |
| 표시 및 저장 | preview.py |
| 사진·웹캠 실행 | tools/probe/vision_test.py |
| 회전 일관성 확인 | tools/probe/check_model.py |
| 설정 및 기준값 | config/config.yaml의 vision_probe |
| 모의 검출 및 합성 마스크 시험 | tests/test_vision.py |

샘플 `samples/bottle.jpg`는 Alabama Extension / ACES, Devontae Lindsey의 [Water Bottle](https://commons.wikimedia.org/wiki/File:Water_Bottle_(51309780179).jpg)이다. [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). 원본을 포함해 다른 PC에서도 실행할 수 있게 했다. [YOLO11n-seg 가중치](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt)는 설치 시 로컬 models 폴더에 받고 체크섬을 검증한다.
