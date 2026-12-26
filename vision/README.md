# vision — 물체 인식과 파지 판단 (담당: WooSeung00)

## 지금 상태와 다음 할 일 (AI도 이 절부터 읽는다)

마지막 갱신: 2026-12-24. 끝난 단계는 [x]로 바꾸고 날짜를 적는다.

- [x] 0. 읽기 전용 RGB-D 수집 도구 (`tools/probe/capture.py`). 테스트 32개 통과. 2026-12-23 로봇 PC에서 시험 1장 저장 성공 (직접 열기, 드라이버 자세 읽기. ROS 카메라 노드 경로는 미확인)
- [x] 1. 로봇 PC에서 실물 수집 (2026-12-23, 23/23, 세션 20261223). 개인 PC로 복사·전수 검사 끝. 남은 것: 물체 크기 `size_mm` 적기 (4단계 전까지)
- [x] 2. 검출기 비교 (2026-12-23, `tools/probe/compare_detectors.py`, 결과 `results/detect_eval/`). 선택: YOLOE-11m-seg + 설명형 프롬프트, 기준값 0.1 → 컵 15/15, 곽티슈 5/5, 세운 물통 7/7, 작업 구역 안 오검출 0. **누운 투명 물통은 모든 모델 0/5.** 같은 23장으로 기준값을 골라 따로 떼어 둔 검증 데이터는 없음
- [ ] 3. 누운 투명 물통 대응 ← **지금 여기.** 2026-12-23 YOLOE 시각 프롬프트 시험(`tools/probe/visual_prompt_test.py`): 글자 + 누운 물통 예시 2장 평균을 추가 클래스로 쓰면 세운 7/7, 누운 3/3 (두 쌍), 엉뚱 0. 시험 장 수가 너무 적음 → 누운 물통을 다른 방향·위치로 약 10장 새로 찍어 검증. 안 되면 불투명 물통으로 4단계를 먼저, 학습은 충전기와 묶음
  - 2026-12-23 결정: 물통에 파란 자갈을 채우고 충전기도 학습한다. 시험 10장에서 학습 없는 YOLOE로는 둘 다 안정적으로 못 찾음
  - 2026-12-24 자동 연속 촬영 도구(`tools/probe/capture_auto.py`)로 학습 사진 225장 촬영 (세션 20261224_train), 초벌 라벨 도구(`tools/prelabel.py`) 추가. 라벨 210장 고침, 내보내기(`tools/export_dataset.py`)와 학습(`tools/train_detect.py`) 추가. GPU PC에서 두 모델 학습(v1), 검증 사진 53장(세션 20261224_val)으로 비교: 눕힌 컵과 세운 충전기는 쓰지 않기로 하고 빼면 둘 다 90/90. RF-DETR로 정함 (approve 전). 3D 위치 계산 추가(`tools/locate_objects.py`). 다음: 줄자와 실물로 위치 확인
- [ ] 4. RGB-D로 물체별 3D 위치·크기·자세(서 있음/누움). 계산은 `bedside_perception/objects.py`, 저장한 사진으로 확인함 (2026-12-24). 남은 것: 줄자 크기, 실물 위치 오차
- [ ] 5. 물체별 파지 전략과 후보 점수, 마스크 기반 간섭 검사. 팀 파지기(`ros2_ws/src/bedside_robot/handover/leash_arm/hw/grasp_plan.py`)를 다시 만들지 않고 그 위에 얹는다
- [ ] 6. Neo4j
  - [x] 6-1. 물건 지식 그래프: 용도 → 물체 → 속성·부위·상태 → 동작 이름 (2026-12-23, `scene_graph/`). 속성과 동작은 제안값, 실물 미확인. manager·로봇 연결 안 함
  - [ ] 6-2. 지금 장면의 관계, 치울 순서, 되돌리기용 장면 저장 (4단계 뒤)
- 통합 출력 형식은 새 구조의 `DetectedObjects`(m, rad). 연결은 통합 담당이 한다

### 이어받는 사람에게 (2026-12-23 수집분)

- 데이터: 로봇 PC `~/leash_arm/vision/datasets/raw/20261223/` (23장, 36MB). **git에 없다.** 로봇 PC에서 직접 복사해 개인 PC의 같은 위치에 둔다. 옆 사람 몸이 여러 장에 보이므로(얼굴 없음) 공개된 곳에 올리지 않는다
- 받은 뒤 확인: `python vision/tools/probe/capture.py --list --session 20261223` → 합계 23/23
- 촬영 자세: 23장 모두 같음 (`ros2_ws/src/bedside_robot/handover/config/config.yaml`의 `wrist.view_j`). 비스듬히 내려다보는 자세다
- 유효 깊이 97%, 작업 구역 테이블 높이 -2.6~-4.4mm, 경고 없음
- meta.json에 없는 물통 자세: cup_bottle_far/01·02, cup_bottle_near/01·02, bottle_between/01은 세움. cup_bottle_far/03, bottle_between/02는 눕힘
- bottle_standing은 02, 03만 있다. 눕힌 두 장이 잘못 들어가 bottle_lying/01·02로 옮겼다 (meta의 `relabeled`)
- 물통이 투명하다. 눕힌 장(bottle_lying/01)에서 몸통 깊이가 테이블 높이에 가깝게 나온다. 깊이가 물통을 뚫고 잰 것으로 추정. 4단계에서 주의
- 깊이로 잰 컵 윗부분 높이가 자리에 따라 67~87mm로 다르다. 원인 미확인
- 남은 일: 컵·물통·곽티슈를 줄자로 재서 `size_mm` 적기. 2단계 검출기 비교는 끝남
- 자세한 기록: `work_logs/2026-12-23_1720_KimSeonWoo_비전수집시작.md`

### 수집 순서 (로봇 PC)

이 스크립트는 로봇을 움직이지 않는다. 카메라와 로봇 자세를 읽기만 한다.

1. 준비
   - 펜던트로 로봇을 책상 전체가 보이는 촬영 자세로 둔다. 모든 장면을 같은 자세로 찍는다. 로봇을 움직이는 일은 사람이 한다
   - 두산 드라이버가 켜져 있으면 자세가 같이 저장된다. 꺼져 있으면 `--pose none`을 붙인다 (대신 베이스 좌표를 만들 수 없음)
   - 컵·물통·곽티슈 크기를 줄자로 재서 `config/config.yaml`의 `capture.objects.*.size_mm`에 `[가로, 세로, 높이]`로 적는다
2. 환경: 저장소 루트에서 `source ros2_ws/src/bedside_robot/handover/tools/robot_env.sh`
3. 빈 책상 1장 찍고 확인 (가장 먼저)
   ```bash
   python vision/tools/probe/capture.py --scene empty_table          # Space/S 저장, Q/Esc 종료
   python vision/tools/probe/capture.py --verify vision/datasets/raw/<날짜>/empty_table/01
   ```
   유효 깊이 70% 이상이고 `✅ 작업 구역 테이블 높이`가 나오면 통과 (기준은 `capture.table`). 다르면 멈추고 원인부터 찾는다 (hand-eye가 "실물 재검증 전")
4. 나머지 장면: `--scene` 이름만 바꿔 정한 장 수만큼. 진행 상황은 `--list`

   | 장면 | 장 수 | 배치 |
   |---|---|---|
   | empty_table | 3 | 빈 책상 |
   | cup_single | 5 | 컵 하나 (위치·방향을 바꿔 가며) |
   | bottle_standing | 2 | 물통 세워서 |
   | bottle_lying | 3 | 물통 눕혀서 (방향을 바꿔 가며) |
   | cup_bottle_far | 3 | 컵과 물통 멀리 |
   | cup_bottle_near | 2 | 컵과 물통 붙여서 |
   | cup_tissue | 3 | 컵 옆에 곽티슈 |
   | bottle_between | 2 | 컵과 곽티슈 사이에 물통 |

5. 끝나면 `vision/datasets/raw/<날짜>/` 폴더를 통째로 받아 개인 PC의 `2R_D2/vision/datasets/raw/` 아래에 둔다 (예: 받아서 압축을 푼 `~/Downloads/.../20261223` → `vision/datasets/raw/20261223`). 위치는 `config/config.yaml`의 `capture.root`. 데이터는 커밋하지 않는다 (`.gitignore`)
6. 수집 결과(찍은 수, 경고, 실패)를 `work_logs/`에 새 로그로 남긴다

---

# RGB 사진에서 물통 파지 후보와 컵 마스크 확인

이 도구는 로봇, 그리퍼, ROS 2에 연결하지 않는다. `ros2_ws/src/bedside_robot/handover/leash_arm/hw/wrist.py`의 깊이 기반 컵 측정과 `grasp_plan.py`의 실제 파지 계획은 그대로 둔다.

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
source ros2_ws/src/bedside_robot/handover/tools/robot_env.sh                           # 저장소 루트에서
python vision/tools/probe/capture.py --list                # 오늘 세션 진행 상황
python vision/tools/probe/capture.py --scene cup_single    # Space/S 저장, Q/Esc 종료
python vision/tools/probe/capture.py --verify vision/datasets/raw/<세션>/cup_single/01
```

- 카메라는 켜진 `realsense2_camera` 노드(도메인 60)를 먼저 쓰고, 없으면 직접 연다(`--source`).
- 자세는 드라이버의 읽기 함수만 쓴다(`--pose dsr`). 드라이버가 없으면 `--pose none`, 펜던트 값을 적으려면 `--posx "x,y,z,a,b,c"`.
- 찍는 동안 플랜지가 0.5mm 넘게 움직이면 저장하지 않는다. 유효 깊이가 70% 미만이거나 자세 또는 hand-eye가 없으면 meta.json의 warnings에 남긴다.
- 팀 hand-eye는 `ros2_ws/src/bedside_perception/config/flange_to_cam.npy`를 읽는다.
- 저장 위치: `datasets/raw/<세션>/<장면>/<번호>/`의 color.png, depth.png(16bit 중앙값), frames.npz(원본 프레임), depth_view.jpg, meta.json. 불러오기와 점군 변환은 `dataset/scene_io.py`의 `load_capture`, `iter_captures`, `Capture.points(frame="base")`.
- 장면과 물체를 늘리려면 `config/config.yaml`의 `capture.scenes`, `capture.objects`에 항목을 추가한다. 물체 실제 크기는 줄자로 재서 `size_mm`에 적는다.

## 학습 사진 자동 연속 촬영 (로봇 PC)

`tools/probe/capture_auto.py`는 로봇을 움직이지 않는다. 물건을 옮기고 손을 빼면 약 1초 뒤 한 장 저장하고 삑 소리를 낸다. 같은 배치는 다시 찍지 않는다. 2026-12-24 실물 카메라로 225장 촬영함 (`capture.auto`의 `still_s`·`pixel_diff`·`new_ratio`는 임시값 그대로).

```bash
source ros2_ws/src/bedside_robot/handover/tools/robot_env.sh                                              # 저장소 루트에서
python vision/tools/probe/capture_auto.py --list
python vision/tools/probe/capture_auto.py --scene train_bottle_lying --count 5 --session trial   # 처음에는 5장만
python vision/tools/probe/capture_auto.py --scene train_bottle_lying          # 학습용
python vision/tools/probe/capture_auto.py --scene train_bottle_lying --val    # 검증용. 다른 시간에 따로 찍는다
```

카메라가 다른 PC에 꽂혀 있으면 유선망으로 받는다. 보내는 PC에서 `tools/robot/camera_topic.sh`가 켜져 있어야 한다.

```bash
source tools/robot/camera_env.sh                                              # 받는 PC, 저장소 루트에서
vision/.venv/bin/python vision/tools/probe/capture_auto.py --scene train_mix --source net
```

- 압축 토픽만 받는다. 컬러와 깊이를 같이 받으면 100Mbps 유선에서 끊겨서, 평소에는 컬러만 받고 찍을 때만 깊이로 바꾼다. 원본은 약 245Mbps라 100Mbps 유선에서 거의 안 오고 로봇 제어기도 같은 망을 쓴다. 깊이는 값이 그대로고 컬러는 JPEG다
- 관절 값 토픽(`/dsr01/joint_states`)으로 촬영 자세일 때만 저장한다(`capture.view`). 자세가 다르거나 값이 끊기면 저장하지 않고 끝낸다. 두산 서비스는 부르지 않는다
- **이 확인은 로봇을 멈추지 못한다.** 책상에 손을 넣기 전에 로봇을 쓰는 사람이 없는지 직접 확인한다

- 키: Space 시작/일시정지, F 같은 배치라도 한 장 더(빈 책상), U 마지막 한 장 지우기, Q 종료
- 책상 밖 컬러는 회색으로 가려 저장한다(`capture.auto.keep_px`, 옆 사람). 이 사진으로 학습한 모델은 추론할 때도 같은 영역을 가려야 한다. 깊이는 가리지 않는다
- 저장 형식은 위의 장면 수집과 같다. 세션은 `<날짜>_train`, `<날짜>_val`

## 학습 사진 라벨 (개인 PC, 로봇·카메라 불필요)

`tools/prelabel.py`가 색과 깊이로 물건을 찾고 SAM 2.1로 윤곽을 딴 **초벌**이다. 이 책상과 이 네 물건에만 맞는 규칙이고, 사람이 고쳐야 끝난다.

```bash
# vision/ 에서. 사진은 datasets/raw/<세션>/ 에 있어야 한다
env -u PYTHONPATH .venv/bin/python tools/prelabel.py --session 20261224_train          # 라벨이 없는 사진만. 고친 라벨은 건드리지 않는다
env -u PYTHONPATH .venv/bin/python tools/prelabel.py --session 20261224_train --sheets  # 고친 뒤 한눈에 보기만 다시

# 고치기: 저장소 루트에서. 처음 한 번은 venvs/label.requirements.txt 맨 위의 설치 명령
env -u PYTHONPATH venvs/label/bin/labelme vision/datasets/labels/20261224_train --labels cup,bottle,tissue_box,charger
```

- 결과: `datasets/labels/<세션>/`(사진, labelme JSON, `check.txt` = 먼저 볼 사진과 이유), `datasets/labels/<세션>_sheets/`(16장씩 한눈에 보기). git에 안 올라간다
- 라벨 규칙: `cup`은 빨간 컵만. `bottle`은 뚜껑까지. `charger`는 흰 어댑터와 핀만 (선 제외). `tissue_box`는 곽만, 밖으로 나온 휴지는 빼고 안쪽 휴지는 넣는다. 가려진 부분은 그리지 않는다
- 한 물건이 둘로 나뉘어 보이면 다각형 두 개로 두고 `group_id`를 같게 둔다
- `--force`는 고친 라벨도 덮어쓴다. `--only 장면/번호`와 같이만 쓸 수 있다
- 라벨하지 않는 사진과 영역은 `config/config.yaml`의 `label`. 장면 목록과 다르게 놓인 사진(손만 있는 사진 등)은 `label.objects`에 실제로 놓인 물건만 적는다. 빈 책상 장면이 없는 세션은 `label.backgrounds`에 배경을 만들 장면을 적는다

## 검출기 학습 (GPU PC)

두 모델(YOLO11s-seg, RF-DETR-Seg Small)을 같은 데이터로 학습하고 같은 방법으로 채점한다. 설정은 `config/config.yaml`의 `train`. 2026-12-24 RTX 4060 8GB에서 desk4_v1로 두 모델을 학습함 (v1, approve 안 함).

```bash
# 1. 라벨이 있는 PC, vision/ 에서: 폴더 하나로 내보내고 묶는다. 라벨을 고치면 _v2처럼 새 이름을 쓴다
env -u PYTHONPATH .venv/bin/python tools/export_dataset.py --name desk4_v1 --train 20261224_train
tar -cf desk4_v1.tar -C datasets/export desk4_v1        # 사진에 사람이 보일 수 있다. git이나 공개된 곳에 올리지 않는다

# 2. GPU PC, 저장소 루트에서: 환경 (처음 한 번)
python3 -m venv venvs/detect && env -u PYTHONPATH venvs/detect/bin/pip install -r venvs/detect.requirements.txt
python3 -m venv venvs/mlflow && env -u PYTHONPATH venvs/mlflow/bin/pip install -r venvs/mlflow.requirements.txt   # 이미 있으면 건너뜀
mkdir -p vision/datasets/export && tar -xf <복사한 위치>/desk4_v1.tar -C vision/datasets/export

# 3. GPU PC, vision/ 에서
P="env -u PYTHONPATH ../venvs/detect/bin/python"
$P tools/train_detect.py yolo   --data desk4_v1 --smoke        # 1바퀴 시험. 메모리가 모자라면 --batch를 줄인다
$P tools/train_detect.py rfdetr --data desk4_v1 --smoke
$P tools/train_detect.py yolo   --data desk4_v1 --change "<이전 버전과 다른 점>" --note "<어떤 데이터인지>"
$P tools/train_detect.py rfdetr --data desk4_v1 --change "<이전 버전과 다른 점>" --note "<어떤 데이터인지>"
```

- 결과: `runs/detect/<데이터>_<모델>_<시각>/`의 `model/`(가중치, 설정, 점수)과 `val/`(확인용 사진에 그린 결과). `model/`이 MLflow에 `objects-yolo`, `objects-rfdetr`로 올라간다. 못 올리면 다시 올릴 명령이 나온다
- 확인용 세션(`--val`)이 없으면 학습 세션의 장면마다 마지막 15%로 채점한다. 같은 날 사진이라 점수가 좋게 나오므로 **모델 고르기는 따로 찍은 확인용으로** 한다
- 새 검증 사진으로 비교: `tools/export_dataset.py --name desk4_v2 --train 20261224_train --val <날짜>_val`로 내보낸 뒤 `$P tools/train_detect.py score --run models/objects-yolo_v1 models/objects-rfdetr_v1 --data desk4_v2` (GPU가 없으면 `--device cpu`). `--run`에는 학습 결과 폴더나 MLflow에서 받은 `model` 폴더를 준다. 결과와 나란히 놓은 그림은 `runs/detect/score_<데이터>/`. 학습에 쓴 사진이 섞여 있으면 채점하지 않는다
- 추론할 때도 `info.json`의 `keep_px` 밖을 회색(114)으로 가린다
- 로봇 PC에서 학습하면 로봇을 쓰지 않는 시간에 돌린다

## 물건의 3D 위치 (저장한 사진, 로봇·카메라 불필요)

```bash
# vision/ 에서. 기준값은 ros2_ws/src/bedside_perception/config/perception.yaml의 objects
env -u PYTHONPATH .venv/bin/python tools/locate_objects.py --session 20261224_val                  # 고친 라벨로
env -u PYTHONPATH ../venvs/detect/bin/python tools/locate_objects.py --session 20261224_val --model models/objects-rfdetr_v1   # 검출부터
```

- 결과: `runs/locate/<세션>_<모델>/`의 사진(잰 상자를 다시 그림)과 `result.json`(로봇 베이스 기준 m). 못 잰 것은 이유가 나온다
- 여기서 확인되는 것은 크기가 일정한지와 윤곽이 맞는지다. **로봇 좌표가 실제로 맞는지는 실물로 재야 한다** (손목 카메라 보정 오차 포함)

## 검출기 비교 (개인 PC)

```bash
cd vision && unset PYTHONPATH && source .venv/bin/activate
python tools/probe/compare_detectors.py              # 모든 모델 × 프롬프트 (CPU 약 1분)
python tools/probe/compare_detectors.py --from-cache # 추론 없이 지표만 다시
```

- `datasets/raw/<detect_eval.session>`의 장면으로 `detect_eval.models` × `detect_eval.prompts`를 모두 돌린다. 결과는 `results/detect_eval/<세션>/`의 summary.md, metrics.csv, detections/*.json, sheets/*.jpg
- 가중치와 YOLOE 텍스트 인코더(`mobileclip_blt.ts`)는 `models/`, YOLO-World의 CLIP은 `~/.cache/clip` (git 제외). YOLO-World는 `pip install git+https://github.com/ultralytics/CLIP.git`가 필요하다
- 정답은 장면별 물체 목록뿐이라 사진 단위로 센다. 깊이로 검출 위치를 베이스 좌표로 바꿔 작업 구역(`capture.table.area`) 밖의 검출(노트북, 사람)은 따로 센다
- 한 물체에 이름이 바뀌어 붙는 경우는 숫자로 다 잡히지 않는다. `sheets/*.jpg`를 눈으로 확인한다

## 물건 지식 그래프 (Neo4j)

로봇을 움직이지 않는다. "마실 거" 같은 용도로 물체를 찾고, 어떤 동작이 필요하고 금지인지와 그 이유를 돌려준다. 동작은 이름뿐이며, 로봇 코드에 같은 동작이 없으면 실행할 수 없다. 환자 정보는 넣지 않고 안전 판단에도 쓰지 않는다.

```bash
cd vision && unset PYTHONPATH && source .venv/bin/activate
pip install -r requirements.txt
# 저장소 루트의 .env에 NEO4J_PASSWORD=<8자 이상> 을 적는다 (git 제외)
# 서버: 저장소의 docker/compose.yaml 하나를 쓴다 (docs/SETUP.md "DB PC 서버"). DB PC에서는 이미 켜져 있다
(cd ../docker && docker compose up -d neo4j)               # 끄기: docker compose stop neo4j
python tools/knowledge_graph.py load                      # 처음과 knowledge.yaml을 고친 뒤
python tools/knowledge_graph.py find "마실 거"
python tools/knowledge_graph.py state 충전기 plug plugged   # 지금 상태 기록 (plugged | unplugged)
python tools/knowledge_graph.py plan 충전기
```

- 그림으로 보기: http://localhost:7474, 사용자 `neo4j`, 비밀번호는 `.env`. 조회문 `MATCH p=(:Item)-[*1..3]->() RETURN p`
- 원본은 `scene_graph/knowledge.yaml`이다. 고친 뒤 `load`하면 다시 만들어지고, 기록해 둔 지금 상태는 남는다. 브라우저에서 직접 고친 물건 지식은 `load` 때 사라진다
- 결과: `ok`, `needs_check`(내용물이나 꽂힘 여부를 모르거나 오래됨), `conflict`(필요와 금지가 겹침), `unknown_item`, `unavailable`(Neo4j 꺼짐). `ok`가 아니면 동작을 고르지 않는다
- 비밀번호는 처음 켤 때 데이터에 저장된다. 나중에 `.env`만 바꾸면 로그인되지 않는다
- 팀과 공유할 때: `.env`의 `NEO4J_BIND`와 `NEO4J_ADVERTISED`를 그 PC의 내부망 IP로 바꾸고 다시 `up -d`. 다른 PC는 환경변수 `NEO4J_URI=bolt://<IP>:7687`. Docker가 연 포트는 ufw 규칙을 우회할 수 있고, 접속한 사람은 모두 수정할 수 있다

## 개인 개발 영역

- `config/config.yaml`은 이 폴더의 실험 전용이다. 팀 설정과 로봇 제어 코드는 불러오지 않는다.
- `datasets/`, `models/`, `results/`, `.venv/`는 로컬에만 둔다. 개인 데이터에는 식별 가능한 화면이나 환자 정보를 포함하지 않는다.
- `calibration/`, `experiments/`는 후속 작업용 빈 폴더다. 이 프로젝트의 작업 기록은 팀 저장소의 `work_logs/`에 남긴다.
- 개인 테스트와 팀 테스트는 분리되어 있다. 팀 테스트는 `ros2_ws/src/bedside_robot/handover/`에서 `env -u PYTHONPATH ../../../../vision/.venv/bin/python -m pytest -q tests`로 실행한다 (팀 기준 환경은 venvs/bedside).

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
