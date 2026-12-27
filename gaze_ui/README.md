# 시선으로 물건 고르기

> 2026-12-24: 로봇 서버는 `ros2_ws/src/bedside_robot/handover/`에서 실행한다 (그 폴더의 README). 아래 `tools/...` 경로는 그 폴더 기준이다.

> 2026-12-23: 저장소 구조가 바뀌어 이 문서의 `tools/`, `leash_arm/`, `tests/`, `config.yaml` 경로는 `ros2_ws/src/bedside_robot/handover/` 폴더 안에 있다. 로봇 쪽 명령은 `cd ros2_ws/src/bedside_robot/handover` 후 실행한다.


환자 앞 노트북이 화면 표시와 시선 추적을 맡고, 고른 물건 이름만 로봇으로 보냅니다.

## 웹 화면으로 실행 (권장)

```bash
./run_web.sh          # 브라우저가 자동으로 열림 → http://127.0.0.1:5000
```

시작할 때 **장치 검사**를 하고 엔진을 고릅니다 (터미널에 결과가 나오고, 대시보드 위쪽 표시에 `GPU · …` 또는 `CPU`).
- NVIDIA GPU + onnxruntime-gpu(`./setup_gpu.sh`로 설치)가 있으면 **kkrausse**
- 아니면 **eyetrax**. kkrausse가 켜지지 않거나 GPU를 못 쓰면(CPU로는 한 장에 2초 넘게 걸림) eyetrax로 바꿔 진행
- `run_web.sh`는 `~/gaze_gpu_env`가 있으면 그것을, 없으면 `~/gaze_env`를 씁니다. 직접 고르려면 `--engine eyetrax|kkrausse|unigaze`
- 장치 검사만 해 보기: `python web/device.py`

대시보드에서 순서대로 **시선 보정 → 정확도 테스트 → 물건 등록 → 환자 화면 시작**.
보정, 테스트, 환자 화면은 전체 화면으로 열리고 `ESC`로 대시보드에 돌아옵니다.
웹 화면과 터미널 스크립트는 카메라를 같이 못 쓰니 하나만 켜세요.

자세 변화 대응:
- **보정**은 편한 자세(9점) → 머리를 왼쪽으로 5~10cm(5점) → 오른쪽으로(5점), 약 45초. 머리 위치·거리·방향을 함께 배워서 몸이 조금 움직여도 덜 틀어집니다.
- **쓰면서 보정**: 환자 화면에서 물건을 고르고 "예"로 확정하면, 그 물건을 보던 눈 데이터를 학습에 더합니다. 쓸수록 지금 자세에 맞춰져요.
- **고개 돌림 보정 (kkrausse)**: kkrausse는 보정에 3단계가 더 붙어요 (고개를 왼쪽·오른쪽으로 살짝 돌림, 턱을 살짝 당김. 코끝이 화면 가장자리를 향할 정도, 약 15°). 모델 출력에 머리 방향·위치를 붙여 학습해서 그 범위 안에서는 고개를 돌려도 시선이 덜 어긋납니다. 보정은 약 1분 45초. 이전 kkrausse 보정은 특징이 바뀌어서 다시 해야 해요.
  머리 방향 값은 서버에서 한 번 걸러서(떨림 필터) 시선 점이 더 떨리지 않게 했어요.
- **자세 경고**: 보정 때 자세 범위를 크게 벗어나면 화면 아래에 이유(가까워요, 옆으로 갔어요 등)가 뜹니다.

### 비교 테스트 (엔진 비교용, 약 1분 30초)
**정확도 테스트**는 화면 12칸(4×3)에서 초록 점 칸을 1초 바라보기를 24번(칸마다 2번, 섞어서) 합니다. 약 1분, 목표 90%(22/24) 이상.
끝나면 칸별 결과(초록 2/2 · 노랑 1/2 · 빨강 0/2)로 약한 자리를 보여 줍니다. 예전 기록(4칸 × 20번)도 같은 90% 기준으로 봅니다.

숫자로 더 자세히 비교하려면 대시보드 **비교**를 누르면 네 단계를 차례로 잽니다.
환자 화면과 같은 필터를 거친 시선 점으로 재고, 테스트 중에는 쓰면서 보정을 하지 않습니다.

| 단계 | 하는 일 | 지표 (좋은 쪽) |
|---|---|---|
| 1 | 점 9개(화면 15·50·85%)를 차례로 봄. 점마다 1초 기다린 뒤 1.5초 잼 | **시선 오차**: 목표와 거리의 중앙값, 화면 대각선 대비 %와 px (작게) · **흔들림**: 한 점을 볼 때 떨림 RMS (작게) · **9칸 맞힘** (크게) |
| 2 | 가운데 점을 보다가 눈을 감았다 뜨기 3번 | **깜빡임 뒤 다시 잡힘**: 뜬 뒤 깜빡이기 전 자리(대각선 5% 안)로 돌아와 0.2초 머물기까지 (작게, 3초 넘으면 실패) · **가장 크게 튐** (작게) |
| 3 | 6칸 중 초록 점 칸을 설정의 응시 시간만큼 봄, 6번 | **응시 선택** 성공 수 (크게) · 평균 걸린 시간 (작게, 화면 전환 뒤 1초 무시 포함) |
| 4 | 머리를 왼쪽이나 오른쪽으로 10cm 옮기고 점 5개 | **자세 바꾼 뒤 오차** (작게) |

결과는 `gaze/models/<엔진>/status.json`의 `last_bench`(엔진 비교 표)와 `bench.jsonl`(모든 기록, 숫자만)에 남습니다.
엔진끼리 비교할 때는 같은 모니터, 같은 자리, 같은 조명, 같은 설정(떨림 줄이기, 응시 시간)으로 하세요. 흔들림은 떨림 줄이기 설정에 따라 달라지니 기록에 설정값도 같이 남깁니다.

시선이 어긋날 때:
- **위치 맞추기** (대시보드 또는 환자 화면 `R`): 지금 자세에서 점 5개, 약 15초. 그 자세 데이터를 보정에 더합니다.
- **다시 보정** (`보정하기` 또는 환자 화면 `C`): 자세나 노트북 위치가 바뀌었을 때.
- **초기화**: 저장된 보정을 모두 지우고 처음부터.
- 시선 점이 떨리면 설정의 **시선 떨림 줄이기**를 강하게.

## 4080 PC(우분투)로 옮겨서 최신 시선 엔진 비교하기

엔진 여섯 가지를 같은 화면·같은 보정 방식으로 비교합니다. 보정과 정확도 기록은 엔진마다 따로 저장돼요.

| 엔진 | 설명 | 장치 |
|---|---|---|
| `eyetrax` | 지금까지 쓰던 방식 (눈 주변 점 + 머리 자세) | CPU |
| `unigaze` | UniGaze-H, WACV 2026. 얼굴 영상 → 3D 시선 방향 | GPU |
| `kkrausse` | kkrausse/gaze-nc (Sapiens2 기반). 보정 점을 직접 기억, 웹캠 보정 후 약 1.9° | GPU |
| `gazetorch_mobilenet` | GazeTorch MobileNet (2026, arXiv 2603.26945). 15MB, 범용 정확도가 UniGaze-H에 가깝다고 보고 | CPU |
| `gazetorch_vit` | GazeTorch ViT-B/16 (같은 논문의 큰 모델, 344MB) | GPU |
| `gaze3d` | Gaze3D GaT (CVPR 2025, Swin3D). 머리 영상 → 3D 시선. 고개를 많이 돌려도 강함 (Gaze360 학습이라 정면 정밀도는 낮을 수 있음) | GPU · **실제 물건용** |
| `mobilegaze` | MobileGaze (yakhyo/gaze-estimation, MIT). Gaze360(사람이 주변 사물을 보는 영상)으로만 학습, 10MB. 노트북 CPU 약 9장/초 | CPU · **실제 물건용** |

**화면용과 실제 물건용의 차이**: 화면 보기는 시선이 노트북 화면 안(작은 각도)에 머물고, 실제 물건 보기는 책상을 내려다보거나 옆을 크게 봅니다.
`mobilegaze`·`gaze3d`는 그런 장면(Gaze360·GazeFollow)으로 학습한 모델이라 실제 물건 모드(`run_real.sh`)에 맞습니다.

**웹에서 엔진 바꾸기**: 대시보드 **엔진 비교**에 엔진 목록이 있어요. `이걸로 쓰기`를 누르면 서버를 끄지 않고 바뀝니다.
처음 고른 엔진은 모델(과 연구 코드)을 `gaze/models/hf`에 내려받아요. 설치가 안 된 엔진은 이유가 나오고 버튼이 막혀요.
보정·비교 기록은 엔진마다 따로라, 엔진을 바꿔 가며 **보정 → 비교 테스트**를 하면 표에 나란히 쌓입니다.
GazeTorch 체크포인트는 모델 객체를 통째로 저장한 파일이라, 모델 클래스와 텐서 말고는 못 만들게 막고 불러옵니다.
새 엔진 세 개는 모두 비상업 라이선스예요. GazeTorch 코드 저장소에는 라이선스 표시가 없어요 (내려받아 쓰기만 하고 저장소에 넣지 않음).

1. 이 폴더(`2_R_D2`)를 PC로 복사 (`gaze/models/hf` 는 빼도 됨)
2. PC에 얼굴용 웹캠(모니터 위 가운데)과 책상용 C270, 모니터 연결
3. 설치 (한 번만): `./setup_gpu.sh`
4. 카메라 확인: `v4l2-ctl --list-devices`. 이름이 다르면 환경변수로 지정
   `GAZE_FACE_CAM=0 GAZE_DESK_CAM=2 ./run_gpu.sh --engine kkrausse` (번호 또는 이름 일부)
5. 엔진마다: `./run_gpu.sh --engine <엔진>` → 대시보드에서 **보정하기 → 정확도 테스트 → 비교** → 대시보드 **엔진 비교** 표 확인

처음 실행할 때 모델을 내려받아요 (kkrausse 약 0.7GB, UniGaze-H 수 GB).
옵션: `--unigaze-model unigaze_b16_joint`(가벼운 UniGaze), `--kk-repo kkrausse/gaze`(4점 보정 최신판), `--kk-precision fp32`, `--focal 0.8`(얼굴 카메라 초점거리/가로).
두 최신 모델은 **비상업 라이선스**예요 (포트폴리오 용도는 가능).

## GPU 노트북에서 시선 계산 (책상 카메라는 이 PC, 나머지는 GPU 노트북)

GPU 모델(`kkrausse`·`unigaze`·`gazetorch_vit`·`gaze3d`)을 시험할 때. **얼굴 카메라·화면·시선 추적과 계산은 모두 GPU 노트북**에서 하고,
이 PC는 **책상 카메라(C270) 영상만** 보냅니다.

```
 이 PC                                   GPU 노트북 (환자 앞)
 C270 → cam_stream.py :8770 ── 망 ──▶   GAZE_DESK_CAM=http://<이PC>:8770/desk.mjpg
                                         얼굴 카메라(내장) + 화면 + 시선 계산(GPU)
```

`cam_stream.py`는 저장소의 `backend/`에 있습니다.

처음 한 번 (GPU 노트북): 저장소 받기 → `./setup_gpu.sh`

1. 이 PC: 책상 영상 보내기. 토큰은 아무 값이나 정해서 양쪽에 같게 (같은 망의 다른 사람이 못 보게)
   ```bash
   cd ~/2_R_D2 && CAM_TOKEN=<정한값> backend/run_cam_stream.sh --host 0.0.0.0
   ```
   이 PC 주소: `hostname -I`
2. GPU 노트북: 받아서 실행
   ```bash
   cd ~/2_R_D2/gaze_ui
   export GAZE_DESK_CAM=http://<이PC주소>:8770/desk.mjpg GAZE_CAM_TOKEN=<같은값>
   ./run_gpu.sh --engine gaze3d          # 웹: 물건 등록, 화면 모드 보정·테스트, 엔진 비교
   ./run_real.sh --engine gaze3d --setup --dots   # 실제 물건 모드: 책상 점 찍기 → 책상 점 보정 → 점 시험
   ```
   얼굴 카메라가 안 잡히면 `GAZE_FACE_CAM=0`(번호)이나 `GAZE_FACE_CAM="카메라 이름 일부"`를 더 붙입니다 (`v4l2-ctl --list-devices`).

- 웹에서 등록한 물건, 책상 점, 보정은 **GPU 노트북의** `gaze/models/`에 저장됩니다 (이 PC 것과 따로).
- 받는 쪽은 최신 한 장만 들고 있어서 느려도 지연이 쌓이지 않습니다 (가짜 영상 시험: 30장/초를 8장/초로 읽어도 늦음 0장).
- 영상은 어느 쪽에도 저장하지 않습니다. 이 PC 안에서만 열고(`--host` 없이) SSH 터널(`ssh -L 8770:127.0.0.1:8770 이PC`)로 이어도 됩니다 (이 PC에 openssh-server 필요).
- 얼굴 카메라도 이 PC에서 보내야 할 때: `--cams desk,face`, 받는 쪽 `GAZE_FACE_CAM=http://<이PC>:8770/face.mjpg`.

## 실제 물건 시선을 로봇("저거 줘")에 보내기
로봇 PC에서 `tools/robot/gaze.sh` (docs/SETUP.md "시선"). `gaze_real.py --publish`를 아래 설정으로 켠다. 로봇을 부르지 않고 보는 물건 이름과 시선 직선만 gaze 노드로 보낸다.
- `--engine gazetorch_vit --seg rfdetr`: 등록한 상자 대신 학습한 검출기로 물건을 찾는다 (`--seg`를 비우면 전과 같이 등록한 상자)
- 켤 때 책상 가운데 점(5번)으로 맞춘다 (`--no-align`으로 끔). 가운데 점이 물건에 가려졌으면 건너뛰고 알린다. 8도 넘게 어긋나면 고치지 않는다 (C 키도 같음)

## 구조

```
2_R_D2/
├── gaze/
│   ├── common.py          # 얼굴 좌우반전 + 보정 불러오기 (공용)
│   ├── gaze_select.py     # 4칸 화면: 보정, 정확도 테스트
│   ├── desk_select.py     # 책상 카메라 화면: 물건 3초 응시 → 예/아니요
│   ├── two_cams.py        # 카메라 번호 확인
│   └── models/            # gaze_model_flip.pkl, desk_items.json (자동 생성)
├── web/
│   ├── app.py             # 카메라 + 시선 추적 서버 (Flask)
│   ├── engines.py         # 시선 엔진: eyetrax / UniGaze / kkrausse
│   └── static/            # index.html, style.css, app.js
├── robot/                 # 손목 D435: 이름 받아 물건 찾기 (다음 단계)
├── safety/                # 고정 웹캠: 손 감지 (다음 단계)
├── run_web.sh             # 웹 화면 실행 (노트북)
├── setup_gpu.sh / run_gpu.sh  # 4080 PC 설치 / 실행
├── run_calib_test.sh      # 보정 + 정확도 20회
├── run_select.sh          # 4칸에서 고르기
├── run_desk.sh            # 책상 화면에서 고르기
├── run_real.sh            # 실제 물건을 바라봐서 고르기 (gaze/gaze_real.py, gaze_desk.py)
├── run_fetch.sh           # 시선으로 고른 물건을 ACT로 건네기 웹 (web/fetch_app.py, flow.py, confirm.py, desk_seg.py, mock_robot.py)
└── requirements.txt
```

## 터미널로 실행 (예전 방식)

```bash
./run_calib_test.sh   # 보정하고 정확도 재기 → "정확도: ?/20"
./run_desk.sh --setup # 책상 사진에서 물건 위치 등록 (책상 카메라 옮길 때마다)
./run_desk.sh         # 책상 화면에서 물건 3초 응시 → "이걸 가져다드릴까요?" → 예/아니요
```

책상 카메라를 뒤집으려면 이 PC의 `gaze/models/desk_cam.json`에 `{"flip": "v"}` (v 상하, h 좌우, 180 둘 다)를 두거나 `GAZE_DESK_FLIP=v`. 웹 물건 등록·실제 물건 모드·영상 보내기가 모두 같은 설정을 씁니다. 바꾸면 책상 점과 물건 등록을 다시 하세요.

카메라는 번호가 아니라 이름(LG Camera, C270)으로 찾습니다. 재부팅하면 번호가 바뀌기 때문이에요. [gaze/common.py](gaze/common.py)에서 바꿀 수 있습니다.

직접 실행하려면:

```bash
source ~/gaze_env/bin/activate
python gaze/gaze_select.py --calib --test
python gaze/gaze_select.py
```

- 처음 한 번은 얼굴 인식 모델을 내려받으니 인터넷이 필요합니다.
- 보정 중에는 ESC를 누르지 마세요. 끝낼 때만 ESC.
- 화면에서 50~60cm 거리, 얼굴 앞쪽을 밝게, 보정 뒤에는 노트북과 머리를 되도록 움직이지 않기.

## 하드웨어 역할

| 장치 | 역할 |
|---|---|
| 노트북 내장 웹캠 | 화면 표시 + 시선 추적, 고른 이름만 로봇으로 전송 |
| 손목 D435 | 이름을 받아 실제 물건을 찾고 위치 측정 |
| 고정 웹캠 1대 (추가 필요) | 로봇 주변에 손이 들어오는지 감시 |

## 로봇 연결 ("예" → 로봇이 집어서 손에 건네줌)

    GAZE_ROBOT_URL=http://127.0.0.1:8765 ./run_gpu.sh --engine kkrausse

로봇 PC에서 `python tools/serve_robot.py`가 켜져 있어야 합니다. 환자 화면에는 진행 상황과 빨간 **멈춤** 버튼
(0.8초 바라보기 · 클릭 · Space)이 나옵니다. 자세한 순서와 안전 수칙: `../docs/GAZE_HANDOVER.md`

## 실제 물건을 바라봐서 고르기 (화면 없이, 휴지 전달)

환자가 화면 대신 **책상 위 실제 휴지**를 3초 바라보면 "휴지, 이걸 가져다드릴까요?"라고 묻고,
책상에 세워 둔 **예 / 아니오 카드**를 바라봐서 답합니다. "예"면 웹 화면과 같은 로봇 서버로 "휴지"를 보냅니다.
화면을 보고 고르는 웹 방식은 그대로 있습니다 (백업 브랜치 `backup/gaze-screen-20261223`).

시선 엔진은 기본이 `mobilegaze_resnet34`(CPU, 실제 물건용, Gaze360 오차 11.33°)이고 `--engine gazetorch_mobilenet`(CPU), `--engine mobilegaze`(작고 빠름), `--engine eyetrax`(예전 방식), `--engine gaze3d`(GPU)로 바꿀 수 있습니다. 엔진마다 보정을 따로 저장합니다.

1. 웹 화면(`./run_web.sh`) → 물건 등록에서 C270 사진 위에 **휴지** 상자를 그려 등록하고 웹 화면을 끕니다 (카메라를 같이 못 씀).
2. 책상에 점 9개를 붙이고 1번 자리에 "예", 3번 자리에 "아니오" 카드를 세웁니다 (기본 가로 60 × 세로 30cm, 번호는 [gaze/gaze_real.py](gaze/gaze_real.py) 맨 위).
3. 처음: `./run_real.sh --setup --calib --test` (C270 화면에서 1·3·9·7번 점 클릭 → 9점 시선 보정 → 정확도)
4. 로봇 PC에서 `python tools/serve_robot.py --pick-only`를 켭니다 (사람이 직접, 비상정지 옆에서).
5. `GAZE_ROBOT_URL=http://127.0.0.1:8765 ./run_real.sh` → SPACE로 시작

로봇이 움직이는 동안 **S 또는 SPACE = 바로 멈춤**, ESC = 멈추고 끝냄. 이 멈춤은 물리 비상정지를 대신하지 않습니다.
뽑은 휴지는 그리퍼 끝을 아래에서 위로 살짝 밀면(약 3N) 놓고, 그 뒤 로봇 터미널에서 직원이 Enter를 눌러야 다음 선택을 받습니다.
화면 왼쪽은 책상, 오른쪽은 얼굴 카메라(거울처럼, 테두리 초록 = 시선 잡힘 · 노랑 = 눈 감음 · 빨강 = 얼굴 없음, 저장 안 함)이고 1.4배로 키워 보여 줍니다. 얼굴을 빼려면 `--no-face-view`(이때 1.8배).
이전 설명: 화면은 카메라 640×480을 1.8배로 키워 보여 줍니다 (`--zoom 1.5`처럼 바꿈. 카메라·물건 좌표는 그대로).
보정 파일은 `gaze/models/gaze_real_model.pkl`, `gaze_real_setup.json` (얼굴 영상은 저장하지 않음).

## 시선으로 고른 물건을 ACT로 건네기 (웹, 기본 모의)

웹 [시작] → 책상 웹캠에서 물건 윤곽 찾기 → `gazetorch_vit`로 3초 응시해 고르기 → "이걸 가져다드릴까요?" → 예/아니오 카드 응시
→ "예"일 때만 로봇 서버로 보냄 → 학습한 ACT(`tissue-act`)로 티슈를 뽑아 건네줄 곳(`give.xyz`)에서 들고 기다림 → 위로 3N 당기면 놓음 → 홈.
"아니오"·무응답이면 로봇에 아무것도 보내지 않고 다시 고르기로 돌아간다. **실물 미검증.**

```
 GPU PC (환자 앞)                                         로봇 PC
 얼굴 웹캠 + 책상 웹캠(C270)                               tools/act/fetch_server.py  (기본 모의, --real일 때만 팔이 움직임)
 ./run_fetch.sh --robot http://<로봇PC>:8765  ── /fetch, /stop, /state ──▶  ACT 뽑기(act_run.py) + 건네기(give.py)
```

1. 처음 한 번 (GPU PC): 책상 점과 시선 보정. 실측값 `--grid 45 45 --eye 55 60` (60x30은 틀린 값). 웹과 동시에 켜지 않는다
   ```bash
   ./run_real.sh --engine gazetorch_vit --setup --calib --grid 45 45 --eye 55 60
   ```
2. 모의로 화면 흐름 보기 (로봇 서버 없이, 화면 안의 가짜 로봇): `./run_fetch.sh` → http://127.0.0.1:5001
3. 로봇 서버 모의(가짜 팔이지만 건네기 경로 검사는 실제 코드): 로봇 PC에서 `python tools/act/fetch_server.py`, GPU PC에서 `./run_fetch.sh --robot http://...:8765`
   (다른 PC면 양쪽에 같은 토큰: 로봇 PC `ROBOT_TOKEN=...`, GPU PC `GAZE_ROBOT_TOKEN=...`, 로봇 서버는 `--host 0.0.0.0`)
4. 실제 팔: 로봇 PC에서 사람이 직접 `python tools/act/fetch_server.py --real` (브링업과 `bedside_vla/policy_server.py`를 먼저). 비상정지 옆에서

- 안내 음성 `--voice`: `edge`(기본, Microsoft 신경망 음성 `ko-KR-SunHiNeural`, 팀 음성 노드와 같은 목소리) / `browser`(브라우저 음성만).
  edge는 인터넷이 필요하고 안내 문장이 Microsoft 서버로 간다 (고정 문구와 물건 이름만, 개인정보 넣지 않음). 못 만들거나 3초 안에 소리가 안 나면 브라우저 음성으로 읽는다. 만든 소리는 메모리에만 둔다. 패키지 `edge-tts==7.4.2`
- **시작할 때 시선 맞추기:** [시작]을 누르면 "책상 가운데 점을 봐 주세요"라고 하고, 안내 뒤 2초 가만히 보면 어긋난 만큼 맞춘다. 사람이나 자세가 바뀌어도 9점 보정을 다시 시키지 않으려는 것 (2026-12-26 사용자 결정)
  - 가운데 점(5번)은 물건으로 가리지 않는다. 찾은 물건이 가리고 있으면 시작하지 않고 옮겨 달라고 한다. 맞춘 값은 저장하지 않고 시작할 때마다 새로 잰다
  - 8도 넘게 어긋나면 고치지 않고 멈춘다. 웹캠이나 책상이 움직였으면 9점 보정(1번)을 다시 한다
  - 가운데 점이 아니라 8도 안의 다른 곳을 가만히 보면 잘못 맞춰질 수 있다. 그래서 예/아니오 확인은 그대로 둔다
  - 8도·3초·2초는 임시값이고 실제 얼굴로는 확인하지 않았다. 끄기: `./run_fetch.sh --no-align`
  - 2초 동안 시선이 8장 이상 필요하다 (초당 약 5장 이상). GPU에서는 충분하고, CPU에서 gazetorch_vit(초당 3~4장)는 못 맞춘다
- **고개짓 예/아니오 `--nod`:** 고개를 두 번 끄덕이면 예, 저으면 아니오 (카드도 그대로 받는다). 기준은 `web/confirm.py` 맨 위의 임시값이고 실제 얼굴로 확인하지 않았다. 그래서 `--robot`과 함께 쓰면 켜지지 않는다
- 물건 찾기 `--seg`: `rfdetr`(기본, 학습한 RF-DETR `objects-rfdetr`) / `manual`(웹에서 손으로 그린 상자) / `yoloe`(학습 안 함) / `trained:<폴더>`.
  폴더는 `GAZE_SEG_RUN` → `vision/models/objects-rfdetr_v2`(MLflow에서 받은 것) → `vision/runs/detect/`의 가장 새 `*_rfdetr_*`. 기준값 0.75 (vision 담당 검증 사진 제안). 필요한 패키지 `rfdetr==1.14.0`
  RF-DETR은 손목 D435 사진으로만 학습했고 책상 웹캠에서는 채점하지 않았다. 채점·재학습은 vision 담당
- 로봇 쪽 출발 전 갑 확인도 같은 RF-DETR (`act.yaml`의 `fetch.detector`, 기준 0.75)
- 배운 모델이 있는 물건만 가져온다 (`bedside_robot/config/act.yaml`의 `fetch.items`, 지금은 휴지뿐). 다른 물건은 거부하고 명령을 내지 않는다
- 로봇은 손목 카메라로 갑을 다시 찾는다 (책상 웹캠은 무엇을 골랐는지만 정함. ACT·검출기는 손목 카메라로 학습)
- [중지] 버튼·Space: 실행 중이면 로봇 서버에 멈춤을 먼저 보낸다. 화면이 로봇 서버를 2초 넘게 안 물으면 로봇 서버가 스스로 멈춘다. **비상정지 버튼을 대신하지 않는다**
- 사람 감시(HumanState)는 쓰지 않는다 (2026-12-24 사용자 결정, `fetch_server.py`의 `HumanGuard` 자리만 있음).
- 건네줄 곳 `[0.45, -0.25, 0.25]m`(-y 쪽, 관절 범위 검사를 계산으로 통과)와 위로 당기는 힘의 부호는 ★확인 전. 실물에서 느린 속도로 먼저 확인한다
- 얼굴 영상은 메모리에서만 쓰고 저장하지 않는다
- 시험 (장비 없이): `cd gaze_ui && ~/gaze_env/bin/python -m pytest -q tests`, 로봇 쪽 `tools/tests/test_fetch_server.py`, `bedside_robot/test/test_give.py`

## 다음 단계

정확도 테스트 90% 이상(12칸 22/24)을 유지. 낮으면 칸 수를 줄이거나 보정 방식 변경.
