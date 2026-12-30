# 환경 설정

## 가상환경
저장소 최상위에서 만든다. `--system-site-packages`는 ROS의 `rclpy`를 함께 쓰기 위한 것이다.

    python3 -m venv --system-site-packages venvs/bedside
    venvs/bedside/bin/pip install -r venvs/bedside.requirements.txt
    source venvs/bedside/bin/activate

환경이 늘면 `venvs/<이름>.requirements.txt`를 하나씩 추가한다. 환경 폴더는 git에 올리지 않는다.

## 인터페이스 빌드
    cd ros2_ws
    source /opt/ros/jazzy/setup.bash
    colcon build --packages-select bedside_interfaces
    source install/setup.bash
    ros2 interface package bedside_interfaces

colcon은 저장소 최상위에서 돌리지 않는다.

## 가짜 장비로 실행 (실제 로봇은 움직이지 않음)
저장소 최상위에서 빌드한 뒤 터미널 두 개로 한다.

    (cd ros2_ws && source /opt/ros/jazzy/setup.bash && colcon build)
    source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
    ros2 launch bedside_bringup mock.launch.py          # 터미널 1
    ros2 run bedside_bringup fake_inputs                # 터미널 2 (source 먼저): 물 줘, 응, 멈춰, 아파, 되돌려줘
                                                        # 시선: "보기 water"를 치고 2초 뒤 "저거 줘"

## 목소리 확인 (등록한 사람의 말만 받기)
준비, 등록, 켜기, 자주 거부될 때는 [VOICE_ID.md](VOICE_ID.md).

## 음성 요청을 로봇 서버까지 (모의)
음성으로 온 전달을 시선 화면과 같은 로봇 서버(`tools/act/fetch_server.py`)가 집어서 건네게 한다. 터미널 세 개:

    python tools/act/fetch_server.py                    # 터미널 1 (모의, 장비를 안 움직인다)
    ros2 launch bedside_bringup mock.launch.py arm:=fetch    # 터미널 2
    ros2 run bedside_bringup fake_inputs                # 터미널 3: 물 줘, 응

건넨 뒤 `되돌려줘`, `응`을 치면 받은 사람이 다른 자리에 내려놓은 것으로 치고 원래 자리에 돌려놓는다. 시선 화면에서는 [되돌리기] 버튼이다.
`휴지 가까이 놔줘`, `응`을 치면 휴지 상자를 환자 쪽으로 민다 (폭 12cm라 그리퍼로 잡지 못한다). 한 번 밀 때마다 홈에서 다시 재고, 끝까지 가는 길이 없으면 출발하지 않는다. 옮길 자리와 힘은 `top.yaml`의 `tissue_box`에 있고, 실제 팔은 `approved: true`로 바꾸기 전에는 거부한다.

### 충전기 어댑터를 멀티탭에 꽂기 (기본은 꺼짐, 실물 미확인)

켜면 `충전기 줘`에 어댑터를 먼저 꽂고 충전선 끝을 건넨다. 검출기가 세운 어댑터를 잘 못 찾으므로 자리를 한 번 재어 둔다.

1. 거치대와 멀티탭을 테이블에 고정한다. **멀티탭의 전원을 뺀다.** 충전선 끝은 거치대와 멀티탭 구멍에서 6cm 넘게 떨어뜨린다.
2. `tools/probe/plug_points.py holder`, `socket`으로 자리를 재어 `top.yaml`의 `adapter.plug`에 적는다 (로봇을 움직이지 않는다. 팔은 사람이 손으로 끈다).
3. `python tools/probe/plug_points.py --check`로 길이 있는지 본다.
4. 크기와 힘을 확인하고 `approved`와 `use`를 `true`로 바꾼다. `push_n`은 사람 근처 한계인 8N으로 두었다. 실제 콘센트에 모자라면 힘을 재어 본 뒤 사람이 정한다.

켜기 전에 꽂기만 따로 시험한다 (사람이 비상정지 옆에서, 테이블 근처에 아무도 없을 때). 순서대로 하고, 앞의 것이 되기 전에 다음으로 가지 않는다. 모두 `tools/robot/arm_run.sh`로 켠다 (노트북에서는 `arm_run_laptop.sh`).

| 순서 | 명령 | 하는 일 |
|---|---|---|
| 1 | `tools/act/plug_push.py --check`, 그 뒤 옵션 없이 | 손으로 반쯤 꽂은 어댑터를 곧게 눌러 깊이마다 힘을 잰다. 거치대도 잰 자리도 필요 없다. 기본 8N, 팀이 정하면 `--limit 15`까지. `--top`은 잡지 않고 닫은 손가락으로 위에서 25N까지 (멀티탭 근처에 손이 없을 때만). 덜 들어가면 `--top --sides`로 양쪽을 번갈아. 안 쓸 때는 `--home`으로 처음 위치에 둔다 |
| 2 | 위의 2~3번 (자리 재기) | `approved`만 `true`로. `use`는 `false`로 둔다 |
| 3 | `tools/act/plug_trial.py --check`, `--hold` | 거치대에서 집어 들었다가 도로 놓기. 거치대 자리를 재지 않고 카메라로 찾으려면 `--see --hold` (먼저 `--check`를 붙여서) |
| 4 | `tools/act/plug_trial.py` | 기존 방식으로 꽂기 |
| 4-1 | `tools/act/plug_trial.py --press --check`, `--press` | 집기 → 가운데 구멍에 덮개에 막힐 때까지 넣기 → 놓기 → 손가락을 닫고 위에서 30·35·38·40N으로 누르기 → 홈. 충돌 감도 축소 영역을 켠 동안만. `--rl`을 붙이면 구멍 찾기만 모델이 한다 |
| 5 | `tools/probe/wrench_sign.py` | 로봇을 움직이지 않는다. 토크의 부호와 기준점. 2026-12-29에 확인하지 못해 모델에 토크를 넣지 않는다 (`plug.torque: false`). `true`로 바꾸려면 맞다고 나와야 한다 |
| 6 | `tools/act/plug_trial.py --rl` | 강화학습 모델(`plug-ppo` v1, 사용 승인 전)로 꽂기. 4-1번처럼 `--press`를 같이 쓴다. 비교할 때는 두 방식에 같은 `--off X Y`(mm) |
| 7 | `tools/act/plug_trial.py --report` | 두 방법의 성공, 시간, 힘을 비교 |
| 8 | `tools/act/plug_pull.py --check`, 옵션 없이 | 꽂힌 충전기 뽑기: 잡고 10·15·20·25·28N으로 하나씩 물으며 곧게 당긴다. 실제 힘은 30N쯤까지 (뽑을 때만, 2026-12-29 사용자 결정). 빠지면 든 채로 홈, 안 빠지면 놓고 홈. 거치대에 도로 넣지는 않는다. 충돌 감도 축소 영역의 바닥을 70mm로 낮춰 켠 동안만 (잡는 높이가 약 80mm다). 실물 2 / 2 빠짐 (23N은 멀티탭을 손으로 누른 채, 21N은 테이프로만 고정), 든 채로 홈 1회 |

물건이 테이블에 없거나 원래 자리에 다른 것이 있으면 이유를 말하고 움직이지 않는다. 휴지는 되돌리지 않는다. 기준값은 `act.yaml`의 `fetch.undo`.

환자 카드, 사람 감시, 정지 유지는 robot 노드가 그대로 본다. 서버 주소와 물건 이름은 `common.yaml`의 `fetch_link`.
실제 팔은 아래 "실제 로봇"을 본다.

## 시선 화면에서 manager로 (2026-12-29, 실제 로봇 미확인)
`gaze_ui` 화면을 환자 화면으로 쓴다. 확인한 뒤 "○○ 줘"와 "응"을 manager에 보내고, 환자 카드·안전 판단은 그대로 거친다. 도메인은 60(실제 로봇)이고, 모의는 `ROS_DOMAIN_ID=77`을 준다.

모의:
```
# 터미널 1
cd ros2_ws && source /opt/ros/jazzy/setup.bash && source install/setup.bash
ROS_DOMAIN_ID=77 ros2 launch bedside_bringup mock.launch.py
# 터미널 2 (저장소 맨 위). 가짜 물건과 사람 감시 신호
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
ROS_DOMAIN_ID=77 ros2 run bedside_bringup fake_inputs
# 터미널 3 (저장소 맨 위). 실제 시선은 GPU 환경에서, --mouse를 빼고
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
ROS_DOMAIN_ID=77 venvs/gaze/bin/python gaze_ui/web/fetch_app.py --manager --mouse
```
실제 로봇 (**사람이 비상정지 옆에서 직접 실행.** 아래 "실제 로봇" 절의 준비를 먼저 하고, 로봇 서버와 `real.launch.py`를 켠 뒤, 저장소 맨 위에서):
```
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
ROS_DOMAIN_ID=60 venvs/gaze/bin/python gaze_ui/web/fetch_app.py --manager
```
- 화면이 3초 넘게 조용하면 진행 중인 일을 `Emergency STOP`으로 세운다. 화면 프로그램 자체가 죽으면 못 막는다.
- 답은 예/아니오 카드 응시뿐이다 (고개짓·음성 답은 끔). 되돌리기는 아직 안 된다. 물 따르기 대신 병을 가져다준다.

## 환자 화면 (실제 로봇)

    pm2 start backend/ecosystem.config.js --only bed-screen      # http://192.168.1.5:8000, --touch safe

`safe`는 취소·아니오·멈춤·간호사만 누를 수 있다. 물건과 "예"까지 누르려면 **사람이 비상정지 옆에서** `pm2 stop bed-screen` 뒤 터미널에서 직접 켠다. 누르면 팔이 움직인다.

    venvs/bedside/bin/python backend/app/main.py --host 192.168.1.5 --touch all

## 환자 화면 (팔은 가짜)
    source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
    ros2 launch bedside_bringup mock.launch.py screen:=true            # store:=neo4j patient_id:=demo-02 도 됨
    ros2 run bedside_bringup fake_inputs                                # 터미널 2 (음성 생존 신호, "멈춰" 입력)
    # 브라우저: http://127.0.0.1:8000  (fake_inputs가 없으면 "음성이 안 들려요"로 보인다)

"멈춰" 뒤에는 정지가 유지된다. 다시 하려면 launch를 다시 켠다.

화면 위의 `시선 켬/끔`은 음성+시선과 음성만을 바꾼다 (입력을 켠 화면에서만, 눌러서). 끄면 눈으로 고르기와 "저거"의 책상 시선을 쓰지 않는다. 다시 켜면 처음은 항상 켬.

`시선 켬`이고 카메라 영상이 들어오면 대기·완료 화면은 물건 타일 대신 로봇 카메라를 보여 주고, 거기 보이는 물건을 고른다. 영상이 없으면 타일이 나온다. 모의에는 영상이 없어 타일이 나온다.

눈으로 고르기 (모의, `screen:=true`면 같이 켜진다. `venvs/gaze`와 얼굴 웹캠이 있어야 한다):

1. http://127.0.0.1:8000 을 열고 F11(전체 화면).
2. 위쪽 [시선] 칩을 눌러 "맞추기 시작" (약 45초).
3. 위쪽 큰 글씨를 0.5초 본 다음 타일을 3초(예·아니오 2초) 본다. [멈춤]은 1초.

설정은 `backend/config/backend.yaml`의 `gaze:`. `gaze_ui` 웹 화면과는 웹캠을 같이 못 쓴다.

카메라 없이 고르기 규칙만 볼 때는 `http://127.0.0.1:8000/#gaze=mouse` (마우스 위치를 시선으로 본다).

## DB의 환자 상태로 실행 (팔은 가짜)
`.env`에 `NEO4J_PASSWORD`가 있어야 하고 `neo4j` 드라이버가 필요하다 (`venvs/bedside.requirements.txt`).

    ros2 launch bedside_bringup mock.launch.py store:=neo4j                      # 환자 demo-01
    ros2 launch bedside_bringup mock.launch.py store:=neo4j patient_id:=demo-02  # 금식: "물 줘" → 거부 (간호사 호출은 "간호사 불러"라고 할 때)

주소는 `bedside_bringup/config/common.yaml`의 `db`, 바꾸려면 `.env`의 `NEO4J_URI`, `POSTGRES_HOST`.
시연 데이터는 12시간이 지나면 거부되므로 `tools/seed/demo_patients.cypher`를 다시 넣는다.

## Claude로 해석하기
`.env`의 `ANTHROPIC_API_KEY=` 뒤에 키를 넣고 실행한다 (패키지는 `venvs/bedside.requirements.txt`). 모델은 `common.yaml`의 `llm.claude_model`.

    ros2 launch bedside_bringup mock.launch.py llm:=claude

대기 중에 들은 문장과 물건 이름이 Anthropic으로 전송된다. 환자 정보는 보내지 않는다. 기본 모델은 요청을 30일 동안 보관하는 조건으로 쓸 수 있다.
"저거 줘", "되돌려줘", 간호사 호출은 규칙으로 처리해 보내지 않는다. 답이 5초 안에 안 오거나 인터넷이 끊기면 "물통 줘" 같은 짧은 말만 알아듣고 나머지는 되묻는다.
**키가 없어 진짜 호출은 확인하지 못했다** (2026-12-24, 가짜 응답으로만 시험).

## 환자 카드
간호사 화면은 지웠다 (2026-12-26). 환자 카드는 manager·robot을 켜는 PC에서 적는다.

    venvs/bedside/bin/python tools/patient_card.py --by 이름 --patient demo-01 --npo no --swallow normal --head-up yes --fluid-limit 1500 --allergies ""

- 카드가 없거나 12시간이 지났거나 필요한 칸이 '모름'이면 로봇이 거부한다
- 간호사 호출("간호사 불러", "아파")은 **호출 알림 화면**에서 받는다: 환자 화면 주소 뒤에 `/nurse` (실물 `http://192.168.1.5:8000/nurse`, 모의 `http://127.0.0.1:8000/nurse`). 열고 [알림 시작]을 눌러야 소리가 난다. 확인할 때까지 3초마다 울린다
- [알림 시작]을 누른 화면이 없으면 환자 화면은 "호출을 보냈어요" 대신 "침대 호출벨을 눌러 주세요"라고 한다. **말("간호사를 부를게요")은 그대로다**
- 환자 화면 서버(`bed-screen`)가 꺼져 있으면 알림도 없다. 병상의 호출 버튼을 대신하지 않는다
- 정지 해제: 환자 화면의 멈춤 화면에서 "정지 해제" (화면에 닿는 누구나 누를 수 있다). 또는 `ros2 service call /release_stop bedside_interfaces/srv/ReleaseStop "{released_by: 이름}"` (사람이 비상정지 옆에서)

## 시선 ("저거 줘")
mock launch와 `tools/robot/start.sh`는 시선 입구(`bedside_gaze`)도 켠다. 실제 물건 시선을 붙이려면 같은 PC의 다른 터미널에서 (로봇을 움직이지 않는다):

    tools/robot/gaze.sh                    # 처음 한 번은 tools/robot/gaze.sh --setup --calib (책상 점 45x45, 9점 보정)

- 엔진 `gazetorch_vit`(GPU), 물건 찾기는 학습한 RF-DETR(책상 영상, `gaze_ui/web/desk_seg.py`), 보낼 곳 `http://127.0.0.1:8766`
- 켤 때마다 책상 가운데 점(5번)을 2초쯤 보게 해서 그 사람에 맞춘다 (C 키와 같은 계산, 8도 넘게 어긋나면 고치지 않음, 저장 안 함). 건너뛰기 `--no-align`
- 책상 영상은 `perception.yaml`의 `desk.url`(다른 PC의 `cam_stream.py`), 토큰은 `.env`의 `GAZE_CAM_TOKEN`. 가상환경은 `GAZE_ENV` 또는 `~/gaze_gpu_env` (torch, timm 1.x, scikit-image)

장비 없이는 `fake_inputs`에 `보기 water`(물건 이름) 또는 `시선 0.6 0.0`(테이블의 자리 m, 이름 없이 직선만)을 치고 2초 뒤 `저거 줘`.
웹에 등록하지 않은 물건도 고르려면 책상 위치를 한 번 잰다. 로봇을 움직이지 않는다. 책상이나 로봇을 옮기면 다시 잰다.

    python tools/probe/desk_to_robot.py --print logs/gaze/markers.png

인쇄해 번호대로 책상 점 9개에 붙이고, 로봇 드라이버와 카메라 토픽을 켠 뒤:

    python tools/probe/desk_to_robot.py

카메라를 시선 쪽으로 돌리는 동작은 실제 팔에서 `real.yaml`의 `look_joints.table`을 재기 전까지 거부된다.

## 사람 감시 (고정 카메라, 로봇을 움직이지 않음)
고정 카메라로 환자와 간호사의 머리, 몸, 손을 찾아 로봇에 알린다. 이것이 없으면 실제 팔은 음성으로 온 전달을 거부한다. 처음 한 번:

    python3 -m venv --system-site-packages venvs/human
    venvs/human/bin/pip install -r venvs/human.requirements.txt
    sudo apt install libegl1 libgles2                                    # libEGL.so.1이 없다고 할 때

책상 자리(위의 `desk_to_robot.py`)를 먼저 잰 뒤 카메라를 고정하고 잰다. `--lens`는 카메라를 처음 쓸 때만. 자르지 않은 마커 인쇄물을 여러 방향으로 비춘다.

    venvs/human/bin/python tools/probe/fixed_camera.py --camera 2 --lens

로봇에서 카메라까지의 거리가 찍힌다. **줄자로 잰 값과 비교한다.** 마커 간격을 잘못 적으면 5cm까지는 프로그램이 알아채지 못한다.
켜기: `venvs/human/bin/python -m bedside_gaze.human_node --ros-args -p root:=$PWD -p camera:=2` (real launch가 함께 켠다).
카메라나 책상을 옮기면 다시 잰다. 책상 마커 두 개 이상이 보이면 카메라가 움직인 것을 스스로 알아채고 멈춘다.

이불이나 팔에 가린 손은 못 본다. 위험한 자리는 `common.yaml`의 `forbidden_boxes`에도 적는다.

## 무엇을 어디서 켜나
ROS는 프로그램끼리 말을 주고받는 방법이고, pm2는 프로그램을 뒤에서 켜 두는 방법이다. 음성과 물체 인식은 ROS 노드이면서 pm2로 켠다. VLA 모델 서버는 ROS를 쓰지 않는 파이썬 프로그램이고 pm2로 켠다.
**로봇을 움직이거나 정지를 기억하는 것은 pm2에 넣지 않는다.** 저절로 다시 켜지면 걸려 있던 정지가 풀린 채로 시작한다.

```mermaid
flowchart LR
  subgraph HW["장비 (유선 192.168.1.x)"]
    ARM["M0609 제어기 .100"]
    GRIP["그리퍼 Compute Box .1"]
  end
  subgraph ROBOT["로봇 PC 192.168.1.2"]
    MIC(["마이크"]) --> VOICE["voice 음성<br/>pm2"]
    WCAM(["손목 카메라"]) --> ITEMS["items 물체 인식<br/>pm2"]
    VOICE -- utterance --> MAN["manager"]
    ITEMS -- "detected_objects, desk_objects" --> MAN
    MAN -- Deliver --> ROB["robot 노드"]
    VOICE -- "emergency (정지)" --> ROB
    ROB -- ":8765" --> FETCH["로봇 서버<br/>fetch_server.py --real"]
    FETCH -- ":8790" --> VLA["VLA 모델 서버<br/>(휴지)"]
    FETCH --> DRV["로봇·그리퍼 드라이버"]
  end
  subgraph OTHER["다른 PC 192.168.1.5"]
    SCREEN["환자 화면 :8000<br/>backend + frontend"]
    DCAM(["책상 카메라"]) --> CAM["cam_stream.py :8770"]
    DB[("Neo4j :7687<br/>PostgreSQL :5434")]
  end
  DRV --> ARM
  DRV --> GRIP
  CAM -- "desk.jpg (토큰)" --> ITEMS
  MAN -- "task_status, patient_prompt" --> SCREEN
  ROB -- robot_status --> SCREEN
  SCREEN -- "누르기: utterance, emergency" --> MAN
  WCAM -- "압축 영상" --> SCREEN
  MAN -. "store:=neo4j일 때만" .-> DB
```

두 PC의 ROS는 모두 도메인 60이다. 저장소는 하나이고, PC마다 켜는 프로그램이 다르다 (2026-12-26에 켜져 있던 구성). 화면에서는 기본(`--touch safe`)으로 취소·아니오·멈춤·간호사만 누를 수 있다.

| | 로봇 PC (192.168.1.2) | 다른 PC (192.168.1.5) |
|---|---|---|
| 쓰는 폴더 | `ros2_ws/`, `tools/act`, `tools/robot`, `vision/` | `backend/`, `frontend/`, `docker/` |
| git에 없어서 PC마다 따로 두는 것 | `.env`, `venvs/`, `vision/models/`, SmolVLA 체크포인트, `data/patient/` | `.env`, `venvs/`, DB 데이터 |

로봇 PC에서 켜는 방법:

| 켜는 방법 | 프로그램 |
|---|---|
| pm2 (`tools/robot/pm2.config.js`) | `voice` 음성, `items` 물체 인식 (손목 카메라 + 책상 카메라), `vla` SmolVLA 모델 서버 (휴지, 8790) |
| 터미널 1 | 로봇 드라이버 |
| 터미널 2: `tools/robot/start.sh` | 손목 카메라, robot, manager, 시선, 로봇 서버. 켜면 묻지 않고 몇 초 뒤 홈으로 간다. 사람 감시는 뒤에 `watch_people:=true human:=true camera:=번호` |
| 터미널 3: `tools/robot/gaze.sh` | 실제 물건 시선 → 시선 입구 ("저거 줘"). 얼굴 카메라는 이 PC, 책상 영상은 다른 PC. 로봇을 움직이지 않는다 |
| 카메라가 꽂힌 다른 PC | 책상 카메라 보내기 (`backend/run_cam_stream.sh`), 환자 화면 |

**휴지 (2026-12-26 사용자 결정).** "휴지 갖다줘" → "곽티슈 드릴까요?" → "응" → 로봇 서버 → VLA. 손목 카메라의 목록에 없어도 묻는다 (서버가 출발 전에 스스로 찾는다). 책상 카메라에 없으면 "안 보여요".
이때 robot은 **사람 감시 없이** 움직인다 (`watch_people:=false`). 팔 근처를 비우고 비상정지 옆에 사람이 있을 때만 쓴다. "멈춰", 음성 끊김, 환자 카드, 길·힘·속도 검사는 그대로 있다. 노드의 기본값은 감시함(`true`)·물어봄(`false`)이다.
호출어 없이 "휴지 줘"와 "응"이 들리면 누가 말해도 움직인다. 쓰지 않을 때는 로봇 서버를 끈다.

`start.sh`는 손목 카메라와 VLA가 이미 켜져 있으면 그대로 쓰고, robot·manager·시선이 이미 켜져 있으면 멈추고 알려 준다 (`--check`는 보기만). manager가 두 개면 질문도 전달 명령도 두 번 나간다.
`real.launch.py`는 음성과 물체 인식을 켜지 않는다 (2026-12-26, 전에는 켜서 pm2와 두 개씩 떴다). pm2가 없는 PC에서는 `voice:=true perception:=true`를 붙인다.
책상 카메라의 토큰은 저장소 최상위 `.env`의 `GAZE_CAM_TOKEN`, 주소는 `perception.yaml`의 `desk.url`이다. 고친 뒤에는 `pm2 restart items`.
`vla`를 다시 켰으면 `start.sh`도 다시 켠다 (로봇 서버는 켤 때 한 번 연결한다). `vla`가 꺼져 있으면 `start.sh`가 대신 켜므로 pm2를 먼저 켠다.

## 실제 로봇
**사람이 비상정지 옆에서 직접 실행한다.** 처음에는 아무도 가까이 두지 않고, 빈 물건으로 한다. `docs/HW_SETUP.md` 1장(펜던트 안전 설정)이 먼저이고, 처음이면 [FIRST_RUN.md](FIRST_RUN.md)를 위에서부터 따라간다.

    python -m bedside_bringup.ready                                      # 빠진 것 보기. 로봇을 움직이지 않는다

❌가 있으면 로봇이 전달을 거부한다. 모두 채운 뒤, 로봇 드라이버와 손목 카메라를 켜고 (도메인 60):

    python tools/act/fetch_server.py --real                              # 터미널 1. 비상정지 확인을 묻는다
    pm2 start tools/robot/pm2.config.js                                  # 음성, 물체 인식 (이미 켜져 있으면 그대로)
    ros2 launch bedside_bringup real.launch.py camera:=2                 # 터미널 2

켜는 것만으로 팔은 움직이지 않는다. "로봇아, 물통 줘" → "응"이면 움직인다.
시선 화면에서 바로 온 요청은 robot 노드를 거치지 않는다. 그때도 사람 감시를 받게 하려면 `fetch_server.py --real --human`.

## 호출어
음성 노드는 "로봇아"라고 부른 뒤 8초, 로봇이 말을 마친 뒤 10초 동안만 명령을 받는다 (`bedside_voice/config/voice.yaml`의 `wake`).
"멈춰", "아파", "도와줘", "간호사"는 부르지 않아도 받는다. "잠깐만", "하지 마", "안 돼"는 로봇이 움직이는 중이면 정지로 받는다. 모든 말을 받으려면 `engine: off`.
소리에서 바로 찾으려면(`engine: porcupine`) Picovoice Console에서 한국어 호출어 `.ppn`을 만들어 `keyword_file`, `porcupine_params_ko.pv`를 `model_file`에 적고, `.env`에 `PICOVOICE_ACCESS_KEY`를 넣는다. 없으면 글자로만 찾는다.

## GPT로 해석하기
`.env`의 `OPENAI_API_KEY=` 뒤에 키를 넣고 실행한다 (패키지는 `venvs/bedside.requirements.txt`).

    ros2 launch bedside_bringup mock.launch.py llm:=gpt

대기 중에 들은 문장과 물건 이름이 OpenAI로 전송된다. 환자 정보는 보내지 않는다.

## 물체 인식 (손목 D435, 로봇을 움직이지 않음)
`venvs/detect`(`venvs/detect.requirements.txt`)와 `perception.yaml`의 `model_dir`에 모델이 있어야 한다.
카메라 드라이버와 두산 드라이버(TF)를 따로 켠 뒤, 저장소 최상위에서 빌드하고 실행한다.

    source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
    venvs/detect/bin/python -m bedside_perception.perception_node --ros-args -p root:=$PWD

드라이버, 카메라, 이 노드는 **같은 ROS 설정**이어야 서로 보인다. 팀 설정은 `source tools/robot/camera_env.sh`(도메인 60, 유선망, CycloneDDS)이고,
카메라는 `tools/robot/camera_topic.sh`로 켠다. 토픽은 `/wrist_camera/...`이다. 두산 서비스는 `/dsr01/dsr_controller2/...` 아래에 있다.
노드는 압축하지 않은 영상을 읽으므로 **카메라가 꽂힌 PC에서 실행한다** (유선망 너머에서는 거의 안 들어온다, 2026-12-24).

가려진 곳(`info.json`의 `keep_px` 밖: 화면 위쪽 양옆과 오른쪽)의 물건은 검출되지 않고, 경계에 걸리면 뺀다.

드라이버 없이 개발할 때는 `-p fixed_pose:="[x,y,z,qx,qy,qz,qw]"`(base_T_flange)를 더한다. 실물 도메인(60)에서는 거부한다.
`fake_inputs`와 같이 쓸 때는 `ros2 run bedside_bringup fake_inputs --ros-args -p objects:=false`.
실물에서는 아직 확인 안 함.

## 테스트 (새 구조)
위처럼 source한 터미널에서 실행한다. 코드를 고치면 먼저 다시 빌드한다.

    venvs/bedside/bin/python -m pytest -q ros2_ws/src/bedside_core/test
    venvs/bedside/bin/python -m pytest -q ros2_ws/src/bedside_{voice,robot,manager,bringup,perception}/test

## 테스트 (이전 코드)
    cd ros2_ws/src/bedside_robot/handover
    env -u PYTHONPATH ../../../../venvs/bedside/bin/python -m pytest -q tests

## 확인한 환경 (2026-12-23)
ROS 2 Jazzy, Python 3.12.3, Docker 29.1.3, GPU RTX 4060 Laptop 8GB

## 아직 없는 것
- `.env`는 사람이 채운다: DB 접속 정보, Anthropic·OpenAI API 키

## 로봇
장비 연결과 안전 설정은 `docs/HW_SETUP.md`, 로봇 터미널 설정은 `ros2_ws/src/bedside_robot/handover/tools/robot_env.sh`. 움직이는 명령은 사람이 실행한다.

## 실물 평가
로봇은 사람이 따로 실행하고, 이 도구는 자리 안내·시간·결과 기록만 한다. 조건은 `tools/config/eval.yaml`, 결과는 `data/eval/`(git 제외).

    python3 tools/eval_run.py --method rule      # q로 끝내고 다시 켜면 이어서
    python3 tools/eval_run.py --report

## DB PC 서버 (Neo4j, PostgreSQL, MLflow)

`docker/compose.yaml` 하나로 띄운다. MinIO는 이미지 배포가 끝나 처음 한 번 `docker/minio.Dockerfile`로 빌드한다 (`docker compose build minio`, 저장소가 보관 처리되어 보안 수정은 더 없다). 재부팅 뒤 자동으로 켜진다.

```bash
ln -s ../.env docker/.env  # 처음 한 번 (저장소 루트에서)
cd docker
docker compose up -d      # 켜기
docker compose ps         # 상태
docker compose down       # 끄기 (데이터는 남는다. -v를 붙이면 지워진다)
```

`.env`에 필요한 것 (git에 올리지 않는다):

| 변수 | 뜻 |
|---|---|
| `NEO4J_PASSWORD` | 필수. `POSTGRES_PASSWORD`를 안 적으면 PostgreSQL도 이 값 |
| `NEO4J_BIND`, `NEO4J_ADVERTISED` | 여는 주소, 다른 PC에 알려 줄 주소 |
| `POSTGRES_BIND` | 여는 주소 (유선) |
| `MINIO_ROOT_PASSWORD` | 필수 (8자 이상). 계정 이름은 `MINIO_ROOT_USER`(기본 `bedside`), 여는 주소는 `MINIO_BIND`(유선만) |
| `MLFLOW_BIND`, `MLFLOW_ALLOWED_HOSTS` | 여는 주소, 접속을 허용할 `주소:포트` 목록 |

적지 않으면 이 PC에서만 접속된다. Wi-Fi 주소가 바뀌면 `NEO4J_ADVERTISED`, `MLFLOW_ALLOWED_HOSTS`를 고치고 `docker/`에서 `docker compose up -d`.

| 서버 | 포트 |
|---|---|
| Neo4j | 7474 (화면), 7687 (bolt) |
| PostgreSQL | 5434, DB `bedside`, 계정 `rokey` |
| MLflow | 5500 |
| MinIO | 9000 (S3), 9001 (화면) |

시연용 환자 데이터: `tools/seed/demo_patients.cypher` (가짜 데이터, 12시간 지나면 거부되므로 다시 넣는다).
