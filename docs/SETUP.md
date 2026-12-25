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
    ros2 run bedside_bringup fake_inputs                # 터미널 2 (source 먼저): 물 줘, 응, 멈춰, 아파

## 환자 화면 (팔은 가짜)
    source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
    ros2 launch bedside_bringup mock.launch.py screen:=true            # store:=neo4j patient_id:=demo-02 도 됨
    ros2 run bedside_bringup fake_inputs                                # 터미널 2 (음성 생존 신호, "멈춰" 입력)
    # 브라우저: http://127.0.0.1:8000  (fake_inputs가 없으면 "음성이 안 들려요"로 보인다)

"멈춰" 뒤에는 정지가 유지된다. 다시 하려면 launch를 다시 켠다.

눈으로 고르기 (모의):

    python3 -m venv ~/gaze_env && ~/gaze_env/bin/pip install -r gaze_ui/requirements.txt   # 처음 한 번
    gaze_ui/run_web.sh          # http://127.0.0.1:5000 에서 '시선 보정'. 환자 화면과 같은 모니터에서 한다
    # 그다음 http://127.0.0.1:8000 을 열고 F11(전체 화면). run_web.sh는 켜 둔다 (대시보드 탭은 그대로 두어도 된다)

카메라 없이 고르기 규칙만 볼 때는 `http://127.0.0.1:8000/#gaze=mouse` (마우스 위치를 시선으로 본다).

## DB의 환자 상태로 실행 (팔은 가짜)
`.env`에 `NEO4J_PASSWORD`가 있어야 하고 `neo4j` 드라이버가 필요하다 (`venvs/bedside.requirements.txt`).

    ros2 launch bedside_bringup mock.launch.py store:=neo4j                      # 환자 demo-01
    ros2 launch bedside_bringup mock.launch.py store:=neo4j patient_id:=demo-02  # 금식: "물 줘" → 거부 (간호사 호출은 "간호사 불러"라고 할 때)

주소는 `bedside_bringup/config/common.yaml`의 `db`, 바꾸려면 `.env`의 `NEO4J_URI`, `POSTGRES_HOST`.
시연 데이터는 12시간이 지나면 거부되므로 `tools/seed/demo_patients.cypher`를 다시 넣는다.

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
- PostgreSQL(+pgvector) 설치
- langchain, faster-whisper 등 새 구조의 패키지 (쓰는 단계에 추가)
- `.env`: DB 접속 정보, Anthropic·OpenAI API 키, Langfuse 키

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
