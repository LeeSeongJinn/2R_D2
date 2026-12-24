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

## DB의 환자 상태로 실행 (팔은 가짜)
`.env`에 `NEO4J_PASSWORD`가 있어야 하고 `neo4j` 드라이버가 필요하다 (`venvs/bedside.requirements.txt`).

    ros2 launch bedside_bringup mock.launch.py store:=neo4j                      # 환자 demo-01
    ros2 launch bedside_bringup mock.launch.py store:=neo4j patient_id:=demo-02  # 금식: "물 줘" → 거부와 간호사 호출

주소는 `bedside_bringup/config/common.yaml`의 `db`, 바꾸려면 `.env`의 `NEO4J_URI`, `POSTGRES_HOST`.
시연 데이터는 12시간이 지나면 거부되므로 `tools/seed/demo_patients.cypher`를 다시 넣는다.

## GPT로 해석하기
`.env`의 `OPENAI_API_KEY=` 뒤에 키를 넣고 실행한다 (패키지는 `venvs/bedside.requirements.txt`).

    ros2 launch bedside_bringup mock.launch.py llm:=gpt

대기 중에 들은 문장과 물건 이름이 OpenAI로 전송된다. 환자 정보는 보내지 않는다.

## 테스트 (새 구조)
위처럼 source한 터미널에서 실행한다. 코드를 고치면 먼저 다시 빌드한다.

    venvs/bedside/bin/python -m pytest -q ros2_ws/src/bedside_core/test
    venvs/bedside/bin/python -m pytest -q ros2_ws/src/bedside_{voice,robot,manager,bringup}/test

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
