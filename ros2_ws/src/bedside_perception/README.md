# bedside_perception

물체 검출과 3D 위치 → DetectedObjects.

| 파일 | 내용 |
|---|---|
| `bedside_perception/locate.py` | 깊이에서 테이블 높이, 컵 중심·높이·지름, 옆 물건 검사. ROS·장비 없음. 단위 m |
| `bedside_perception/objects.py` | 검출 마스크와 깊이에서 컵·물통·곽티슈·충전기의 위치, 크기, 방향 (`DetectedObject`에 넣을 값). 가려지거나 잘리면 이유를 내고 재지 않음. ROS·장비 없음 |
| `config/perception.yaml` | 위 계산의 기준값 |
| `bedside_perception/mouth.py` | 컬러와 깊이 → 입 위치와 얼굴 방향 (먹여주기, `mouth:`). MediaPipe는 `venvs/human`. 보는 도구는 `tools/probe/mouth_look.py`. 실제 사람으로 확인 전 |
| `bedside_perception/measure.py` | 검출 마스크와 깊이 → 윗면 중심·크기·방향 (노드는 상자 한가운데로 바꿔 발행) |
| `bedside_perception/tracker.py` | 프레임 사이에서 같은 물건에 같은 id |
| `bedside_perception/detector.py` | 학습한 분할 모델 (`venvs/detect`) |
| `bedside_perception/perception_node.py` | 카메라·TF를 읽어 `detected_objects` 발행. 실행 방법은 docs/SETUP.md |
| `config/perception.yaml` | 기준값 (`cup:` 위 계산, `node:` 노드) |

저장한 사진으로 `objects.py`를 돌려 보는 도구는 `vision/tools/locate_objects.py`.

실물에서는 아직 확인 안 함. 로봇은 approve한 모델만 쓰므로, 평가 전에는 이 결과로 팔을 움직이지 않는다.

손목 카메라 보정값은 `config/flange_to_cam.npy`(플랜지 → 컬러 카메라, mm)이다. `vision/`, `tools/`, `handover/`가 같이 읽는다.
뽑을 휴지는 여기서 다루지 않는다 (ACT 모델).

```
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash     # 안 하면 노드 시험이 건너뛰어진다
venvs/bedside/bin/python -m pytest -q ros2_ws/src/bedside_perception/test
```
