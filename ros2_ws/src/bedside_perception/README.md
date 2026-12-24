# bedside_perception

물체 검출과 3D 위치 → DetectedObjects.

| 파일 | 내용 |
|---|---|
| `bedside_perception/locate.py` | 깊이에서 테이블 높이, 컵 중심·높이·지름, 옆 물건 검사. ROS·장비 없음. 단위 m |
| `bedside_perception/objects.py` | 검출 마스크와 깊이에서 컵·물통·곽티슈·충전기의 위치, 크기, 방향 (`DetectedObject`에 넣을 값). 가려지거나 잘리면 이유를 내고 재지 않음. ROS·장비 없음 |
| `config/perception.yaml` | 위 계산의 기준값 |

아직 없는 것: 카메라를 읽어 `DetectedObjects`를 내는 노드. 검출 모델은 `objects-rfdetr` v1을 쓸 예정이다 (approve 전). 저장한 사진으로 돌려 보는 도구는 `vision/tools/locate_objects.py`.

손목 카메라 보정값은 `config/flange_to_cam.npy`(플랜지 → 컬러 카메라, mm)이다. `vision/`, `tools/`, `handover/`가 같이 읽는다.
뽑을 휴지는 여기서 다루지 않는다 (ACT 모델).

```
env PYTHONPATH=ros2_ws/src/bedside_core:ros2_ws/src/bedside_perception venvs/bedside/bin/python -m pytest -q ros2_ws/src/bedside_perception/test
```
