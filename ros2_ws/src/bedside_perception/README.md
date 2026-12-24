# bedside_perception

물체 검출과 3D 위치 → DetectedObjects.

| 파일 | 내용 |
|---|---|
| `bedside_perception/locate.py` | 깊이에서 테이블 높이, 컵 중심·높이·지름, 옆 물건 검사. ROS·장비 없음. 단위 m |
| `config/perception.yaml` | 위 계산의 기준값 |

아직 없는 것: 카메라를 읽어 `DetectedObjects`를 내는 노드, 컵 검출 모델, 같은 물체의 검출 합치기.

손목 카메라 보정값은 `config/flange_to_cam.npy`(플랜지 → 컬러 카메라, mm)이다. `vision/`, `tools/`, `handover/`가 같이 읽는다.
휴지는 여기서 다루지 않는다 (ACT 모델).

```
env PYTHONPATH=ros2_ws/src/bedside_core:ros2_ws/src/bedside_perception venvs/bedside/bin/python -m pytest -q ros2_ws/src/bedside_perception/test
```
