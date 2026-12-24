# bedside_vla

학습한 모델(ACT)과 잇는 연결부. 로봇에 직접 명령하지 않는다.

- `policy_server.py`: 모델을 켜 두고 사진과 관절각을 받아 앞으로 5초의 관절 길을 답한다. `venvs/act`에서 돌고 ROS를 쓰지 않는다. 이 PC 안(127.0.0.1)에서만 접속된다.
- `client.py`: 묻는 쪽. 모델 파일이 설정(sha256)과 다르거나, 답이 늦거나, 모양이 이상하면 오류.
- `wire.py`: 둘 사이의 형식.

움직임은 `bedside_robot/act_run.py`가 맡는다: 멈춰서 보기 → 제안 → 구간 전체 검사(`bedside_core/safety/joint_path.py`) → 이동 → 멈춤.
값은 `bedside_robot/config/act.yaml`. 실물은 사람이 옆에서 `tools/act/real_trial.py`로만 시험한다. ROS 노드 연결은 없다.

모의 시험 (로봇을 움직이지 않는다):

    env -u PYTHONPATH venvs/act/bin/python ros2_ws/src/bedside_vla/bedside_vla/policy_server.py --port 8791 --model <pretrained_model 폴더>      # ACT. SmolVLA는 venvs/smolvla에서 --port 8790
    env -u PYTHONPATH venvs/act/bin/python tools/act/mock_run.py val 5
