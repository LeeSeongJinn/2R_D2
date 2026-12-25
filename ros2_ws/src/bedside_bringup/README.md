# bedside_bringup

mock 실행. 저장소 최상위에서, 터미널 두 개로 한다. 실제 로봇은 움직이지 않는다.

    source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
    ros2 launch bedside_bringup mock.launch.py          # 터미널 1
    ros2 run bedside_bringup fake_inputs                # 터미널 2 (source 먼저)

금식 시험: 실행 중 `logs/mock/card.yaml`의 `npo`를 true로 바꾼다.
정지는 간호사 화면에서 푼다 (docs/SETUP.md).

## 실제 로봇
`launch/real.launch.py`. **사람이 비상정지 옆에서 직접 실행한다.** 순서는 docs/SETUP.md '실제 로봇'.
켜기 전에 `python -m bedside_bringup.ready`로 빠진 것을 본다 (로봇을 움직이지 않는다).
