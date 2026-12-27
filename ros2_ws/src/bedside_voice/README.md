# bedside_voice

마이크를 계속 듣고 "멈춰"·"아파"는 `emergency`, 나머지 말은 `utterance`로 보낸다. 마이크가 정상일 때만 `heartbeat`를 보낸다.
명령은 **호출어("귀요미")로 시작해야** 받는다 (`config/voice.yaml`의 `wake`). 로봇이 물은 직후의 대답과 호출어만 부른 다음 한 마디는 호출어 없이 받는다.
물건 이름과 달라는 말이 같이 있는 말("과자 달라고")도 호출어 없이 받는다. "멈춰"·"아파"는 호출어 없이 늘 듣는다. 옆 사람의 대답은 여전히 구분하지 못한다.
이 노트북 스피커로 다른 소리(영상 등)가 나가는 동안 들린 말은 버린다 (`laptop`). 스피커가 음소거거나 음량이 0이면 버리지 않는다 (`wpctl`). 이때 명령하려면 "귀요미 물 줘"처럼 호출어를 붙여 한 번에 말한다. "멈춰"·"아파", 도와달라는 말, 간호사 호출은 그대로 듣는다.
명령을 받았거나 호출어만 불렀으면 "띵" 소리를 낸다. 호출어를 붙인 말은 40자까지 받고, 그 말이 너무 길거나 작아 못 받으면 "잘 못 들었어요"라고 한다 (옆 대화에는 반응하지 않는다). 도와달라는 말과 간호사 호출은 길이 제한 없이 받는다. 글 전체가 `hotwords`의 낱말 3개 이상을 순서대로 늘어놓은 것이면 버린다.
등록한 목소리가 있으면 그 사람의 말만 받는다 (`voice_id`, 정지·긴급·도움·간호사 말은 누구든. 호출어만 부른 것은 크기·화자를 보지 않는다). 여러 명을 등록할 수 있다. 등록: `env -u PYTHONPATH venvs/speaker/bin/python tools/voice_id/enroll.py --name 이름`, 목록: `--list`, 지우기: `--delete [--name 이름]` (이름이 없으면 모두). 켜 둔 음성 노드는 다시 켜야 읽는다. 보안 장치가 아니다.
`patient_prompt`를 받으면 소리 내어 읽는다. 만든 음성은 메모리에 두었다가 같은 말은 바로 재생한다. 설정은 이 패키지의 `config/voice.yaml`.

    source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
    source venvs/bedside/bin/activate
    python -m bedside_voice.voice_node     # 저장소 최상위에서

`ros2 run`은 가상환경 패키지를 못 보므로 위처럼 실행한다. 필요한 패키지: sounddevice, torch, faster-whisper, edge-tts. 스피커 소리는 `pw-record`(PipeWire)로 읽는다.
