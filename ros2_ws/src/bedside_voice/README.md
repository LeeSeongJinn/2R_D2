# bedside_voice

마이크를 계속 듣고 "멈춰"·"아파"는 `emergency`, 나머지 말은 `utterance`로 보낸다. 마이크가 정상일 때만 `heartbeat`를 보낸다.
명령은 **호출어("귀요미")로 시작해야** 받는다 (`config/voice.yaml`의 `wake`). 로봇이 물은 직후의 대답과 호출어만 부른 다음 한 마디는 호출어 없이 받는다.
물건 이름과 달라는 말이 같이 있는 말("과자 달라고")도 호출어 없이 받는다. "멈춰"·"아파"는 호출어 없이 늘 듣는다. 옆 사람의 대답은 여전히 구분하지 못한다.
`patient_prompt`를 받으면 소리 내어 읽는다. 설정은 이 패키지의 `config/voice.yaml`.

    source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
    source venvs/bedside/bin/activate
    python -m bedside_voice.voice_node     # 저장소 최상위에서

`ros2 run`은 가상환경 패키지를 못 보므로 위처럼 실행한다. 필요한 패키지: sounddevice, torch, faster-whisper, edge-tts.
