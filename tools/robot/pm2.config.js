// 음성 인식, 물체 인식, VLA 모델 서버를 pm2로 뒤에서 돌린다. 셋 다 로봇에 명령하지 않는다. 도메인 60 (camera_env.sh). 저장소 최상위에서:
//   pm2 start tools/robot/pm2.config.js        모두 켜기 (하나만: 뒤에 --only voice)
//   pm2 logs                                   로그 보기 (하나만: pm2 logs voice). Ctrl+C는 보기만 끝난다
//   pm2 stop all                               모두 끄기
// robot 노드와 로봇 서버(fetch_server.py --real)는 넣지 않는다: 사람이 터미널에서 직접 켠다 (CLAUDE.md 하드웨어 안전 규칙).
//   robot은 저절로 다시 켜져도 안 된다. 걸려 있던 정지가 풀린 채로 시작한다.
const root = require("path").resolve(__dirname, "../..");
const ros = "source tools/robot/camera_env.sh && source ros2_ws/install/setup.bash && ";

const app = (name, command, more) => ({
  name,
  cwd: root,
  script: "/bin/bash",
  args: ["-c", command],
  interpreter: "none",
  env: { PYTHONUNBUFFERED: "1" },
  autorestart: true,
  restart_delay: 2000,
  min_uptime: 10000, // 켜지고 10초 안에 죽는 일이 max_restarts번 이어지면 그만둔다
  max_restarts: 10,
  kill_timeout: 5000,
  ...more,
});

module.exports = {
  apps: [
    // 마이크 → 글자. 찍는 줄에 주변 사람의 말이 글자로 나오므로 파일로 남기지 않는다 (pm2 logs로 그때그때만 본다). 오류는 남는다
    app("voice", `${ros}exec venvs/bedside/bin/python -m bedside_voice.voice_node`, { out_file: "/dev/null" }),
    // 손목 카메라 → 물건과 위치 (detected_objects). 카메라가 켜져 있어야 한다: CAM_FPS=30 tools/robot/camera_topic.sh
    app("items", `${ros}exec venvs/detect/bin/python -m bedside_perception.perception_node --ros-args -p root:=${root}`),
    // SmolVLA (휴지). ROS를 쓰지 않는다. 물으면 답만 한다 (2026-12-26 사용자 결정으로 터미널에서 옮김). 뽑는 도중에 죽으면 로봇 쪽 연결이 끊겨 그 뽑기는 멈추고, 다시 켜져도 이어지지 않는다.
    // 로봇 서버는 켤 때 한 번 연결한다: 이것을 다시 켰으면 start.sh도 다시 켠다. 터미널에서 이미 켜 두었으면(8790) 먼저 끈다
    app("vla", `exec env -u PYTHONPATH venvs/smolvla/bin/python ros2_ws/src/bedside_vla/bedside_vla/policy_server.py --port 8790 --model ros2_ws/src/bedside_robot/handover/data/act/runs/smolvla1/checkpoints/010000/pretrained_model`,
      { min_uptime: 60000 }), // 모델을 읽은 뒤에야 포트를 연다. 포트가 겹쳐 죽는 일이 되풀이되면 그만두게 길게 본다
  ],
};
