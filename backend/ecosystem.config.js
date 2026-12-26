// 이 PC(노트북)에서 PM2로 켜는 것. 로봇을 움직이는 프로그램은 여기에 넣지 않는다.
//   pm2 start backend/ecosystem.config.js --only bed-cam
//   pm2 start backend/ecosystem.config.js --only bed-human     # 카메라 자리를 잰 뒤에
const fs = require("fs");
const path = require("path");
const root = path.resolve(__dirname, "..");
// 접속 암호는 .env의 CAM_TOKEN. 로봇 PC에서도 받도록 유선 주소에만 연다 (와이파이에는 열지 않는다)
const token = (fs.readFileSync(path.join(root, ".env"), "utf8").match(/^CAM_TOKEN=(.+)$/m) || [])[1] || "";
const LAN = "192.168.1.5";
// 설정이 틀리면 끝없이 다시 켜지지 않게 횟수를 제한한다
const common = { cwd: root, interpreter: "none", max_restarts: 5, min_uptime: "10s", restart_delay: 3000, kill_timeout: 5000 };

module.exports = {
  apps: [
    { ...common, name: "bed-cam", script: "/usr/bin/env",
      args: ["-u", "PYTHONPATH", path.join(root, "venvs/gaze/bin/python"), "backend/cam_stream.py", "--host", LAN], env: { CAM_TOKEN: token } },
    { ...common, name: "bed-screen", script: "/usr/bin/env",                                       // 환자 화면. 로그인이 없다
      // safe: 취소·아니오·멈춤·간호사만 (팔을 출발시키지 못한다). all은 여기 넣지 않는다
      args: ["direnv", "exec", ".", "venvs/bedside/bin/python", "backend/app/main.py", "--host", LAN, "--touch", "safe"] },
    { ...common, name: "bed-human", script: path.join(root, "backend/run_human_watch.sh") },
  ],
};
