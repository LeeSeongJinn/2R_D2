// ④ 시선 맞추기 (보호자가 눌러서 연다). 점과 순서는 gaze_ui/web/static/app.js의 9점 + 머리를 옮긴 5점 2번 (약 45초).
// 점 데이터는 backend의 시선 자식이 모은다. 일이 시작되거나 로봇이 움직이면 app.js가 바로 닫는다 (멈춤을 가리면 안 된다).
const GRID9 = [[1, 1], [0, 0], [2, 0], [0, 2], [2, 2], [1, 0], [0, 1], [2, 1], [1, 2]].map(([r, c]) => [0.1 + 0.4 * c, 0.1 + 0.4 * r]);
const FIVE = [[0.5, 0.5], [0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]];
const ROUNDS = [
  { title: "편한 자세에서 점을 바라보세요", pts: GRID9 },
  { title: "머리를 왼쪽으로 조금(5~10cm) 옮기고 점을 바라보세요", pts: FIVE },
  { title: "머리를 오른쪽으로 조금(5~10cm) 옮기고 점을 바라보세요", pts: FIVE },
];

// io: post(cmd, body), sleep(ms), show(제목, 점|null), face(), alive(). 닫혔으면 null을 돌려준다.
async function calibrate(io) {
  const started = await io.post("start", {});
  if (!started.ok) return started;
  for (const round of ROUNDS) {
    if (!io.alive()) return null;
    io.show(round.title, null);
    await io.sleep(3000);
    for (const [x, y] of round.pts) {
      while (io.alive() && !io.face()) { io.show("얼굴이 안 보여요. 카메라 정면을 봐 주세요", null); await io.sleep(200); }
      if (!io.alive()) return null;
      io.show(round.title, [x, y]);
      await io.sleep(900);                                  // 눈이 점에 닿을 때까지
      if (!io.alive()) return null;
      const got = await io.post("collect", { x, y, ms: 1200 });
      if (!got.ok) return got;
    }
  }
  if (!io.alive()) return null;
  io.show("계산하고 있어요", null);
  return io.post("finish", {});
}

const Calib = (() => {
  if (typeof document === "undefined") return null;
  const el = id => document.getElementById(id);
  let active = false, run = 0, opened = 0;   // run: 닫거나 새로 시작하면 이전 것은 버린다
  const post = async (cmd, body) => {
    try {
      const r = await fetch(`/api/calib/${cmd}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      return r.ok ? await r.json() : { ok: false, msg: `서버가 거절했어요 (${r.status})` };
    } catch { return { ok: false, msg: "화면 연결이 끊겼어요" }; }
  };
  function show(text, point) {
    el("calibMsg").textContent = text;
    const dot = el("calibDot");
    dot.hidden = !point;
    el("calibCam").classList.toggle("off", !!point);        // 점을 볼 때는 눈이 영상으로 가지 않게 숨긴다
    if (point) Object.assign(dot.style, { left: point[0] * 100 + "%", top: point[1] * 100 + "%" });
  }
  // 웹캠이 어떻게 보이는지. 맞추기 화면이 열려 있는 동안만 받는다
  let camUrl = "";
  async function camera(mine) {
    if (!active || mine !== opened) return;
    const img = el("calibCam");
    let next = "";
    if (!img.classList.contains("off")) {
      try {
        const r = await fetch("/api/face", { cache: "no-store", signal: AbortSignal.timeout(1500) });
        if (r.ok) next = URL.createObjectURL(await r.blob());
      } catch { /* 아래에서 숨긴다 */ }
    }
    if (camUrl) URL.revokeObjectURL(camUrl);
    camUrl = next;
    img.hidden = !next || !active;
    if (next) img.src = next;
    setTimeout(() => camera(mine), next ? 100 : 500);
  }
  // 시선 프로그램이 켜질 때까지 (모델에 따라 몇 초) 기다렸다가 지난 맞춤을 알린다
  async function status(mine) {
    el("calibStart").disabled = true;
    while (active && mine === opened) {
      try {
        const r = await (await fetch("/api/calib", { cache: "no-store" })).json();
        if (r.ok) {
          el("calibStart").disabled = false;
          return r.at ? `지난 맞춤: ${r.at}. 다른 사람이면 다시 맞춰 주세요` : "아직 맞춘 적이 없어요. 맞추기를 시작해 주세요";
        }
      } catch { /* 다시 묻는다 */ }
      await new Promise(r => setTimeout(r, 500));
    }
  }
  async function start() {
    const mine = ++run, alive = () => active && run === mine;
    el("calibButtons").hidden = true;
    try { await document.documentElement.requestFullscreen?.(); } catch { /* F11로 이미 전체 화면일 수 있다 */ }
    const result = await calibrate({ post, show, alive, sleep: ms => new Promise(r => setTimeout(r, ms)),
      face: () => !["끊김", "얼굴 안 보임"].includes(Gaze.problem()) });
    if (!alive() || !result) return;
    show(result.ok ? `맞췄어요 (빗나감: 가로 ${result.miss_x}%, 세로 ${result.miss_y}%)` : result.msg || "실패했어요", null);
    el("calibButtons").hidden = false;
  }
  function close() {
    if (!active) return;
    active = false;
    run++;
    el("calib").hidden = true;
    el("calibCam").hidden = true;
    el("calibCam").removeAttribute("src");              // 닫으면 영상을 남기지 않는다
    Gaze.pause(false);
  }
  async function open() {
    if (active) return;
    active = true;
    Gaze.pause(true);
    el("calib").hidden = false;
    el("calibButtons").hidden = false;
    show("시선 카메라를 켜고 있어요", null);
    const mine = ++opened;
    camera(mine);
    const text = await status(mine);
    if (text && active && mine === opened) show(text, null);
  }
  addEventListener("DOMContentLoaded", () => {
    el("calibStart").addEventListener("click", start);
    el("calibCancel").addEventListener("click", close);
    el("calibReset").addEventListener("click", async () => {
      const r = await post("reset", {});
      show(r.ok ? "지웠어요" : r.msg, null);
    });
  });
  return { open, close, get active() { return active; } };
})();
if (typeof module !== "undefined") module.exports = { calibrate };
