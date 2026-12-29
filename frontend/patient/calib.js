// ④ 시선 맞추기 (보호자가 연다): 책상 영상에서 점 4개를 찍고, 환자가 책상의 점 9개를 차례로 본다 (약 50초).
// 계산과 저장은 backend의 자식(desk_child.py)이 한다. 일이 시작되거나 로봇이 움직이면 app.js가 바로 닫는다 (멈춤을 가리면 안 된다).
const CORNERS = ["1번 (먼 왼쪽)", "3번 (먼 오른쪽)", "9번 (앞 오른쪽)", "7번 (앞 왼쪽)"];

// 지금 보여 줄 글과 버튼. s: {ready, calibrated, corners, checked, warn, error, calib}
function stage(s) {
  const c = s.calib;
  if (!s.ready) return { text: "시선 프로그램을 켜고 있어요", buttons: [] };
  if (c?.active) return { text: c.message, buttons: [] };
  if (s.error) return { text: s.error, buttons: ["redo"] };
  if (s.corners.length < 4 && s.marking) return { text: `환자가 앉은 자리에서 본 ${CORNERS[s.corners.length]} 점을 눌러 주세요`, buttons: s.corners.length ? ["redo"] : [], sizes: true };
  if (s.marking && !s.checked) return { text: "확인하고 있어요", buttons: [] };
  if (s.marking) return { text: s.warn || "1~9번 표시가 책상의 점 위에 있나요? 거리를 자로 잰 값으로 고쳐 주세요", buttons: ["start", ...(s.calibrated ? ["points"] : []), "redo"], sizes: true };
  if (c?.result) return { text: c.message, buttons: ["start", ...(c.can_keep ? ["keep"] : []), "redo"] };
  if (s.saved) return { text: "책상 점을 저장했어요. 닫고 쓰면 돼요", buttons: ["start", "redo"] };
  return { text: "표시가 책상의 점 위에 있고 같은 사람이면 닫고 바로 쓰세요. 다른 사람이면 시선만 다시 맞춰 주세요", buttons: ["start", "redo"] };
}

const Calib = (() => {
  if (typeof document === "undefined") return null;
  const el = id => document.getElementById(id), BUTTONS = { start: "calibStart", points: "calibPoints", redo: "calibRedo", keep: "calibKeep" };
  let active = false, run = 0, s = {}, spoken = 0;      // run: 닫거나 다시 열면 이전 것은 버린다
  const fresh = () => ({ ready: false, calibrated: false, marking: false, corners: [], checked: null, warn: "", error: "", saved: false, calib: null, points: [], touched: 0 });
  const sizes = () => ({ grid: [+el("gridW").value, +el("gridD").value], eye: [+el("eyeD").value, +el("eyeH").value] });
  const short = p => p.map(v => +v.toFixed(4));

  async function post(cmd, body = {}) {
    try {
      const r = await fetch(`/api/calib/${cmd}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      return r.ok ? await r.json() : { ok: false, msg: `서버가 거절했어요 (${r.status})` };
    } catch { return { ok: false, msg: "화면 연결이 끊겼어요" }; }
  }
  // 점을 볼 때는 화면을 볼 수 없으므로 소리로 알린다
  function speak(speech) {
    if (!speech || speech[0] <= spoken) return;
    spoken = speech[0];
    if (!window.speechSynthesis) return;
    speechSynthesis.cancel();
    speechSynthesis.speak(Object.assign(new SpeechSynthesisUtterance(speech[1]), { lang: "ko-KR" }));
  }
  function draw() {
    const now = stage(s), dot = s.calib?.active ? s.calib.dot : null;
    if (el("calibMsg").textContent !== now.text) el("calibMsg").textContent = now.text;
    for (const [k, id] of Object.entries(BUTTONS)) el(id).hidden = !now.buttons.includes(k);
    el("calibSizes").hidden = !now.sizes;
    el("calibStage").classList.toggle("marking", s.marking && s.corners.length < 4);
    const marks = dot ? [[dot, s.calib.number]] : s.marking && !s.checked ? s.corners.map((p, i) => [p, [1, 3, 9, 7][i]]) : (s.checked || s.points).map((p, i) => [p, i + 1]);
    el("calibMarks").innerHTML = marks.map(([[x, y], n]) => `<i class="${dot ? "now" : ""}" style="left:${x * 100}%;top:${y * 100}%">${n}</i>`).join("");
  }
  async function check(mine) {
    const at = ++s.touched, corners = s.corners.map(short), r = await post("check", { corners, ...sizes() });
    if (!active || mine !== run || at !== s.touched) return;
    Object.assign(s, r.ok ? { checked: r.points, warn: r.warn, error: "" } : { checked: null, error: r.msg });
    draw();
  }
  async function watch(mine) {
    while (active && mine === run) {
      try {
        const r = await (await fetch("/api/calib", { cache: "no-store", signal: AbortSignal.timeout(3000) })).json();
        if (!active || mine !== run) return;
        if (r.ok) {
          const first = !s.ready;
          Object.assign(s, { ready: true, calibrated: r.calibrated, points: r.points, calib: r.calib });
          if (first) {
            spoken = r.speech?.[0] ?? 0;
            if (r.grid) [el("gridW").value, el("gridD").value] = r.grid;
            if (r.eye) [el("eyeD").value, el("eyeH").value] = r.eye;
            s.marking = !r.calibrated;
          }
          speak(r.speech);
        } else s.ready = false;
        draw();
      } catch { /* 다시 묻는다 */ }
      await new Promise(done => setTimeout(done, 200));
    }
  }
  const body = () => (s.marking ? { corners: s.corners.map(short), ...sizes() } : {});
  async function act(cmd, after) {
    const mine = run, r = await post(cmd, body());
    if (!active || mine !== run) return;
    if (r.ok) after(); else s.error = r.msg;
    draw();
  }
  function close() {
    if (!active) return;
    active = false;
    run++;
    if (s.calib?.active) post("cancel");
    window.speechSynthesis?.cancel();
    el("calib").hidden = true;
    Gaze.pause(false);
  }
  function open() {
    if (active) return;
    active = true;
    s = fresh();
    Gaze.pause(true);
    el("calib").hidden = false;
    draw();
    watch(++run);
  }
  addEventListener("DOMContentLoaded", () => {
    el("calibStage").addEventListener("click", e => {
      if (!s.marking || s.corners.length >= 4 || el("calibDesk").hidden) return;
      const r = el("calibDesk").getBoundingClientRect(), p = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
      if (p.some(v => v < 0 || v >= 1)) return;
      s.corners.push(p);
      draw();
      if (s.corners.length === 4) check(run);
    });
    el("calibSizes").addEventListener("change", () => s.corners.length === 4 && check(run));
    el("calibRedo").addEventListener("click", () => { Object.assign(s, { marking: true, corners: [], checked: null, warn: "", error: "", saved: false }); s.touched++; draw(); });
    // 시작하면 자식이 진행을 알린다. 점은 끝난 뒤 저장된 것을 쓴다
    el("calibStart").addEventListener("click", () => act("start", () => Object.assign(s, { marking: false, saved: false, calib: null })));
    el("calibPoints").addEventListener("click", () => act("points", () => Object.assign(s, { marking: false, saved: true, calib: null })));
    el("calibKeep").addEventListener("click", () => act("keep", () => {}));
    el("calibCancel").addEventListener("click", close);
  });
  return { open, close, get active() { return active; } };
})();
if (typeof module !== "undefined") module.exports = { stage };
