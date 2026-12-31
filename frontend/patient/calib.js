// ④ 시선 맞추기 (보호자가 연다): 책상 영상에서 점 4개를 찍고, 환자가 책상의 점 9개를 차례로 본다 (약 50초).
// 계산과 저장은 backend의 자식(desk_child.py)이 한다. 일이 시작되거나 로봇이 움직이면 app.js가 바로 닫는다 (멈춤을 가리면 안 된다).
const BAD_DEG = 8;      // 이보다 틀린 점은 빨갛게. 시선이 물건에서 8도 안이어야 고른 것이 된다 (desk_child.py LIMIT)
// 아직 안 누른 점의 예시 자리 (비율). 누르기 전에는 화면에 점이 하나도 없어 무엇을 하라는지 알 수 없었다 (2026-12-29 사용자)
const HINTS = [[0.12, 0.26], [0.58, 0.26], [0.6, 0.8], [0.1, 0.84]];
const TALL = [[0.26, 0.45], [0.82, 0.44], [0.84, 0.95], [0.26, 0.89]];      // 세로로 돌린 영상 (backend.yaml desk_turn): 2026-12-31에 찍은 자리. 환자는 로봇 맞은편, 화면 아래쪽
const hints = () => (Gaze.aspect() < 1 ? TALL : HINTS);
const CORNERS = ["1번 (먼 왼쪽)", "3번 (먼 오른쪽)", "9번 (앞 오른쪽)", "7번 (앞 왼쪽)"];

// 지금 보여 줄 글과 버튼. s: {ready, calibrated, corners, checked, warn, error, calib, outside}. outside: 물건이 저장된 점 밖에 있다 (gaze.js whyNot)
function stage(s) {
  const c = s.calib;
  if (!s.ready) return { text: "시선 프로그램을 켜고 있어요", buttons: [] };
  if (c?.active) return { text: c.message, buttons: [] };
  if (s.error) return { text: s.error, buttons: ["redo"], sizes: s.marking && s.corners.length === 4 };      // 거리가 틀렸으면 바로 고칠 수 있게
  if (s.corners.length < 4 && s.marking) return { text: `${CORNERS[s.corners.length]} 점을 눌러 주세요. 흐린 점은 예시예요. 왼쪽·오른쪽은 환자가 앉은 자리에서 본 방향이에요`, buttons: s.corners.length ? ["redo"] : [] };
  if (s.marking && !s.checked) return { text: "확인하고 있어요", buttons: [] };
  if (s.marking) return { text: s.warn || "노란 선의 길이를 자로 재서 아래에 적어 주세요", buttons: ["start", ...(s.calibrated ? ["points"] : []), "redo"], sizes: true };
  if (s.outside && !c?.can_keep) return { text: "물건이 점 밖에 있어요. 아래 [점 다시 찍기]를 눌러 책상의 네 점부터 새로 찍어 주세요", buttons: ["redo"] };      // 점이 옛것이면 시선만 다시 맞춰도 소용없다 (2026-12-29)
  if (c?.result) return { text: c.message, buttons: ["start", ...(c.can_keep ? ["keep"] : []), "redo"] };
  if (s.saved) return { text: "책상 점을 저장했어요. 닫고 쓰면 돼요", buttons: ["start", "redo"] };
  return { text: "표시가 책상의 점 위에 있고 같은 사람이면 닫고 바로 쓰세요. 다른 사람이면 시선만 다시 맞춰 주세요", buttons: ["start", "redo"] };
}

// 지금 몇 단계인지 (1 네 점, 2 거리, 3 눈으로 보기). 시작 전이면 0
function stepOf(s) {
  if (!s.ready) return 0;
  if (s.calib?.active) return 3;
  if (s.marking) return s.corners.length < 4 ? 1 : 2;
  return s.calib?.result && !s.outside ? 3 : 0;
}

// 찍은 점 위에 그릴, 자로 잴 곳. corners: 1, 3, 9, 7번 (비율). 돌려주는 값: [{from, to, text}]
function rulers(corners, { grid, eye }) {
  const [a, b, c, d] = corners, mid = (p, q) => [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2], out = [];
  if (b) out.push({ from: a, to: b, text: `가로 ${grid[0]}cm` });
  if (!d) return out;
  out.push({ from: a, to: d, text: `세로 ${grid[1]}cm` });
  const near = mid(c, d), far = mid(a, b), clip = v => Math.min(0.98, Math.max(0.02, v));      // 눈은 앞줄 가운데에서 몸 쪽으로. 영상 밖이면 가장자리까지만
  out.push({ from: near, to: [clip(near[0] + (near[0] - far[0]) * 0.45), clip(near[1] + (near[1] - far[1]) * 0.45)], text: `눈까지 ${eye[0]}cm` });
  return out;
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
    for (const [k, id] of Object.entries(BUTTONS)) {
      el(id).hidden = !now.buttons.includes(k);
      el(id).classList.toggle("main", k === now.buttons[0]);      // 지금 할 것 하나만 파랗게
    }
    const step = stepOf(s), c = s.calib;
    [...el("calibSteps").children].forEach((li, i) => { li.className = i + 1 === step ? "now" : i + 1 < step ? "done" : ""; });
    el("calibBar").hidden = !c?.active;
    if (c?.active) el("calibBar").firstElementChild.style.width = `${(c.done + c.progress) / c.total * 100}%`;
    const errors = step === 3 && !c.active ? c.result.errors : null;
    el("calibErrors").hidden = !errors;
    if (errors) el("calibErrors").innerHTML = errors.map((e, i) => `<span class="${e > BAD_DEG ? "bad" : ""}">${i + 1}번 <b>${e.toFixed(0)}도</b></span>`).join("");
    el("calibSizes").hidden = !now.sizes;
    el("calibStage").classList.toggle("marking", s.marking && s.corners.length < 4);
    const marks = dot ? [[dot, s.calib.number]] : s.marking && !s.checked ? s.corners.map((p, i) => [p, [1, 3, 9, 7][i]]) : (s.checked || s.points).map((p, i) => [p, i + 1]);
    const lines = s.marking && !dot ? rulers(s.corners, sizes()) : [];
    el("calibMarks").innerHTML = `<svg viewBox="0 0 100 100" preserveAspectRatio="none">${lines.map(l => `<line x1="${l.from[0] * 100}" y1="${l.from[1] * 100}" x2="${l.to[0] * 100}" y2="${l.to[1] * 100}"/>`).join("")}</svg>`
      + lines.map(l => `<b class="${l.text.startsWith("눈") ? "end" : ""}" style="left:${(l.from[0] * 0.74 + l.to[0] * 0.26) * 100}%;top:${(l.from[1] * 0.74 + l.to[1] * 0.26) * 100}%">${l.text}</b>`).join("") + marks.map(([[x, y], n]) => `<i class="${dot ? "now" : ""}" style="left:${x * 100}%;top:${y * 100}%">${n}</i>`).join("")
      + (s.marking && !dot ? hints() : []).map(([x, y], i) => (i < s.corners.length ? "" : `<i class="hint${i === s.corners.length ? " next" : ""}" style="left:${x * 100}%;top:${y * 100}%">${[1, 3, 9, 7][i]}</i>`)).join("");
  }
  async function check(mine) {
    const at = ++s.touched, corners = s.corners.map(short), r = await post("check", { corners, ...sizes() });
    if (!active || mine !== run || at !== s.touched) return;
    Object.assign(s, r.ok ? { checked: r.points, warn: r.warn, error: "" } : { checked: null, error: r.msg });
    draw();
  }
  async function watch(mine, redo) {
    while (active && mine === run) {
      try {
        const r = await (await fetch("/api/calib", { cache: "no-store", signal: AbortSignal.timeout(3000) })).json();
        if (!active || mine !== run) return;
        if (r.ok) {
          const first = !s.ready;
          Object.assign(s, { ready: true, calibrated: r.calibrated, points: r.points, calib: r.calib, outside: Gaze.outside() });
          if (first) {
            spoken = r.speech?.[0] ?? 0;
            if (r.grid) [el("gridW").value, el("gridD").value] = r.grid;
            if (r.eye) [el("eyeD").value, el("eyeH").value] = r.eye;
            s.marking = !r.calibrated || redo;
          }
          speak(r.speech);
        } else s.ready = false;
        draw();
      } catch { /* 다시 묻는다 */ }
      await new Promise(done => setTimeout(done, 200));
    }
  }
  // 이 창에서 찍은 점이 있으면 다시 할 때도 그 점을 보낸다 (안 보내면 자식이 저장된 옛 점을 쓴다)
  const body = () => (s.corners.length === 4 ? { corners: s.corners.map(short), ...sizes() } : {});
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
    document.body.classList.remove("calib");
    Gaze.pause(false);
  }
  // redo: 저장된 점이 있어도 점 찍기부터
  function open(redo = false) {
    if (active) return;
    active = true;
    s = fresh();
    Gaze.pause(true);
    el("calib").hidden = false;
    document.body.classList.add("calib");
    draw();
    watch(++run, redo);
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
    el("calibSizes").addEventListener("change", () => { draw(); if (s.corners.length === 4) check(run); });
    el("calibRedo").addEventListener("click", () => { Object.assign(s, { marking: true, corners: [], checked: null, warn: "", error: "", saved: false }); s.touched++; draw(); });
    // 시작하면 자식이 진행을 알린다. 점은 끝난 뒤 저장된 것을 쓴다
    el("calibStart").addEventListener("click", () => act("start", () => Object.assign(s, { marking: false, saved: false, calib: null })));
    el("calibPoints").addEventListener("click", () => act("points", () => Object.assign(s, { marking: false, saved: true, calib: null })));
    el("calibKeep").addEventListener("click", () => act("keep", () => {}));
    el("calibCancel").addEventListener("click", close);
  });
  return { open, close, get active() { return active; } };
})();
if (typeof module !== "undefined") module.exports = { stage, stepOf, rulers };
