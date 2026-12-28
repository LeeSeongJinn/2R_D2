// 시선으로 물건 건네기 화면. 서버(fetch_app.py)의 /api/flow를 0.1초마다 읽어 그린다. 영상은 저장하지 않는다.
"use strict";
const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";
const ROBOT_WORDS = { idle: "기다리는 중", working: "가져오는 중", handover: "건네주는 중", returning: "돌아가는 중",
  stopping: "멈추는 중", stopped: "멈춤 (직원 확인 필요)", error: "멈춤 (오류, 직원 확인 필요)" };
const RESULT_TAG = { "예": "yes", "아니오": "no", "무응답": "no" };
let lastSpeech = null, busy = false, undoId = "", lastHist = "";

// 책상 화면 돌리기 (시계 방향 90도 단위). 보이는 것만 돌린다: 서버와 저장 파일의 좌표는 카메라 그대로.
// 처음 값 1: 로봇 베이스가 카메라 왼쪽에 있어 위로 오게 (2026-12-28 사용자). 바꾼 값은 이 브라우저에 남는다
const TURN = { n: 1, w: 640, h: 480 };                   // w, h는 카메라 영상 크기
try { const v = localStorage.getItem("deskTurn"); if (v !== null) TURN.n = +v & 3; } catch (e) { /* 저장을 막은 브라우저 */ }
const toView = ([x, y]) => [[x, y], [TURN.h - y, x], [TURN.w - x, TURN.h - y], [y, TURN.w - x]][TURN.n];
const toCam = ([x, y]) => [[x, y], [y, TURN.h - x], [TURN.w - x, TURN.h - y], [TURN.w - y, x]][TURN.n];

function showTurn() {
  const odd = TURN.n % 2 === 1, s = $("deskStage").style, i = $("deskImg").style;
  s.aspectRatio = odd ? `${TURN.h}/${TURN.w}` : `${TURN.w}/${TURN.h}`;
  s.maxWidth = `calc(85vh * ${odd ? TURN.h / TURN.w : TURN.w / TURN.h})`;
  i.width = odd ? `${(100 * TURN.w) / TURN.h}%` : "100%";
  i.height = odd ? `${(100 * TURN.h) / TURN.w}%` : "100%";
  i.transform = `translate(-50%, -50%) rotate(${TURN.n * 90}deg)`;
}

function turnView(d) {
  // 서버가 준 책상 좌표를 모두 보이는 방향으로 바꾼다
  const [w, h] = d.desk_size;
  if (w !== TURN.w || h !== TURN.h) { TURN.w = w; TURN.h = h; showTurn(); }
  for (const it of [...d.flow.items, ...(d.flow.skipped || [])]) {
    const [a, b] = toView(it.box.slice(0, 2)), [c, e] = toView(it.box.slice(2));
    it.box = [Math.min(a, c), Math.min(b, e), Math.max(a, c), Math.max(b, e)];
    if (it.poly) it.poly = it.poly.map(toView);
  }
  d.cards = d.cards.map(toView);
  if (d.center) d.center = toView(d.center);
  if (d.gaze.spot) d.gaze.spot = toView(d.gaze.spot);
  if (d.calib.dot) d.calib.dot = toView(d.calib.dot);
  if (TURN.n % 2) d.desk_size = [h, w];
}

function pill(id, on, text) {
  const el = $(id);
  el.classList.toggle("on", !!on);
  if (text) el.textContent = text;
}

function el(name, attrs, parent) {
  const e = document.createElementNS(SVGNS, name);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

// 환자는 화면을 안 보므로 소리로 안내한다. 서버의 자연스러운 음성(edge-tts)을 먼저, 못 받으면 브라우저 음성
let audio = null;
const saidEnd = (id) => post("/api/said", { id }).catch(() => {});     // 다 읽었다: 이 뒤의 말부터 대답으로 듣는다
function browserSpeak(id, text) {
  if (!("speechSynthesis" in window)) return saidEnd(id);
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "ko-KR";
  u.onend = () => saidEnd(id);
  window.speechSynthesis.speak(u);
}
function speak(id, text, natural) {
  if (audio) { audio.pause(); audio = null; }         // 새 안내가 오면 앞의 것은 끊는다
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  if (!natural) return browserSpeak(id, text);
  const a = audio = new Audio(`/api/speech/${id}.mp3`);
  let done = false;
  const fallback = () => {
    if (done || audio !== a) return;
    done = true;
    a.pause();
    audio = null;
    browserSpeak(id, text);
  };
  const late = setTimeout(fallback, 3000);           // 3초 안에 소리가 시작 안 되면 브라우저 음성
  a.onended = () => saidEnd(id);
  a.onplaying = () => { done = true; clearTimeout(late); };
  a.onerror = () => { clearTimeout(late); fallback(); };
  a.play().catch(() => { clearTimeout(late); fallback(); });
}

function draw(d) {
  const svg = $("overlay"), f = d.flow;
  const [w, h] = d.desk_size;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.replaceChildren();
  if (CAL.open || d.calib.active) return drawCalib(svg, d.calib);
  const pick = f.state === "confirm" || f.state === "run" ? f.target : null;
  f.items.forEach((it, i) => {
    const cls = "obj" + (i === pick ? " pick" : i === f.looking ? " look" : "");
    if (it.poly && it.poly.length > 2) el("polygon", { class: cls, points: it.poly.map((p) => p.join(",")).join(" ") }, svg);
    const t = el("text", { x: (it.box[0] + it.box[2]) / 2, y: Math.max(it.box[1] - 10, 24), "text-anchor": "middle" }, svg);
    t.textContent = `${i + 1} ${it.label}`;
    const p = f.state === "select" ? f.progress[i] || 0 : 0;
    if (p > 0) {
      const cx = (it.box[0] + it.box[2]) / 2, cy = (it.box[1] + it.box[3]) / 2, r = 26, len = 2 * Math.PI * r;
      el("circle", { class: "ring", cx, cy, r, "stroke-dasharray": `${len * p} ${len}`, transform: `rotate(-90 ${cx} ${cy})` }, svg);
    }
  });
  (f.skipped || []).forEach((it) => {
    if (it.poly && it.poly.length > 2) el("polygon", { class: "obj skip", points: it.poly.map((p) => p.join(",")).join(" ") }, svg);
    const t = el("text", { x: (it.box[0] + it.box[2]) / 2, y: Math.max(it.box[1] - 10, 24), "text-anchor": "middle" }, svg);
    t.textContent = `제외: ${it.why}`;
  });
  if (d.cards.length) ["예", "아니오"].forEach((word, k) => {
    const [x, y] = d.cards[k], on = f.state === "confirm" && (f.confirm[k ? "no" : "yes"] || 0) > 0;
    el("rect", { class: "card-mark" + (on ? " on" : ""), x: x - 34, y: y - 22, width: 68, height: 44, rx: 8 }, svg);
    el("text", { x, y: y + 7, "text-anchor": "middle" }, svg).textContent = word;
  });
  if (f.state === "align") {
    const [x, y] = d.center, r = 26, len = 2 * Math.PI * r;
    el("circle", { class: "align-mark", cx: x, cy: y, r: 8 }, svg);
    el("circle", { class: "ring", cx: x, cy: y, r, "stroke-dasharray": `${len * f.align} ${len}`, transform: `rotate(-90 ${x} ${y})` }, svg);
  }
  if (d.gaze.spot) el("circle", { class: "gaze", cx: d.gaze.spot[0], cy: d.gaze.spot[1], r: 14 }, svg);
}

function bars(f) {
  const box = $("bars");
  let rows = [];
  if (f.state === "align") rows = [{ name: "가운데 점", v: f.align, cls: "" }];
  if (f.state === "select" && f.mode !== "voice") rows = f.items.map((it, i) => ({ name: it.label, v: f.progress[i] || 0, cls: "" }));
  if (f.state === "confirm") rows = [{ name: "예", v: f.confirm.yes || 0, cls: "yes" }, { name: "아니오", v: f.confirm.no || 0, cls: "no" }];
  box.replaceChildren(...rows.map((r) => {
    const row = document.createElement("div");
    row.className = "bar " + r.cls;
    row.innerHTML = `<span></span><div class="track"><div class="fill"></div></div><b></b>`;
    row.children[0].textContent = r.name;
    row.querySelector(".fill").style.width = `${Math.round(r.v * 100)}%`;
    row.children[2].textContent = `${Math.round(r.v * 100)}%`;
    return row;
  }));
}

function history(list) {
  const key = JSON.stringify(list);
  if (key === lastHist) return;
  lastHist = key;
  const ul = $("history");
  if (!list.length) { ul.innerHTML = `<li class="empty">아직 없음</li>`; return; }
  ul.replaceChildren(...list.map((h) => {
    const li = document.createElement("li");
    li.innerHTML = `<time></time><span></span><span class="tag"></span>`;
    li.children[0].textContent = h.t;
    li.children[1].textContent = h.item;
    li.children[2].textContent = h.result;
    li.children[2].classList.add(RESULT_TAG[h.result] || "no");
    return li;
  }));
}

async function tick() {
  let d;
  try {
    d = await (await fetch("/api/flow", { cache: "no-store" })).json();
  } catch (e) {
    $("stateMsg").textContent = "서버와 연결이 끊겼어요";
    return;
  }
  turnView(d);
  const f = d.flow;
  const talk = d.mode === "voice", going = ["align", "select", "confirm", "run"].includes(f.state);
  $("modes").hidden = !d.mode;
  for (const [id, on] of [["modeGaze", !talk], ["modeVoice", talk]]) {
    $(id).setAttribute("aria-pressed", on);
    $(id).disabled = modeBusy || going || d.calib.active;
  }
  $("subText").textContent = talk ? "시작을 누르고 \"휴지 줘\"처럼 말한 뒤, \"네\"라고 하면 로봇이 가져다줍니다"
    : "책상 가운데 점을 본 뒤 물건을 3초 바라보고, 고개를 끄덕이거나 \"네\"라고 하면 로봇이 가져다줍니다";
  pill("pillEngine", true, `시선 ${d.engine}`);
  const ready = d.calibrated && !!d.table;
  pill("pillCalib", ready, ready ? "보정 있음" : "보정 없음");
  pill("pillFace", d.cams.face, d.mouse ? "얼굴 카메라 안 씀" : `얼굴 카메라 ${d.cams.fps || 0}장/초`);
  MOUSE.on = d.mouse;
  MOUSE.size = d.desk_size;
  $("faceCard").hidden = d.mouse || talk;
  pill("pillDesk", d.cams.desk);
  const ri = d.robot_info || {};
  pill("pillRobot", ri.connected, ri.connected ? `로봇 ${ROBOT_WORDS[ri.state] || ri.state || ""}` : "로봇 연결 안 됨");
  const real = d.robot_mode === "real";
  $("modeBanner").textContent = real ? "⚠ 실제 로봇 — 비상정지 버튼 옆에 사람이 있어야 합니다. 사람 감시 기능은 아직 없습니다"
    : d.robot_mode === "mock-inapp" ? "모의 실행 (화면 안의 가짜 로봇, 장비 안 움직임)" : `모의 실행 (로봇 서버 ${d.robot_url}, 가짜 팔)`;
  $("modeBanner").classList.toggle("real", real);
  $("stateCard").dataset.state = f.state;
  $("stateName").textContent = f.name;
  $("stateMsg").textContent = f.message;
  $("robotLine").textContent = f.state === "run" && f.robot.state ? `로봇: ${ROBOT_WORDS[f.robot.state] || f.robot.state}` : "";
  $("btnStart").disabled = busy || ["align", "select", "confirm", "run"].includes(f.state) || !(ready || talk) || d.calib.active;
  undoId = (ri.undo && ri.undo.id) || "";
  $("btnUndo").disabled = busy || !undoId || d.calib.active || ri.state !== "idle" || ["align", "select", "confirm", "run"].includes(f.state);
  $("btnUndo").textContent = undoId ? `${ri.undo.name} 되돌리기` : "되돌리기";
  $("deskMsg").hidden = d.cams.desk;
  $("faceBadge").textContent = !d.cams.face ? "연결 안 됨" : { ok: "시선 잡힘", blink: "눈 감음", noface: "얼굴이 안 보여요" }[d.gaze.state];
  $("faceBadge").className = "badge " + (d.cams.face && d.gaze.state === "ok" ? "ok" : "bad");
  if (!cardsBusy) $("cardsOn").checked = !!d.cards_on;
  $("cardsOn").disabled = cardsBusy || talk || d.calib.active || ["align", "select", "confirm", "run"].includes(f.state);
  const ear = d.ear || {};
  $("pillEar").hidden = !ear.use;
  pill("pillEar", ear.ok, ear.ok ? "마이크" : "마이크 안 됨");
  $("earLine").textContent = !ear.use ? "" : !ear.ok ? ear.why : ear.text ? `들은 말: ${ear.text}` : "";
  $("segInfo").textContent = `물건 찾기: ${d.seg} · 책상 ${d.setup}`;
  $("setupNote").hidden = ready || talk;
  $("setupNote").textContent = ready ? "" : "보정이 없습니다. [위치·시선 보정]을 눌러 책상 점을 찍고 시선을 맞춰 주세요";
  calibPanel(d, f);
  draw(d);
  bars(f);
  history(f.history);
  const said = d.speech ? d.speech[0] : 0;
  if (lastSpeech === null) lastSpeech = said;          // 화면을 열기 전의 안내는 읽지 않는다
  if (said !== lastSpeech) {
    lastSpeech = said;
    if (said) speak(said, d.speech[1], d.voice !== "browser");
  }
}

async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  return r.json();
}

async function stopNow(by) {
  // 멈춤은 다른 일을 기다리지 않는다
  try { await post("/api/stop", { by }); } catch (e) { $("stateMsg").textContent = "중지를 보내지 못했어요. 비상정지 버튼을 누르세요"; }
}

// 위치·시선 보정: 책상 화면에서 1, 3, 9, 7번 점을 찍고(서버가 1~9번 자리를 돌려준다) 점 9개를 차례로 본다
const CORNERS = ["1번 (먼 왼쪽)", "3번 (먼 오른쪽)", "9번 (환자 쪽 오른쪽)", "7번 (환자 쪽 왼쪽)"];
const CAL = { open: false, corners: [], points: null, warn: "", error: "", size: [640, 480], was: false };

function drawCalib(svg, c) {
  if (c.active) {
    const [x, y] = c.dot, r = 28, len = 2 * Math.PI * r;
    el("circle", { class: "align-mark", cx: x, cy: y, r: 10 }, svg);
    el("circle", { class: "ring", cx: x, cy: y, r, "stroke-dasharray": `${len * c.progress} ${len}`, transform: `rotate(-90 ${x} ${y})` }, svg);
    el("text", { x, y: y - 38, "text-anchor": "middle" }, svg).textContent = `${c.number}번`;
    return;
  }
  if (CAL.corners.length > 1) el(CAL.corners.length === 4 ? "polygon" : "polyline", { class: "edge", points: CAL.corners.map((p) => p.join(",")).join(" ") }, svg);
  CAL.corners.forEach(([x, y]) => el("circle", { class: "corner", cx: x, cy: y, r: 6 }, svg));
  (CAL.points || []).forEach(([x, y], i) => {
    el("circle", { class: "edge", cx: x, cy: y, r: 14 }, svg);
    el("text", { x: x + 18, y: y - 10 }, svg).textContent = i + 1;
  });
}

function calibPanel(d, f) {
  const c = d.calib, n = CAL.corners.length, working = ["align", "select", "confirm", "run"].includes(f.state);
  CAL.size = d.desk_size;
  if (c.active) CAL.open = CAL.was = true;
  else if (CAL.was) { CAL.was = false; CAL.corners = []; CAL.points = null; CAL.ended = true; }
  if (!CAL.filled && d.table) {
    CAL.filled = true;
    [$("gridW").value, $("gridD").value] = d.table.grid;
    [$("eyeD").value, $("eyeH").value] = d.table.eye;
  }
  $("btnCalib").disabled = busy || working || c.active;
  $("calibCard").hidden = !CAL.open;
  if (!CAL.open) return;
  const ended = CAL.ended && !c.active && n === 0, r = c.result;
  $("deskStage").classList.toggle("pick", !c.active && n < 4);
  $("calTitle").textContent = c.active ? `${c.number}번 점 보기 (${c.done + 1}/${c.total})` : ended ? c.message
    : n < 4 ? `화면에서 ${CORNERS[n]} 점을 누르세요` : "번호가 실제 점 위에 있나요?";
  $("calHint").textContent = CAL.error || (c.active ? c.message + ". 그만두려면 중지 버튼이나 Space"
    : ended ? (r ? `점마다 어긋남: ${r.errors.map((e, i) => `${i + 1}번 ${e}`).join(", ")} (도)` : "점을 다시 찍거나 시선 보정만 다시 할 수 있어요")
    : CAL.warn || "왼쪽·오른쪽은 환자가 앉은 자리에서 본 방향입니다. 거리는 자로 재서 고치세요");
  $("calInputs").hidden = c.active || ended;
  $("calGaze").hidden = c.active || !CAL.points || d.mouse;
  $("calDesk").hidden = c.active || !CAL.points || !(d.mouse || ready(d));
  $("calRedo").hidden = c.active || !(n || ended);
  $("calGazeOnly").hidden = c.active || n > 0 || !d.table || d.mouse;
  $("calKeep").hidden = !(ended && c.can_keep);
  $("calClose").hidden = c.active;
}
const ready = (d) => d.calibrated && !!d.table;
const measures = () => ({ grid: [+$("gridW").value, +$("gridD").value], eye: [+$("eyeD").value, +$("eyeH").value] });
const clearPoints = () => { CAL.corners = []; CAL.points = null; CAL.warn = CAL.error = ""; CAL.ended = false; };

async function calSend(url, body) {
  CAL.error = "";
  try {
    const out = await post(url, body);
    if (!out.ok) CAL.error = out.msg || "안 됐어요";
    return out;
  } catch (e) { CAL.error = "서버와 연결이 끊겼어요"; return { ok: false }; }
}

const camCorners = () => CAL.corners.map(toCam);

async function checkPoints() {
  if (CAL.corners.length < 4) return;
  const out = await calSend("/api/calib/check", { corners: camCorners(), ...measures() });
  CAL.points = out.ok ? out.points.map(toView) : null;
  CAL.warn = out.warn || "";
}

$("deskStage").addEventListener("click", (e) => {
  if (!CAL.open || CAL.was || CAL.corners.length >= 4) return;
  const r = $("deskImg").getBoundingClientRect();
  CAL.ended = false;
  CAL.corners.push([Math.round(((e.clientX - r.left) / r.width) * CAL.size[0]), Math.round(((e.clientY - r.top) / r.height) * CAL.size[1])]);
  checkPoints();
});
["gridW", "gridD", "eyeD", "eyeH"].forEach((id) => { $(id).onchange = checkPoints; });
let modeBusy = false, modeWhy = 0;
async function setMode(mode) {
  modeBusy = true;
  let why = "";
  try {
    const out = await post("/api/mode", { mode });
    if (!out.ok) why = out.msg;
  } catch (e) { why = "서버와 연결이 끊겼어요"; }
  modeBusy = false;
  $("modeNote").textContent = why;
  clearTimeout(modeWhy);
  if (why) modeWhy = setTimeout(() => { $("modeNote").textContent = ""; }, 8000);
}
$("modeGaze").onclick = () => setMode("gaze");
$("modeVoice").onclick = () => setMode("voice");

let cardsBusy = false, cardsWhy = 0;
$("cardsOn").onchange = async () => {
  cardsBusy = true;
  try {
    const out = await post("/api/cards", { on: $("cardsOn").checked });
    if (!out.ok) { $("cardsNote").textContent = out.msg; clearTimeout(cardsWhy); cardsWhy = setTimeout(() => { $("cardsNote").textContent = ""; }, 8000); }
  } catch (e) { $("cardsNote").textContent = "서버와 연결이 끊겼어요"; }
  cardsBusy = false;
};
$("btnTurn").onclick = () => {
  const cam = camCorners(), pts = CAL.points && CAL.points.map(toCam);
  TURN.n = (TURN.n + 1) % 4;
  CAL.corners = cam.map(toView);                         // 찍던 점도 같이 돌린다
  CAL.points = pts && pts.map(toView);
  try { localStorage.setItem("deskTurn", TURN.n); } catch (e) { /* 이번에만 쓴다 */ }
  showTurn();
};
showTurn();
$("btnCalib").onclick = () => { clearPoints(); CAL.open = true; };
$("calClose").onclick = () => { clearPoints(); CAL.open = false; };
$("calRedo").onclick = clearPoints;
$("calGaze").onclick = () => calSend("/api/calib/start", { corners: camCorners(), ...measures() });
$("calGazeOnly").onclick = () => calSend("/api/calib/start");
$("calKeep").onclick = () => calSend("/api/calib/keep");
$("calDesk").onclick = async () => {
  if ((await calSend("/api/calib/desk", { corners: camCorners(), ...measures() })).ok) { clearPoints(); CAL.open = false; }
};

$("btnStart").onclick = async () => {
  busy = true;
  try {
    const d = await post("/api/start");
    if (!d.ok) $("stateMsg").textContent = d.msg;
  } finally { busy = false; }
};
$("btnUndo").onclick = async () => {
  busy = true;
  try {
    const d = await post("/api/undo", { id: undoId });
    if (!d.ok) $("stateMsg").textContent = d.msg;
  } finally { busy = false; }
};
$("btnStop").onclick = () => stopNow("버튼");
document.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); stopNow("Space"); }
});

// 시연(--mouse): 책상 화면 위 마우스 위치를 시선 대신 보낸다. 가만히 있어도 0.1초마다 다시 보낸다 (흐름은 0.5초 넘은 시선을 버림)
const MOUSE = { on: false, size: [640, 480], u: null, v: null };
$("deskStage").addEventListener("mousemove", (e) => {
  const r = $("deskImg").getBoundingClientRect();
  MOUSE.u = ((e.clientX - r.left) / r.width) * MOUSE.size[0];
  MOUSE.v = ((e.clientY - r.top) / r.height) * MOUSE.size[1];
});
$("deskStage").addEventListener("mouseleave", () => { MOUSE.u = MOUSE.v = null; });
setInterval(() => {
  if (!MOUSE.on) return;
  const [u, v] = MOUSE.u === null ? [null, null] : toCam([MOUSE.u, MOUSE.v]);
  post("/api/mouse", { u, v }).catch(() => {});
}, 100);

function refreshImg(img, url) {
  // 이전 사진을 다 받은 뒤에만 다음 사진을 부른다 (밀리지 않게)
  const next = () => setTimeout(() => { img.src = `${url}?t=${Date.now()}`; }, 120);
  img.onload = next;
  img.onerror = () => setTimeout(next, 800);
  img.src = `${url}?t=${Date.now()}`;
}
refreshImg($("deskImg"), "/api/desk.jpg");
refreshImg($("faceImg"), "/api/face.jpg");
setInterval(tick, 100);
tick();
