// 시선으로 물건 건네기 화면. 서버(fetch_app.py)의 /api/flow를 0.1초마다 읽어 그린다. 영상은 저장하지 않는다.
"use strict";
const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";
const ROBOT_WORDS = { idle: "기다리는 중", working: "일하는 중", handover: "건네주는 중", returning: "돌아가는 중",
  stopping: "멈추는 중", stopped: "멈춤 (직원 확인 필요)", error: "멈춤 (오류, 직원 확인 필요)" };
const RESULT_TAG = { "예": "yes", "아니오": "no", "무응답": "no" };
let lastSpeech = null, busy = false, undoId = "", lastHist = "";

// 책상 화면을 보는 방향. 보이는 것만 바꾼다: 서버와 저장 파일의 좌표는 늘 카메라 화소 그대로.
//  - 위에서 본 화면: 서버가 책상 점 4개로 만든 행렬(topview.py)로 그림을 편다
//  - 90도 돌리기: 처음 값 1은 로봇 베이스가 카메라 왼쪽에 있어 위로 오게 (2026-12-28 사용자)
// 고른 값은 이 브라우저에 남는다
const keep = {
  get(k, v) { try { const x = localStorage.getItem(k); return x === null ? v : x; } catch (e) { return v; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* 이번에만 쓴다 */ } },
};
const VIEW = { n: +keep.get("deskTurn", 1) & 3, top: keep.get("deskTop", "1") === "1", cam: [640, 480], size: [480, 640], m: null, inv: null, key: "", flat: false };
const mul = (a, b) => [0, 3, 6].flatMap((r) => [0, 1, 2].map((c) => a[r] * b[c] + a[r + 1] * b[c + 3] + a[r + 2] * b[c + 6]));
const inverse = ([a, b, c, d, e, f, g, h, i]) => {
  const k = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  return [e * i - f * h, c * h - b * i, b * f - c * e, f * g - d * i, a * i - c * g, c * d - a * f, d * h - e * g, b * g - a * h, a * e - b * d].map((v) => v / k);
};
const at = (m, [x, y]) => { const w = m[6] * x + m[7] * y + m[8]; return [(m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w]; };
const toView = (p) => at(VIEW.m, p);
const toCam = (p) => at(VIEW.inv, p);
const inFront = ([x, y]) => VIEW.m[6] * x + VIEW.m[7] * y + VIEW.m[8] > 0;

function setView(cam, top) {
  const key = JSON.stringify([cam, top, VIEW.n]);
  if (key === VIEW.key) return;
  VIEW.key = key;
  VIEW.cam = cam;
  VIEW.flat = !!top;
  const [w, h] = top ? top.size : cam;
  const turn = [[1, 0, 0, 0, 1, 0, 0, 0, 1], [0, -1, h, 1, 0, 0, 0, 0, 1], [-1, 0, w, 0, -1, h, 0, 0, 1], [0, 1, 0, -1, 0, w, 0, 0, 1]][VIEW.n];
  VIEW.m = top ? mul(turn, top.m) : turn;
  VIEW.inv = inverse(VIEW.m);
  VIEW.size = VIEW.n % 2 ? [h, w] : [w, h];
  GAZE.now = GAZE.to = null;
  placeImg();
}

function placeImg() {
  // 사진을 카메라 크기로 놓고 같은 행렬로 옮긴다 (겹쳐 그리는 선과 똑같은 계산)
  const [vw, vh] = VIEW.size, s = $("deskStage"), i = $("deskImg").style;
  s.style.aspectRatio = `${vw}/${vh}`;
  s.style.maxWidth = `calc(78vh * ${vw / vh})`;
  const k = s.clientWidth / vw, m = VIEW.m;
  if (!m) return;
  i.width = `${VIEW.cam[0]}px`;
  i.height = `${VIEW.cam[1]}px`;
  i.transform = `scale(${k}) matrix3d(${[m[0], m[3], 0, m[6], m[1], m[4], 0, m[7], 0, 0, 1, 0, m[2], m[5], 0, m[8]].join(",")})`;
  for (const id of ["overlay", "gazeLayer"]) $(id).setAttribute("viewBox", `0 0 ${vw} ${vh}`);
}
new ResizeObserver(() => placeImg()).observe($("deskStage"));
const onStage = (e) => {                                   // 마우스 자리 → 카메라 화소
  const r = $("deskStage").getBoundingClientRect();
  return toCam([((e.clientX - r.left) / r.width) * VIEW.size[0], ((e.clientY - r.top) / r.height) * VIEW.size[1]]);
};

function turnView(d) {
  // 서버가 준 책상 좌표를 모두 보이는 방향으로 바꾼다. 점을 찍는 동안은 전에 찍은 점으로 편 그림을 쓰지 않는다
  setView(d.desk_size, VIEW.top && !(CAL.open && !d.calib.active) ? d.top : null);
  for (const it of [...d.flow.items, ...(d.flow.skipped || [])]) {
    if (!it.box) continue;                                 // 말로만 부를 수 있는 것 (자리를 모르는 과자)
    const [a, b, c, e] = it.box, q = [[a, b], [c, b], [c, e], [a, e]].map(toView), xs = q.map((p) => p[0]), ys = q.map((p) => p[1]);
    it.box = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
    if (it.poly) it.poly = it.poly.map(toView);
  }
  d.cards = d.cards.map(toView);
  if (d.center) d.center = toView(d.center);
  d.gaze.at = d.gaze.spot && inFront(d.gaze.spot) ? toView(d.gaze.spot) : null;
  if (d.calib.dot) d.calib.dot = toView(d.calib.dot);
  if (d.snack) d.snack = toView(d.snack);
}

// 내 시선: 서버는 1초 10번 알려 준다. 그 사이를 이어 부드럽게 옮긴다 (보이는 것만. 고르는 계산은 서버의 값 그대로)
const GAZE = { on: keep.get("gazeOn", "1") === "1", to: null, now: null, trail: [], t: 0 };
function gazeFrame(t) {
  requestAnimationFrame(gazeFrame);
  const g = $("gazeLayer"), dt = Math.min((t - GAZE.t) / 1000, 0.1);
  GAZE.t = t;
  if (!GAZE.on || !GAZE.to) { if (g.firstChild) g.replaceChildren(); GAZE.now = null; GAZE.trail = []; return; }
  const k = 1 - Math.exp(-dt / 0.09), [w, h] = VIEW.size;
  GAZE.now = GAZE.now ? GAZE.now.map((v, i) => v + (GAZE.to[i] - v) * k) : [...GAZE.to];
  GAZE.trail = [...GAZE.trail.slice(-11), GAZE.now];
  const [x, y] = GAZE.now, cx = Math.min(Math.max(x, 18), w - 18), cy = Math.min(Math.max(y, 18), h - 18);
  g.replaceChildren();
  GAZE.trail.forEach(([a, b], i) => el("circle", { class: "trail", cx: a, cy: b, r: 2 + i * 0.6, opacity: (i / 40).toFixed(2) }, g));
  const dot = el("g", { class: cx !== x || cy !== y ? "out" : "" }, g);       // 책상 밖을 보면 가장자리에 점선으로
  el("circle", { class: "dot", cx, cy, r: 17 }, dot);
  el("circle", { class: "core", cx, cy, r: 4 }, dot);
}
function gazeChip(d, talk, ready) {
  GAZE.to = d.gaze.at || (d.gaze.state === "blink" ? GAZE.to : null);           // 눈을 깜빡이는 동안은 그 자리에
  const out = GAZE.to && (GAZE.to[0] < 0 || GAZE.to[1] < 0 || GAZE.to[0] > VIEW.size[0] || GAZE.to[1] > VIEW.size[1]);
  $("gazeChip").hidden = talk || !GAZE.on || d.calib.active || CAL.open;
  $("gazeChip").textContent = !ready ? "보정하면 내 시선이 여기에 보여요" : !d.cams.face ? "얼굴 카메라 연결 안 됨" : d.gaze.state === "noface" ? "얼굴이 안 보여요"
    : d.gaze.state === "blink" ? "눈 감음" : out ? "책상 밖을 보고 있어요" : "내 시선";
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
  svg.replaceChildren();
  if (CAL.open || d.calib.active) return drawCalib(svg, d.calib);
  const pick = f.state === "confirm" || f.state === "run" ? f.target : null;
  f.items.forEach((it, i) => {
    if (!it.box) return;
    const cls = "obj" + (i === pick ? " pick" : i === f.looking ? " look" : "");
    if (it.poly && it.poly.length > 2) el("polygon", { class: cls, points: it.poly.map((p) => p.join(",")).join(" ") }, svg);
    const t = el("text", { x: (it.box[0] + it.box[2]) / 2, y: Math.max(it.box[1] - 10, 24), "text-anchor": "middle" }, svg);
    t.textContent = it.label;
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
    const [x, y] = d.cards[k], p = f.state === "confirm" ? f.confirm[k ? "no" : "yes"] || 0 : 0, w = 104, h = 58;
    const g = el("g", { class: `yn ${k ? "no" : "yes"}${p > 0 ? " on" : ""}` }, svg);
    el("rect", { class: "base", x: x - w / 2, y: y - h / 2, width: w, height: h, rx: 12 }, g);
    if (p > 0) el("rect", { class: "fill", x: x - w / 2, y: y - h / 2, width: w * p, height: h, rx: 12 }, g);
    el("text", { x, y: y + 9, "text-anchor": "middle" }, g).textContent = word;
  });
  if (f.state === "align") {
    const [x, y] = d.center, r = 26, len = 2 * Math.PI * r;
    el("circle", { class: "align-mark", cx: x, cy: y, r: 8 }, svg);
    el("circle", { class: "ring", cx: x, cy: y, r, "stroke-dasharray": `${len * f.align} ${len}`, transform: `rotate(-90 ${x} ${y})` }, svg);
  }
  if (d.snack && ![...f.items, ...(f.skipped || [])].some((it) => it.box && it.label === "과자")) {
    el("circle", { class: "edge", cx: d.snack[0], cy: d.snack[1], r: 24, "stroke-dasharray": "6 5" }, svg);
    el("text", { x: d.snack[0], y: d.snack[1] + 46, "text-anchor": "middle" }, svg).textContent = "과자 자리";
  }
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
  $("subText").textContent = talk ? "[시작]을 누르고 \"물 줘\", \"과자 줘\", \"휴지 줘\"처럼 말씀하세요"
    : "[시작]을 누르고 필요한 물건을 3초 바라보세요. 물병을 보면 물을 따라 드려요";
  pill("pillEngine", true, `시선 ${d.engine}`);
  const ready = d.calibrated && !!d.table;
  pill("pillCalib", ready, ready ? "보정 있음" : "보정 없음");
  pill("pillFace", d.cams.face, d.mouse ? "얼굴 카메라 안 씀" : `얼굴 카메라 ${d.cams.fps || 0}장/초`);
  MOUSE.on = d.mouse;
  $("faceCard").hidden = d.mouse || talk;
  pill("pillDesk", d.cams.desk);
  const ri = d.robot_info || {};
  pill("pillRobot", ri.connected, ri.connected ? `로봇 ${ROBOT_WORDS[ri.state] || ri.state || ""}` : "로봇 연결 안 됨");
  const real = d.robot_mode === "real";
  $("modeBanner").textContent = real ? "⚠ 실제 로봇 — 비상정지 버튼 옆에 사람이 있어야 합니다. " + (d.managed ? "사람 감시를 켰는지 확인하세요" : "사람 감시 기능은 아직 없습니다")
    : d.robot_mode === "mock-inapp" ? "모의 실행 (화면 안의 가짜 로봇, 장비 안 움직임)" : d.robot_mode === "manager" ? "모의 실행 (manager에 연결, 가짜 팔)" : `모의 실행 (로봇 서버 ${d.robot_url}, 가짜 팔)`;
  $("modeBanner").classList.toggle("real", real);
  $("stateCard").dataset.state = f.state;
  $("stateName").textContent = f.name;
  const cut = f.state === "confirm" ? f.message.indexOf("?") + 1 : 0;      // 질문은 크게, 답하는 방법은 아래에 작게
  $("stateMsg").textContent = cut ? f.message.slice(0, cut) : f.message;
  $("stateMore").textContent = cut ? f.message.slice(cut).trim() : "";
  $("robotLine").textContent = f.state === "run" && f.robot.state ? `로봇: ${ROBOT_WORDS[f.robot.state] || f.robot.state}` : "";
  $("btnStart").disabled = busy || ["align", "select", "confirm", "run"].includes(f.state) || !(ready || talk) || d.calib.active;
  undoId = (ri.undo && ri.undo.id) || "";
  $("btnUndo").disabled = busy || !undoId || d.calib.active || ri.state !== "idle" || ["align", "select", "confirm", "run"].includes(f.state);
  const managed = !!d.managed;
  $("managerButtons").hidden = !managed;
  $("btnRelease").hidden = !(managed && ri.state === "stopped");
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
  gazeChip(d, talk, ready);
  if (!d.gaze.at && d.gaze.state !== "blink") GAZE.to = null;
  $("answerBig").hidden = !f.answer;
  $("answerBig").textContent = f.answer;
  $("answerBig").className = "answer " + (f.answer === "예" ? "yes" : "no");
  $("topOn").checked = VIEW.top;
  $("topOn").disabled = CAL.open;
  $("gazeOn").checked = GAZE.on;
  $("gazeOn").disabled = talk;
  $("btnSnack").disabled = SNACK.busy || going || CAL.open || d.calib.active;
  $("btnSnack").textContent = SNACK.pick ? "그만두기" : d.snack ? "과자 자리 바꾸기" : "과자 자리 정하기";
  if (CAL.open || going) SNACK.pick = false;
  $("deskStage").classList.toggle("pick", SNACK.pick || (CAL.open && !d.calib.active && CAL.corners.length < 4));
  $("stageNote").className = "note" + (NOTE.text ? " bad" : "");
  $("stageNote").textContent = NOTE.text || (SNACK.pick ? "책상 화면에서 과자가 놓인 곳을 누르세요. 같은 곳을 다시 정하려면 언제든 바꿀 수 있어요"
    : CAL.open ? "" : d.cards_on && !d.table ? "책상 점을 찍으면(위치·시선 보정) 1번·2번 점에 예·아니오 카드가 나타나요" : !ready && !talk ? "보정이 없습니다. [위치·시선 보정]을 눌러 책상 점을 찍고 시선을 맞춰 주세요"
    : VIEW.top && d.table && !d.top ? "카메라가 너무 누워 있어 위에서 본 화면으로 펼 수 없어요. 원래 화면을 보여 드려요" : "");
  $("segInfo").textContent = `물건 찾기: ${d.seg} · 책상 ${d.setup}`;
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
const CAL = { open: false, corners: [], points: null, warn: "", error: "", was: false };

function drawCalib(svg, c) {
  if (c.active) {
    const [x, y] = c.dot, r = 28, len = 2 * Math.PI * r;
    el("circle", { class: "align-mark", cx: x, cy: y, r: 10 }, svg);
    el("circle", { class: "ring", cx: x, cy: y, r, "stroke-dasharray": `${len * c.progress} ${len}`, transform: `rotate(-90 ${x} ${y})` }, svg);
    el("text", { x, y: y - 38, "text-anchor": "middle" }, svg).textContent = `${c.number}번`;
    return;
  }
  const corners = CAL.corners.map(toView);                 // 찍은 점은 카메라 화소로 갖고 있다
  if (corners.length > 1) el(corners.length === 4 ? "polygon" : "polyline", { class: "edge", points: corners.map((p) => p.join(",")).join(" ") }, svg);
  corners.forEach(([x, y]) => el("circle", { class: "corner", cx: x, cy: y, r: 6 }, svg));
  (CAL.points || []).map(toView).forEach(([x, y], i) => {
    el("circle", { class: "edge", cx: x, cy: y, r: 14 }, svg);
    el("text", { x: x + 18, y: y - 10 }, svg).textContent = i + 1;
  });
}

function calibPanel(d, f) {
  const c = d.calib, n = CAL.corners.length, working = ["align", "select", "confirm", "run"].includes(f.state);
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

async function checkPoints() {
  if (CAL.corners.length < 4) return;
  const out = await calSend("/api/calib/check", { corners: CAL.corners, ...measures() });
  CAL.points = out.ok ? out.points : null;
  CAL.warn = out.warn || "";
}

const SNACK = { pick: false, busy: false }, NOTE = { text: "", timer: 0 };
function warn(text) {
  NOTE.text = text;
  clearTimeout(NOTE.timer);
  NOTE.timer = setTimeout(() => { NOTE.text = ""; }, 8000);
}
$("deskStage").addEventListener("click", async (e) => {
  if (!VIEW.m) return;
  const p = onStage(e).map(Math.round);
  if (SNACK.pick) {
    SNACK.pick = false;
    SNACK.busy = true;
    try {
      const out = await post("/api/snack", { u: p[0], v: p[1] });
      if (!out.ok) warn(out.msg);
    } catch (err) { warn("서버와 연결이 끊겼어요"); }
    SNACK.busy = false;
    return;
  }
  if (!CAL.open || CAL.was || CAL.corners.length >= 4) return;
  CAL.ended = false;
  CAL.corners.push(p);
  checkPoints();
});
$("btnSnack").onclick = () => { SNACK.pick = !SNACK.pick; };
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

let cardsBusy = false;
$("cardsOn").onchange = async () => {
  cardsBusy = true;
  try {
    const out = await post("/api/cards", { on: $("cardsOn").checked });
    if (!out.ok) warn(out.msg);
  } catch (e) { warn("서버와 연결이 끊겼어요"); }
  cardsBusy = false;
};
$("topOn").onchange = () => { VIEW.top = $("topOn").checked; keep.set("deskTop", VIEW.top ? 1 : 0); };
$("gazeOn").onchange = () => { GAZE.on = $("gazeOn").checked; keep.set("gazeOn", GAZE.on ? 1 : 0); };
$("btnTurn").onclick = () => { VIEW.n = (VIEW.n + 1) % 4; keep.set("deskTurn", VIEW.n); };
$("btnCalib").onclick = () => { clearPoints(); CAL.open = true; };
$("calClose").onclick = () => { clearPoints(); CAL.open = false; };
$("calRedo").onclick = clearPoints;
$("calGaze").onclick = () => calSend("/api/calib/start", { corners: CAL.corners, ...measures() });
$("calGazeOnly").onclick = () => calSend("/api/calib/start");
$("calKeep").onclick = () => calSend("/api/calib/keep");
$("calDesk").onclick = async () => {
  if ((await calSend("/api/calib/desk", { corners: CAL.corners, ...measures() })).ok) { clearPoints(); CAL.open = false; }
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
$("btnNurse").onclick = () => post("/api/nurse", {});
$("btnRelease").onclick = () => confirm("로봇 주변에 사람과 걸리는 것이 없는지 확인했나요?") && post("/api/release", {});
document.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); stopNow("Space"); }
});

// 시연(--mouse): 책상 화면 위 마우스 위치를 시선 대신 보낸다. 가만히 있어도 0.1초마다 다시 보낸다 (흐름은 0.5초 넘은 시선을 버림)
const MOUSE = { on: false, u: null, v: null };
$("deskStage").addEventListener("mousemove", (e) => { if (VIEW.m) [MOUSE.u, MOUSE.v] = onStage(e); });
$("deskStage").addEventListener("mouseleave", () => { MOUSE.u = MOUSE.v = null; });
setInterval(() => {
  if (!MOUSE.on) return;
  post("/api/mouse", { u: MOUSE.u, v: MOUSE.v }).catch(() => {});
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
requestAnimationFrame(gazeFrame);
tick();
