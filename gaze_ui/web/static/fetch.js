// 시선으로 물건 건네기 화면. 서버(fetch_app.py)의 /api/flow를 0.1초마다 읽어 그린다. 영상은 저장하지 않는다.
"use strict";
const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";
const ROBOT_WORDS = { idle: "기다리는 중", working: "가져오는 중", handover: "건네주는 중", returning: "돌아가는 중",
  stopping: "멈추는 중", stopped: "멈춤 (직원 확인 필요)", error: "멈춤 (오류, 직원 확인 필요)" };
const RESULT_TAG = { "예": "yes", "아니오": "no", "무응답": "no" };
let lastSpeech = 0, busy = false, undoId = "", lastHist = "";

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
function browserSpeak(text) {
  if (!("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "ko-KR";
  window.speechSynthesis.speak(u);
}
function speak(id, text, natural) {
  if (audio) { audio.pause(); audio = null; }         // 새 안내가 오면 앞의 것은 끊는다
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  if (!natural) return browserSpeak(text);
  const a = audio = new Audio(`/api/speech/${id}.mp3`);
  let done = false;
  const fallback = () => {
    if (done || audio !== a) return;
    done = true;
    a.pause();
    audio = null;
    browserSpeak(text);
  };
  const late = setTimeout(fallback, 3000);           // 3초 안에 소리가 시작 안 되면 브라우저 음성
  a.onplaying = () => { done = true; clearTimeout(late); };
  a.onerror = () => { clearTimeout(late); fallback(); };
  a.play().catch(() => { clearTimeout(late); fallback(); });
}

function draw(d) {
  const svg = $("overlay"), f = d.flow;
  const [w, h] = d.desk_size;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.replaceChildren();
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
  ["예", "아니오"].forEach((word, k) => {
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
  if (f.state === "select") rows = f.items.map((it, i) => ({ name: it.label, v: f.progress[i] || 0, cls: "" }));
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
  const f = d.flow;
  pill("pillEngine", true, `시선 ${d.engine}`);
  pill("pillCalib", d.calibrated, d.calibrated ? "보정 있음" : "보정 없음");
  pill("pillFace", d.cams.face, d.mouse ? "얼굴 카메라 안 씀" : `얼굴 카메라 ${d.cams.fps || 0}장/초`);
  MOUSE.on = d.mouse;
  MOUSE.size = d.desk_size;
  $("faceCard").hidden = d.mouse;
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
  $("btnStart").disabled = busy || ["align", "select", "confirm", "run"].includes(f.state) || !d.calibrated;
  undoId = (ri.undo && ri.undo.id) || "";
  $("btnUndo").disabled = busy || !undoId || ri.state !== "idle" || ["align", "select", "confirm", "run"].includes(f.state);
  $("btnUndo").textContent = undoId ? `${ri.undo.name} 되돌리기` : "되돌리기";
  $("deskMsg").hidden = d.cams.desk;
  $("faceBadge").textContent = !d.cams.face ? "연결 안 됨" : { ok: "시선 잡힘", blink: "눈 감음", noface: "얼굴이 안 보여요" }[d.gaze.state];
  $("faceBadge").className = "badge " + (d.cams.face && d.gaze.state === "ok" ? "ok" : "bad");
  $("segInfo").textContent = `물건 찾기: ${d.seg} · 책상 ${d.setup}`;
  $("setupNote").innerHTML = d.calibrated ? "" : `시선 보정이 없습니다. 이 화면을 끄고 먼저 실행하세요: <code></code>`;
  if (!d.calibrated) $("setupNote").querySelector("code").textContent = d.calib_cmd;
  draw(d);
  bars(f);
  history(f.history);
  if (d.speech && d.speech[0] !== lastSpeech) {
    if (lastSpeech) speak(d.speech[0], d.speech[1], d.voice !== "browser");
    lastSpeech = d.speech[0];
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
  if (MOUSE.on) post("/api/mouse", { u: MOUSE.u, v: MOUSE.v }).catch(() => {});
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
