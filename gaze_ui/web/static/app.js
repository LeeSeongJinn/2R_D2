// ───────── 공용 ─────────
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const sleep = ms => new Promise(r => setTimeout(r, ms));
const COLORS = ["#ffb020", "#38bdf8", "#a78bfa", "#f472b6", "#34d399", "#fb7185", "#facc15", "#60a5fa"];
const IGNORE = 1000, GRACE = 400;                // 화면 전환 직후 무시, 잠깐 벗어남 허용(ms)

const S = Object.assign({ dwell: 3, hold: 1.5, pad: 60, smooth: 1 },
  JSON.parse(localStorage.getItem("gazeSettings") || "{}"));
const saveS = () => localStorage.setItem("gazeSettings", JSON.stringify(S));

let state = { items: [], desk_size: [640, 480] };
let mode = null;                                  // 지금 화면의 { tick, stop }

// 서버 요청. 응답이 없으면 ms 뒤 포기하고 오류를 냅니다 (예전엔 여기서 무한정 멈췄음).
async function api(path, body, ms = 10000) {
  const ctl = new AbortController(), t = setTimeout(() => ctl.abort(), ms);
  try {
    const opt = body === undefined ? {} :
      { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
    const r = await fetch(path, { ...opt, signal: ctl.signal });
    if (!r.ok) throw new Error(`${path} ${r.status}`);
    return await r.json();
  } finally { clearTimeout(t); }
}
function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(toast.h); toast.h = setTimeout(() => t.classList.remove("show"), 2200);
}
// 카메라 영상: 사진 한 장을 받으면 곧바로 다음 장을 받습니다. 연결을 오래 붙잡지 않아요.
const feeds = new Map();
function feed(img, url) {                         // url 없이 부르면 멈춤
  feeds.get(img)?.(); feeds.delete(img);
  if (!url) { img.removeAttribute("src"); return; }
  let on = true;
  const next = () => { if (on) img.src = url + "?t=" + Date.now(); };
  img.onload = () => { if (!on) return; img.dataset.ok = "1"; setTimeout(next, 40); };
  img.onerror = () => { if (!on) return; img.dataset.ok = ""; setTimeout(next, 800); };
  feeds.set(img, () => { on = false; img.onload = img.onerror = null; });
  next();
}

// 내 얼굴 보기 (버튼으로 켜고 끔)
let faceView = false;
function applyFace() {
  $("#faceFig").hidden = !faceView;
  $("#btnFace").textContent = faceView ? "내 얼굴 숨기기" : "내 얼굴 보기";
  feed($("#dFace"), faceView && $("#dash").classList.contains("show") ? "/api/face.jpg" : null);
  $("#pFace").hidden = !faceView;
  $("#pFaceBtn").firstChild.textContent = faceView ? "내 얼굴 숨기기 " : "내 얼굴 보기 ";
  feed($("#pFaceImg"), faceView && $("#patient").classList.contains("show") ? "/api/face.jpg" : null);
}
function toggleFace() { faceView = !faceView; applyFace(); }
$("#btnFace").addEventListener("click", toggleFace);
$("#pFaceBtn").addEventListener("click", toggleFace);
addEventListener("keydown", e => {                // 환자 화면 단축키
  if (!$("#patient").classList.contains("show")) return;
  const k = e.key.toLowerCase();
  if (k === "f") toggleFace();
  else if (k === "r") go("align");
  else if (k === "c") go("calib");
  else if (k === " " && !$("#robot").hidden) { e.preventDefault(); robotStop("Space"); }
});

// ───────── 로봇 ─────────
const STOP_DWELL = 3;                              // 멈춤 버튼을 이만큼 보면 멈춘다 (초). 실험 동안만 3, 원래 0.8 (2026-12-23 사용자 결정). 클릭·Space는 바로 멈춘다
const ROBOT_END = { picked: "뽑았어요. 직원이 받아 드릴게요", handed: "건네드렸어요", returned: "받지 않으셔서 제자리에 돌려놨어요", missed: "잘 못 잡았어요. 다시 골라 주세요",
  refused: "가져올 수 없어요", cancelled: "취소했어요", recovered: "다시 고를 수 있어요", stopped: "멈췄어요", error: "멈췄어요" };
const ROBOT_NAME = { idle: "기다리는 중", working: "가져오는 중", handover: "건네주는 중", stopping: "멈추는 중", stopped: "멈춤", error: "멈춤(오류)" };
async function robotStop(by) {
  toast("멈춤!");
  for (let i = 0; i < 3; i++) {                     // 못 보내면 다시
    try { await api("/api/robot/stop", { by }, 2500); return; } catch { await sleep(200); }
  }
  toast("멈춤을 보내지 못했어요. 비상정지 버튼을 누르세요");
}
$("#rStop").addEventListener("click", () => robotStop("클릭"));

// ───────── 시선 받기 (서버 → 브라우저) ─────────
// 서버는 화면 비율(0~1) 좌표를 보냅니다. 브라우저에서
//   1) 위치 맞추기 결과로 밀림/좁아짐을 고치고  2) 떨림을 줄인 뒤  3) 픽셀로 바꿉니다.

// 떨림 줄이기 (One Euro 필터): 가만히 볼 때는 강하게 부드럽게, 눈을 크게 옮길 때는 빠르게 따라감
class OneEuro {
  constructor(minCut, beta) { this.minCut = minCut; this.beta = beta; this.t = null; }
  filter(x, t) {
    if (this.t === null) { this.t = t; this.x = x; this.dx = 0; return x; }
    const dt = Math.max(0.001, (t - this.t) / 1000); this.t = t;
    const alpha = cut => { const r = 2 * Math.PI * cut * dt; return r / (r + 1); };
    this.dx += alpha(1.0) * ((x - this.x) / dt - this.dx);
    this.x += alpha(this.minCut + this.beta * Math.abs(this.dx)) * (x - this.x);
    return this.x;
  }
}
// [가만히 볼 때 부드러움(작을수록 부드럽고 느림), 움직일 때 따라가는 정도]
const SMOOTH = [[1.0, 0.003], [0.4, 0.0018], [0.2, 0.0012]];   // 약하게, 보통, 강하게
const MED_N = 5;                                     // 최근 5개(약 0.17초)의 중앙값으로 튀는 값 버리기
let fx, fy, hist = [];
function resetFilter() { const [m, b] = SMOOTH[S.smooth] ?? SMOOTH[1]; fx = new OneEuro(m, b); fy = new OneEuro(m, b); hist = []; }
function median(a) { const s = [...a].sort((p, q) => p - q), n = s.length; return n % 2 ? s[n >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2; }
resetFilter();

localStorage.removeItem("gazeCorr");               // 예전 브라우저 쪽 위치 보정은 더 이상 안 씀 (서버가 학습)

const gaze = { face: false, blink: false, p: null, at: 0, pose: null, poseSince: 0 };
new EventSource("/events/gaze").onmessage = e => {
  const g = JSON.parse(e.data), now = performance.now();
  if (now - gaze.at > 500) resetFilter();           // 오래 끊겼다가 다시 오면 처음부터
  gaze.face = g.face; gaze.blink = g.blink; gaze.at = now;
  if (g.pose !== gaze.pose) { gaze.pose = g.pose; gaze.poseSince = now; }
  if (g.x !== null) {
    hist.push([g.x, g.y]); if (hist.length > MED_N) hist.shift();
    const mx = median(hist.map(v => v[0])), my = median(hist.map(v => v[1]));
    gaze.p = [fx.filter(mx * innerWidth, now), fy.filter(my * innerHeight, now)];
  } else if (!g.face) { gaze.p = null; resetFilter(); }   // 깜빡일 때는 마지막 위치 유지
};
const fresh = () => performance.now() - gaze.at < 500;
const gazePoint = () => (fresh() ? gaze.p : null);

// 같은 대상을 hold초 보면 그 번호를 돌려줌. 깜빡임과 짧은 이탈은 봐줌.
class Dwell {
  constructor(sec, ignore = IGNORE) { this.hold = sec * 1000; this.ignore = ignore; this.t0 = performance.now(); this.cand = null; this.since = 0; this.away = null; }
  update(cur, blink) {
    const now = performance.now();
    if (now - this.t0 < this.ignore || blink) return null;
    if (cur !== null && cur === this.cand) this.away = null;
    else if (this.cand !== null && (this.away === null || now - this.away < GRACE)) this.away ??= now;
    else { this.cand = cur; this.since = now; this.away = null; }
    return this.cand !== null && now - this.since >= this.hold ? this.cand : null;
  }
  progress() { return this.cand === null ? 0 : Math.min(1, (performance.now() - this.since) / this.hold); }
}

// 시선 p가 들어간 요소 번호. S.pad 만큼 넓게 보고, 겹치면 중심이 가까운 쪽.
function hitTest(p, els) {
  if (!p) return null;
  let best = null, bd = Infinity;
  els.forEach((el, i) => {
    const r = el.getBoundingClientRect(), P = S.pad;
    if (p[0] >= r.left - P && p[0] <= r.right + P && p[1] >= r.top - P && p[1] <= r.bottom + P) {
      const d = (p[0] - r.left - r.width / 2) ** 2 + (p[1] - r.top - r.height / 2) ** 2;
      if (d < bd) { bd = d; best = i; }
    }
  });
  return best;
}
function paint(els, dw) {
  els.forEach((el, i) => {
    el.classList.toggle("on", i === dw.cand);
    const ring = $(".ring", el); if (ring) ring.style.setProperty("--p", i === dw.cand ? dw.progress() : 0);
  });
}

(function loop() {
  if (mode?.tick) mode.tick();
  const dot = $("#dot"), p = gazePoint();
  const show = p && mode?.fs && !mode.noDot;                     // 전체 화면에서는 시선을 늘 표시
  dot.style.display = show ? "block" : "none";
  if (show) dot.style.transform = `translate(${p[0]}px, ${p[1]}px)`;
  const warn = $("#poseWarn"), bad = mode?.fs && !mode.noDot && fresh() && gaze.pose && performance.now() - gaze.poseSince > 1000;
  warn.hidden = !bad;
  if (bad) $("#poseText").textContent = gaze.pose;
  requestAnimationFrame(loop);
})();

// ───────── 화면 전환 ─────────
function show(id) { $$(".screen").forEach(s => s.classList.toggle("show", s.id === id)); }
async function enterFS() {
  if (!document.fullscreenElement) { try { await document.documentElement.requestFullscreen(); } catch { } }
  await sleep(300);                               // 크기가 바뀐 뒤 배치
}
document.addEventListener("fullscreenchange", () => {
  if (!document.fullscreenElement && mode?.fs) go("dash");   // ESC → 대시보드
});
let back = "dash";                                  // 보정/위치 맞추기가 끝나면 돌아갈 화면
function go(id) {
  if (id === "calib" || id === "align") back = $("#patient").classList.contains("show") ? "patient" : "dash";
  mode?.stop?.(); mode = null;
  const starts = { dash: startDash, setup: startSetup, calib: startCalib, align: startAlign, test: startTest, bench: startBench, patient: startPatient };
  starts[id]();
}
function goBack() { const b = back; back = "dash"; go(b); }
document.addEventListener("click", e => { const b = e.target.closest("[data-go]"); if (b) go(b.dataset.go); });

// ───────── 대시보드 ─────────
async function refreshState() {
  try { state = await api("/api/state"); } catch { toast("서버와 연결이 안 돼요. run_web.sh가 켜져 있는지 확인하세요"); }
  return state;
}

async function renderRobotPill() {
  const pill = $("#pillRobot");
  if (!state.robot) { pill.textContent = "로봇 · 연결 안 함"; pill.classList.remove("on"); return; }
  let r = {};
  try { r = await api("/api/robot/state", undefined, 2500); } catch { }
  pill.classList.toggle("on", !!r.connected && r.state === "idle");
  const missing = r.connected ? state.items.map(i => i.name).filter(n => !(r.items || []).some(k => n.replace(/\s/g, "").includes(k.replace(/\s/g, "")))) : [];
  pill.textContent = !r.connected ? "로봇 · 연결 안 됨" : `로봇 · ${ROBOT_NAME[r.state] ?? r.state}` + (missing.length ? ` · 로봇에 없는 물건: ${missing.join(", ")}` : "");
}
function renderDash() {
  renderRobotPill();
  $("#pillDesk").classList.toggle("on", state.desk_ok);
  $("#pillEngine").textContent = `시선 엔진 · ${state.engine ?? "?"}${state.device ? ` · ${state.device}` : ""}${state.fps ? ` · ${state.fps} fps` : ""}`;
  const step = (id, cls, text) => { const li = $(id); li.className = cls; $(".st-detail", li).textContent = text; };
  step("#stCalib", state.calibrated ? "done" : "",
    state.calibrated ? [state.calibrated_at ?? "완료",
      state.calib_err != null ? `오차 ${state.calib_err}%` : "",
      state.aligned_at ? `위치 맞춤 ${state.aligned_at.slice(11)}` : "",
      state.adapted ? `쓰면서 보정 ${state.adapted}회` : ""].filter(Boolean).join(" · ") : "아직 안 했어요");
  const t = state.last_test;
  const good = t && t.hit >= TEST_GOOD * t.total;   // 예전 4칸(20번) 기록도 같은 90% 기준
  step("#stTest", t ? (good ? "done" : "warn") : "",
    t ? `${t.hit}/${t.total}${t.cells ? ` (${t.cells}칸)` : ""}${good ? " · 좋아요" : " · 90% 이상이 목표예요"}` : "목표 90% 이상 (12칸)");
  const b = state.last_bench;
  step("#stBench", b ? "done" : "",
    b ? [`오차 ${b.err_pct ?? "–"}%`, `흔들림 ${b.jit_pct ?? "–"}%`, `깜빡임 ${b.blink_ms != null ? (b.blink_ms / 1000).toFixed(2) + "초" : "–"}`,
      `응시 ${frac(b.dwell_ok, b.dwell_n)}`, (b.at ?? "").slice(11)].join(" · ") : "엔진을 바꿔 가며 같은 조건에서 해 보세요");
  step("#stItems", state.items.length ? "done" : "",
    state.items.length ? state.items.map(i => i.name).join(", ") : "아직 없어요");
}
async function renderCompare() {
  const rows = await api("/api/compare");
  const fmt = r => r.last_test ? `${r.last_test.hit}/${r.last_test.total}` : "–";
  const v = (x, unit = "") => x == null ? "–" : x + unit;
  const bench = b => !b ? '<td colspan="6" class="empty">비교 테스트 안 함</td>' :
    `<td><b>${v(b.err_pct, "%")}</b></td><td>${v(b.jit_pct, "%")}</td><td>${frac(b.grid_hit, b.grid_n)}</td>
     <td>${b.blink_ms != null ? (b.blink_ms / 1000).toFixed(2) + "초" : "–"} <small>(${frac(b.blink_ok, b.blink_n)})</small></td>
     <td>${frac(b.dwell_ok, b.dwell_n)}</td><td>${v(b.pose_err_pct, "%")}</td>`;
  $("#cmpBody").innerHTML = rows.length ? rows.map(r => `<tr class="${r.current ? "cur" : ""}">
      <td>${esc(r.title)}${r.current ? ' <span class="tag yes">사용 중</span>' : ""}${r.last_bench ? `<br><small>${esc(r.last_bench.at)} · ${r.bench_runs}회</small>` : ""}</td>
      <td>${r.calib_err != null ? r.calib_err + "%" : "–"}</td>
      <td><b>${fmt(r)}</b></td>${bench(r.last_bench)}<td>${r.fps ?? "–"}</td></tr>`).join("")
    : `<tr><td colspan="10" class="empty">아직 기록이 없어요</td></tr>`;
}
// 엔진 고르기: 서버가 엔진을 바꾸는 동안(모델 내려받기 포함) 1초마다 확인
async function renderEngines() {
  let d;
  try { d = await api("/api/engines"); } catch { return; }
  const busy = d.busy, was = renderEngines.busy;
  renderEngines.busy = busy;
  $("#engList").innerHTML = d.engines.map(e => `<li class="${e.current ? "cur" : ""} ${e.ok ? "" : "off"}">
      <span><span class="nm">${esc(e.title)}</span><span class="kind ${e.gpu ? "gpu" : ""}">${e.gpu ? "GPU" : "CPU"}</span>
        ${e.calibrated ? '<span class="tag yes">보정함</span>' : ""}</span>
      ${e.current ? '<span class="tag yes">사용 중</span>'
        : `<button class="btn small" data-engine="${e.name}" ${!e.ok || busy ? "disabled" : ""}>${busy === e.name ? "바꾸는 중…" : "이걸로 쓰기"}</button>`}
      <span class="ds">${esc(e.desc)} · ${esc(e.lic)}</span>
      ${e.why ? `<span class="why">${esc(e.why)}</span>` : ""}</li>`).join("");
  clearTimeout(renderEngines.t);
  if (busy) renderEngines.t = setTimeout(renderEngines, 1000);
  else if (was) { if (d.error) toast(d.error); else engineChanged(); }
}
async function engineChanged() {
  resetFilter();
  await refreshState(); renderDash(); renderCompare().catch(() => { });
  toast(`시선 엔진: ${state.engine}${state.calibrated ? "" : " · 보정을 해 주세요"}`);
}
document.addEventListener("click", async e => {
  const b = e.target.closest("[data-engine]"); if (!b) return;
  b.disabled = true; b.textContent = "바꾸는 중…";
  try {
    const r = await fetch("/api/engine", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: b.dataset.engine }) });
    const j = await r.json();
    if (!j.ok) toast(j.msg || "못 바꿨어요");
  } catch { toast("서버와 연결이 안 돼요"); }
  renderEngines();
});
async function renderLog() {
  const rows = await api("/api/log");
  $("#logList").innerHTML = rows.length ? rows.map(r =>
    `<li><time>${r.at.slice(5, 16)}</time><span>${esc(r.name)}</span>
     <span class="tag ${r.answer === "yes" ? "yes" : "no"}">${r.answer === "yes" ? "가져다줌" : "취소"}</span></li>`).join("")
    : `<li class="empty">아직 없어요</li>`;
}
const frac = (a, b) => (a == null || b == null ? "–" : `${a}/${b}`);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function startDash() {
  if (document.fullscreenElement) document.exitFullscreen();
  show("dash");
  feed($("#dDesk"), "/api/desk.jpg"); applyFace();
  let robFeed = false;                               // 로봇 주소가 있을 때만 로봇 카메라 칸을 보여준다
  const robotCam = () => { if (state.robot && !robFeed) { robFeed = true; $("#robFig").hidden = false; feed($("#dRobot"), "/api/robot/camera.jpg"); } };
  refreshState().then(renderDash).then(() => mode && robotCam()); renderLog().catch(() => { }); renderCompare().catch(() => { }); renderEngines();
  const timer = setInterval(() => { refreshState().then(renderDash); renderLog().catch(() => { }); renderCompare().catch(() => { }); }, 3000);
  const badge = $("#faceBadge"), pill = $("#pillFace");
  mode = {
    tick() {
      $("#robBadge").hidden = $("#dRobot").dataset.ok === "1";
      const [cls, txt] = !fresh() ? ["bad", "카메라 없음"] : !gaze.face ? ["bad", "얼굴 안 보임"]
        : gaze.blink ? ["", "눈 감음"] : ["ok", "얼굴 인식됨"];
      if (badge.textContent !== txt) {
        badge.textContent = txt; badge.className = "badge " + cls;
        pill.textContent = "얼굴 카메라 · " + txt; pill.classList.toggle("on", cls === "ok");
      }
    },
    stop() { clearInterval(timer); feed($("#dDesk")); feed($("#dFace")); feed($("#dRobot")); }
  };
}

// 설정
$("#sSmooth").value = S.smooth;
$("#sSmooth").addEventListener("change", e => { S.smooth = +e.target.value; saveS(); resetFilter(); toast("설정을 저장했어요"); });
$("#btnReset").addEventListener("click", async () => {
  if (!confirm("저장된 시선 보정과 위치 맞추기를 지울까요? 지운 뒤에는 다시 보정해야 해요.")) return;
  try { await api("/api/calib/reset", {}); resetFilter(); toast("초기화했어요. 다시 보정해 주세요"); }
  catch { toast("초기화하지 못했어요. 서버를 확인하세요"); }
  refreshState().then(renderDash);
});
[["#sDwell", "dwell"], ["#sHold", "hold"], ["#sPad", "pad"]].forEach(([sel, k]) => {
  const el = $(sel); el.value = S[k];
  el.addEventListener("change", () => { const v = parseFloat(el.value); if (v >= 0) { S[k] = v; saveS(); toast("설정을 저장했어요"); } });
});

// ───────── 물건 등록 ─────────
let draft = [];
function boxEl(it, i, cls = "") {
  const d = document.createElement("div");
  d.className = "box " + cls;
  d.style.cssText = `left:${it.x * 100}%;top:${it.y * 100}%;width:${it.w * 100}%;height:${it.h * 100}%;--c:${COLORS[i % COLORS.length]}`;
  d.innerHTML = `<span class="lab"></span><div class="ring"></div>`;
  $(".lab", d).textContent = `${i + 1}. ${it.name || "이름 없음"}`;
  return d;
}
function renderSetup() {
  const layer = $("#setupStage .boxes");
  layer.innerHTML = ""; draft.forEach((it, i) => layer.append(boxEl(it, i)));
  $("#itemCount").textContent = draft.length ? `(${draft.length})` : "";
  const ul = $("#itemList");
  if (!draft.length) { ul.innerHTML = `<li class="empty">사진 위에 네모를 그려 보세요</li>`; return; }
  ul.innerHTML = "";
  draft.forEach((it, i) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="num" style="--c:${COLORS[i % COLORS.length]}">${i + 1}</span>
      <input placeholder="물건 이름 (예: 안경)"><button class="del" title="지우기">×</button>`;
    const inp = $("input", li); inp.value = it.name;
    inp.addEventListener("input", () => { it.name = inp.value; $$(".lab", layer)[i].textContent = `${i + 1}. ${it.name || "이름 없음"}`; });
    li.addEventListener("mouseenter", () => layer.children[i]?.classList.add("hl"));
    li.addEventListener("mouseleave", () => layer.children[i]?.classList.remove("hl"));
    $(".del", li).addEventListener("click", () => { draft.splice(i, 1); renderSetup(); });
    ul.append(li);
  });
}
function snap() { $("#setupImg").src = "/api/desk.jpg?" + Date.now(); }
$("#setupImg").addEventListener("error", () => toast("책상 카메라 사진을 못 가져왔어요"));
$("#btnSnap").addEventListener("click", snap);
$("#btnSave").addEventListener("click", async () => {
  if (draft.some(it => !it.name.trim())) { toast("이름이 빈 물건이 있어요"); return; }
  const r = await api("/api/items", draft);
  draft = r.items.map(i => ({ ...i })); renderSetup();
  toast(`${draft.length}개 저장했어요`);
});
(() => {                                             // 드래그로 네모 그리기
  const stage = $("#setupStage");
  let start = null, temp = null;
  const norm = e => { const r = stage.getBoundingClientRect();
    return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))]; };
  const rect = (a, b) => ({ x: Math.min(a[0], b[0]), y: Math.min(a[1], b[1]), w: Math.abs(a[0] - b[0]), h: Math.abs(a[1] - b[1]) });
  stage.addEventListener("pointerdown", e => {
    start = norm(e); stage.setPointerCapture(e.pointerId);
    temp = boxEl({ ...rect(start, start), name: "" }, draft.length, "temp"); $(".boxes", stage).append(temp);
  });
  stage.addEventListener("pointermove", e => {
    if (!start) return; const r = rect(start, norm(e));
    Object.assign(temp.style, { left: r.x * 100 + "%", top: r.y * 100 + "%", width: r.w * 100 + "%", height: r.h * 100 + "%" });
  });
  stage.addEventListener("pointerup", e => {
    if (!start) return; const r = rect(start, norm(e)); start = null; temp.remove();
    if (r.w < 0.02 || r.h < 0.02) return;            // 너무 작으면 무시
    draft.push({ ...r, name: "" }); renderSetup();
    $$("#itemList input").at(-1)?.focus();
  });
})();
async function startSetup() {
  show("setup");
  await refreshState();
  const [w, h] = state.desk_size; $("#setupStage").style.aspectRatio = `${w}/${h}`;
  draft = state.items.map(i => ({ ...i })); renderSetup(); snap();
}

// ───────── 시선 보정 (9점) ─────────
// 점들을 차례로 보여 주며 서버가 눈 데이터를 모음. 점마다 모인 개수를 돌려줌.
async function showPoints(pts, alive, msg, cls, label, round = 0) {
  const dot = $("#calibDot");
  for (let k = 0; k < pts.length && alive(); k++) {
    const [x, y] = pts[k];
    msg("", `${label}${k + 1} / ${pts.length}`);
    Object.assign(dot.style, { left: x * 100 + "%", top: y * 100 + "%" });
    dot.className = ""; void dot.offsetWidth; dot.className = "settle " + cls;
    await sleep(900);
    if (!alive()) return;
    dot.className = "collect";
    const got = await api("/api/calib/collect", { x, y, ms: 1200, round });
    dot.className = got.n ? "got" : ""; await sleep(250);
  }
  dot.className = "";
}
async function waitFace(alive, msg) {
  const t0 = performance.now();
  while (alive() && !(fresh() && gaze.face && !gaze.blink)) {
    if (performance.now() - t0 > 4000)
      msg("얼굴이 안 보여요", !fresh() ? "얼굴 카메라 신호가 없어요. 서버 터미널을 확인하세요" : "노트북 카메라 정면에 얼굴을 두고, 얼굴 앞쪽을 밝게 해 주세요");
    await sleep(100);
  }
}
async function countdown(alive, msg, title, sub, n = 3) {
  for (; n > 0 && alive(); n--) { msg(title, `${sub} · ${n}`); await sleep(1000); }
}

// ───────── 시선 보정: 자세 3가지 × 점 (약 45초) ─────────
// 머리 위치가 달라도 맞도록, 편한 자세 → 왼쪽으로 옮긴 자세 → 오른쪽으로 옮긴 자세에서 각각 점을 봅니다.
const GRID9 = [[1, 1], [0, 0], [2, 0], [0, 2], [2, 2], [1, 0], [0, 1], [2, 1], [1, 2]].map(([r, c]) => [0.1 + 0.4 * c, 0.1 + 0.4 * r]);
const FIVE = [[0.5, 0.5], [0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]];
const ROUNDS = [
  { title: "편한 자세로 앉아 주세요", sub: "빨간 점이 나오면 초록색이 될 때까지 바라보세요", pts: GRID9 },
  { title: "머리를 왼쪽으로 조금(5~10cm) 옮겨 주세요", sub: "옮긴 자세 그대로 점을 바라보세요", pts: FIVE },
  { title: "이번엔 머리를 오른쪽으로 조금(5~10cm) 옮겨 주세요", sub: "옮긴 자세 그대로 점을 바라보세요", pts: FIVE },
];
// 고개 돌림 단계 (kkrausse처럼 calib_turns 인 엔진만). 고개를 돌린 채 눈으로 점을 보면, 돌린 만큼 어긋나는 양을 배웁니다.
// 너무 많이 돌리면 눈이 가려져서 오히려 나빠져요. 코끝이 화면 가장자리를 향할 정도(약 15°)까지만.
const TURN_ROUNDS = [
  { title: "편한 자세로 돌아와서, 고개만 왼쪽으로 살짝 돌려 주세요", sub: "코끝이 화면 왼쪽 끝을 향할 정도. 눈으로 점을 바라보세요", pts: FIVE },
  { title: "이번엔 고개만 오른쪽으로 살짝 돌려 주세요", sub: "코끝이 화면 오른쪽 끝을 향할 정도. 눈으로 점을 바라보세요", pts: FIVE },
  { title: "고개를 정면으로 하고 턱을 살짝 당겨 주세요", sub: "고개를 조금 숙인 채 눈으로 점을 바라보세요", pts: FIVE },
];
async function startCalib() {
  let on = true; const alive = () => on;
  mode = { fs: true, noDot: true, stop() { on = false; $("#calibDot").className = ""; } };
  const msg = (a, b = "") => { $("#calibMsg").textContent = a; $("#calibSub").textContent = b; };
  msg("보정을 준비하고 있어요", ""); $("#calibDot").className = "";      // 네트워크 기다리기 전에 먼저 글자를 띄움
  await enterFS(); show("calib");
  try {
    await api("/api/calib/start", { w: innerWidth, h: innerHeight });
    await refreshState();
    const rounds = state.calib_turns ? [...ROUNDS, ...TURN_ROUNDS] : ROUNDS;
    msg("화면 가운데를 보고 머리를 편하게 두세요", "얼굴을 찾는 중…");
    await waitFace(alive, msg);
    for (let r = 0; r < rounds.length && on; r++) {
      const R = rounds[r];
      await countdown(alive, msg, R.title, `${r + 1}/${rounds.length}단계 · ${R.sub}`, r ? 4 : 3);
      await waitFace(alive, msg);
      await showPoints(R.pts, alive, msg, "", `${r + 1}/${rounds.length}단계 · `, r);
    }
    if (!on) return;
    msg("계산 중…", "편한 자세로 돌아오세요");
    const res = await api("/api/calib/finish", { kind: "full" }, 180000);   // 무거운 엔진은 계산이 오래 걸림
    if (!on) return;
    if (res.ok) { resetFilter(); msg("보정 완료", `평균 오차 화면의 ${res.err_pct}% · 다음은 정확도 테스트를 해 보세요`); }
    else msg("보정 실패", res.msg);
  } catch (e) {
    if (!on) return;
    $("#calibDot").className = ""; msg("보정 실패", "서버 응답이 없어요. run_web.sh를 다시 켜 주세요 (" + e.message + ")");
  }
  await sleep(3500);
  if (on) goBack();
}

// ───────── 위치 맞추기: 지금 자세에서 점 5개 (약 15초) ─────────
// 지금 자세의 데이터를 보정에 더해 다시 학습합니다. 자세가 바뀌었을 때 전체 보정보다 빠름.
async function startAlign() {
  await refreshState();
  if (!state.calibrated) { toast("먼저 시선 보정을 하세요"); startDash(); return; }
  let on = true; const alive = () => on;
  mode = { fs: true, noDot: true, stop() { on = false; $("#calibDot").className = ""; } };
  const msg = (a, b = "") => { $("#calibMsg").textContent = a; $("#calibSub").textContent = b; };
  msg("위치 맞추기", "지금 자세 그대로 파란 점을 바라보세요"); $("#calibDot").className = "";
  await enterFS(); show("calib");
  try {
    await api("/api/calib/start", { w: innerWidth, h: innerHeight });
    await sleep(1500);
    await waitFace(alive, msg);
    await showPoints(FIVE.map(([x, y]) => [0.15 + 0.7 * x, 0.15 + 0.7 * y]), alive, msg, "align", "", 9);
    if (!on) return;
    msg("계산 중…");
    const res = await api("/api/calib/finish", { kind: "align" }, 60000);
    if (!on) return;
    if (res.ok) { resetFilter(); msg("위치 맞추기 완료", `이 자세에서 어긋남 ${res.before}% → ${res.after}%`); }
    else msg("위치 맞추기 실패", res.msg);
  } catch (e) {
    if (!on) return;
    $("#calibDot").className = ""; msg("위치 맞추기 실패", "서버 응답이 없어요 (" + e.message + ")");
  }
  await sleep(3000);
  if (on) goBack();
}

// ───────── 정확도 테스트 (12칸 × 24번) ─────────
// 4칸은 쉬워서 금방 20/20이 나와, 4×3 = 12칸으로 칸마다 2번씩(섞어서) 잰다. 칸별 결과로 약한 자리(가장자리 등)를 본다.
// 빨리 끝나도록 응시 시간과 쉬는 시간을 줄였다 (환자 화면의 응시 시간 S.dwell과는 따로).
const TEST_COLS = 4, TEST_ROWS = 3, TEST_REP = 2, TEST_HOLD = 1.0, TEST_IGNORE = 400, TEST_PAUSE = 300, TEST_GOOD = 0.9;
function testOrder() {                               // 칸마다 TEST_REP번, 같은 칸이 연달아 나오지 않게 섞음
  const n = TEST_COLS * TEST_ROWS;
  for (;;) {
    const a = Array.from({ length: n * TEST_REP }, (_, i) => i % n);
    for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
    if (a.every((v, i) => i === 0 || v !== a[i - 1])) return a;
  }
}
async function startTest() {
  await refreshState();
  if (!state.calibrated) { toast("먼저 시선 보정을 하세요"); startDash(); return; }
  const N = TEST_COLS * TEST_ROWS, order = testOrder(), TOTAL = order.length;
  const per = Array.from({ length: N }, () => ({ hit: 0, n: 0 })), secs = [];
  let n = 0, hit = 0, goal = 0, dw = null, wait = false, t0 = 0;
  const grid = $("#testGrid");
  grid.className = "twelve";
  grid.innerHTML = Array.from({ length: N }, (_, i) => `<div class="cell target">${i + 1}<div class="ring"></div></div>`).join("");
  const cells = $$(".cell", grid);
  $("#testResult").hidden = true; $("#testMap").innerHTML = ""; grid.hidden = false;
  const next = () => {
    goal = order[n]; dw = new Dwell(TEST_HOLD, TEST_IGNORE); t0 = performance.now();
    cells.forEach((c, i) => { c.className = "cell target" + (i === goal ? " goal" : ""); });
    $("#testBar").innerHTML = `초록 점이 있는 칸을 바라보세요 · <b>${n + 1}</b> / ${TOTAL}`;
  };
  mode = {
    fs: true,
    async tick() {
      if (wait) return;
      const done = dw.update(hitTest(gazePoint(), cells), gaze.blink); paint(cells, dw);
      if (done === null) return;
      wait = true; n++; per[goal].n++;
      if (done === goal) { hit++; per[goal].hit++; secs.push((performance.now() - t0) / 1000); }
      cells[done].classList.add(done === goal ? "hit" : "miss");
      await sleep(TEST_PAUSE);
      if (n < TOTAL) { next(); wait = false; return; }
      grid.hidden = true; $("#testBar").textContent = "";
      const sec = secs.length ? secs.reduce((a, b) => a + b, 0) / secs.length : null;
      $("#testScore").textContent = `${hit} / ${TOTAL}`;
      $("#testVerdict").textContent = (hit >= TEST_GOOD * TOTAL ? "좋아요. 환자 화면을 써도 됩니다."
        : "조금 부족해요. 밝기와 거리를 확인하고 다시 보정해 보세요.")
        + (sec ? ` 맞힌 칸까지 평균 ${sec.toFixed(1)}초.` : "");
      $("#testMap").innerHTML = per.map((c, i) =>
        `<div class="${c.hit === c.n ? "ok" : c.hit ? "half" : "bad"}">${i + 1}<small>${c.hit}/${c.n}</small></div>`).join("");
      $("#testResult").hidden = false; $("#test").style.cursor = "default";
      api("/api/test", { hit, total: TOTAL, cells: N, sec: sec == null ? null : Math.round(sec * 100) / 100 });
    },
    stop() { $("#test").style.cursor = ""; }
  };
  await enterFS(); show("test"); next();
}
$("#testDone").addEventListener("click", () => go("dash"));

// ───────── 비교 테스트 (약 2분): 엔진끼리 숫자로 비교 ─────────
// 정확도 테스트(12칸)와 따로, 오차·흔들림·깜빡임·자세를 숫자로 잽니다.
// 환자 화면과 똑같이 브라우저 필터(중앙값 + OneEuro)를 거친 점으로 잽니다. 이 테스트 중에는 쓰면서 보정을 하지 않아요.
const B9 = [0.15, 0.5, 0.85].flatMap(y => [0.15, 0.5, 0.85].map(x => [x, y]));
const B5 = [[0.5, 0.5], [0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]];
const BLINK_R = 0.05, BLINK_HOLD_MS = 200, BLINK_MAX_MS = 3000;   // 깜빡임 뒤 대각선의 5% 안에 0.2초 머물면 "다시 잡힘", 3초 넘으면 실패
const DWELL_N = 6, DWELL_MAX_S = 10;                              // 응시 선택 6번, 한 번에 10초 넘으면 실패
const avg = a => a.length ? a.reduce((s, v) => s + v, 0) / a.length : null;
const r1 = v => v == null ? null : Math.round(v * 10) / 10;
const r2 = v => v == null ? null : Math.round(v * 100) / 100;
const cell3 = v => (v < 1 / 3 ? 0 : v < 2 / 3 ? 1 : 2);
const diag = () => Math.hypot(innerWidth, innerHeight);

// ms 동안 새로 들어온 시선 점만 모음 (깜빡이는 동안은 뺌)
async function gatherGaze(ms, alive) {
  const out = [], t0 = performance.now(); let last = gaze.at;
  while (alive() && performance.now() - t0 < ms) {
    if (gaze.at !== last) { last = gaze.at; const p = gazePoint(); if (p && !gaze.blink) out.push(p); }
    await sleep(10);
  }
  return out;
}

// 점들을 차례로 보며 오차·흔들림·칸 맞힘을 잼
async function benchPoints(pts, alive, msg, label) {
  const dot = $("#benchDot"), res = [];
  for (let k = 0; k < pts.length && alive(); k++) {
    const [x, y] = pts[k], T = [x * innerWidth, y * innerHeight];
    msg("", `${label} ${k + 1} / ${pts.length}`);
    Object.assign(dot.style, { left: x * 100 + "%", top: y * 100 + "%" });
    dot.className = ""; void dot.offsetWidth; dot.className = "settle";
    await sleep(1000);                                // 눈이 옮겨 가고 필터가 따라올 시간
    if (!alive()) break;
    dot.className = "collect";
    const s = await gatherGaze(1500, alive);
    dot.className = s.length >= 5 ? "got" : ""; await sleep(250);
    if (s.length < 5) { res.push(null); continue; }   // 얼굴을 놓침
    const xs = s.map(p => p[0]), ys = s.map(p => p[1]), cx = avg(xs), cy = avg(ys);
    res.push({
      err: median(s.map(p => Math.hypot(p[0] - T[0], p[1] - T[1]))),
      jit: Math.sqrt(avg(s.map(p => (p[0] - cx) ** 2 + (p[1] - cy) ** 2))),
      hit: cell3(median(xs) / innerWidth) === cell3(x) && cell3(median(ys) / innerHeight) === cell3(y),
    });
  }
  dot.className = "";
  const ok = res.filter(Boolean), D = diag();
  const e = avg(ok.map(r => r.err)), j = avg(ok.map(r => r.jit));
  return { err_px: r1(e), err_pct: e == null ? null : r2(e / D * 100), jit_px: r1(j), jit_pct: j == null ? null : r2(j / D * 100),
    hit: ok.filter(r => r.hit).length, n: pts.length, lost: pts.length - ok.length };
}

// 가운데 점을 보다가 눈을 감았다 뜸. 뜬 뒤 깜빡이기 전 자리로 돌아오는 시간과 가장 크게 튄 거리
// (목표가 아니라 깜빡이기 전 시선 자리를 기준으로 해서, 정확도와 상관없이 깜빡임 처리만 봄)
async function benchBlinks(alive, msg, n = 3) {
  const dot = $("#benchDot"), D = diag(), out = [];
  Object.assign(dot.style, { left: "50%", top: "50%" });
  for (let k = 0; k < n && alive(); k++) {
    dot.className = "collect";
    msg("", `가운데 점을 보다가, 눈을 한 번 꼭 감았다 뜨세요 · ${k + 1} / ${n}`);
    await sleep(1200);                                 // 깜빡이기 전에 시선이 자리 잡을 시간
    const before = [], t0 = performance.now(); let last = gaze.at;
    while (alive() && !gaze.blink && performance.now() - t0 < 8000) {
      if (gaze.at !== last && gaze.p) { last = gaze.at; before.push([performance.now(), ...gaze.p]); }
      await sleep(10);
    }
    if (!alive()) break;
    if (!gaze.blink) { out.push({ seen: false }); msg("", "눈 감은 걸 못 알아챘어요. 다음으로 넘어갈게요"); await sleep(1200); continue; }
    const tb = performance.now(), recent = before.filter(v => tb - v[0] < 600);
    if (recent.length < 3) { out.push({ seen: false }); continue; }       // 깜빡이기 전 시선이 없었음
    const H = [median(recent.map(v => v[1])), median(recent.map(v => v[2]))];
    while (alive() && gaze.blink && performance.now() - tb < 5000) await sleep(10);   // 뜰 때까지
    const end = performance.now(); let inSince = null, rec = null, jump = 0;
    while (alive() && performance.now() - end < BLINK_MAX_MS) {
      const p = gazePoint(), now = performance.now();
      const d = p ? Math.hypot(p[0] - H[0], p[1] - H[1]) : Infinity;
      if (p && !gaze.blink) jump = Math.max(jump, d);
      if (p && !gaze.blink && d <= BLINK_R * D) { inSince ??= now; if (now - inSince >= BLINK_HOLD_MS) { rec = inSince - end; break; } }
      else inSince = null;
      await sleep(10);
    }
    out.push({ seen: true, ms: rec, jump: jump / D * 100 });
    dot.className = rec !== null ? "got" : ""; await sleep(700);
  }
  dot.className = "";
  const seen = out.filter(o => o.seen), ok = seen.filter(o => o.ms !== null);
  return { blink_ms: ok.length ? Math.round(median(ok.map(o => o.ms))) : null,
    blink_jump_pct: seen.length ? r2(median(seen.map(o => o.jump))) : null,
    blink_ok: ok.length, blink_n: n, blink_seen: seen.length };
}

// 환자 화면처럼 6칸 중 초록 점 칸을 S.dwell초 응시해서 고름
async function benchDwell(alive) {
  const grid = $("#benchGrid"), bar = $("#benchBar"), res = [];
  grid.innerHTML = [1, 2, 3, 4, 5, 6].map(i => `<div class="cell target">${i}<div class="ring"></div></div>`).join("");
  const cells = $$(".cell", grid), M = mode; grid.hidden = false; bar.hidden = false; M.noDot = false;   // 환자 화면처럼 시선 점을 보여 줌
  let goal = -1;
  for (let k = 0; k < DWELL_N && alive(); k++) {
    let g; do g = Math.floor(Math.random() * 6); while (g === goal); goal = g;
    cells.forEach((c, i) => { c.className = "cell target" + (i === goal ? " goal" : ""); });
    bar.innerHTML = `초록 점이 있는 칸을 ${S.dwell}초 바라보세요 · <b>${k + 1}</b> / ${DWELL_N}`;
    const dw = new Dwell(S.dwell), t0 = performance.now(); let done = null;
    while (alive() && done === null && performance.now() - t0 < DWELL_MAX_S * 1000) {
      done = dw.update(hitTest(gazePoint(), cells), gaze.blink); paint(cells, dw);
      await sleep(15);
    }
    if (!alive()) break;
    res.push({ ok: done === goal, s: (performance.now() - t0) / 1000 });
    if (done !== null) cells[done].classList.add(done === goal ? "hit" : "miss");
    paint(cells, { cand: null, progress: () => 0 });
    await sleep(600);
  }
  grid.hidden = true; bar.hidden = true; M.noDot = true;
  const ok = res.filter(r => r.ok);
  return { dwell_ok: ok.length, dwell_n: DWELL_N, dwell_s: r1(avg(ok.map(r => r.s))), dwell_sec: S.dwell };
}

async function startBench() {
  await refreshState();
  if (!state.calibrated) { toast("먼저 시선 보정을 하세요"); startDash(); return; }
  let on = true; const alive = () => on;
  mode = { fs: true, noDot: true, stop() { on = false; $("#benchDot").className = ""; $("#bench").style.cursor = ""; } };
  const msg = (a, b = "") => { $("#benchMsg").textContent = a; $("#benchSub").textContent = b; };
  $("#benchResult").hidden = true; $("#benchGrid").hidden = true; $("#benchBar").hidden = true;
  msg("비교 테스트 (약 2분)", "보정할 때처럼 편한 자세로 점을 바라보세요");
  await enterFS(); show("bench");
  await countdown(alive, msg, "비교 테스트 (약 2분)", "1/4 · 점 9개를 차례로 바라보세요");
  await waitFace(alive, msg);
  const A = await benchPoints(B9, alive, msg, "1/4 · 점");
  if (on) { await countdown(alive, msg, "깜빡임 테스트", "2/4 · 가운데 점을 보다가 안내가 나오면 눈을 감았다 뜨세요", 2); msg(""); }
  const Bk = on ? await benchBlinks(alive, msg) : {};
  if (on) { await countdown(alive, msg, "응시 선택", `3/4 · 환자 화면처럼 초록 점 칸을 ${S.dwell}초 바라보세요`, 2); msg(""); }
  const C = on ? await benchDwell(alive) : {};
  if (on) await countdown(alive, msg, "머리를 왼쪽이나 오른쪽으로 10cm쯤 옮겨 주세요", "4/4 · 옮긴 자세 그대로 점 5개를 바라보세요", 5);
  if (on) await waitFace(alive, msg);
  const P = on ? await benchPoints(B5, alive, msg, "4/4 · 자세 바꾼 뒤 점") : {};
  if (!on) return;
  msg("");
  const r = { screen: [innerWidth, innerHeight], smooth: S.smooth, pad: S.pad,
    err_pct: A.err_pct, err_px: A.err_px, jit_pct: A.jit_pct, jit_px: A.jit_px, grid_hit: A.hit, grid_n: A.n, grid_lost: A.lost,
    ...Bk, ...C, pose_err_pct: P.err_pct, pose_err_px: P.err_px, pose_hit: P.hit, pose_n: P.n, pose_lost: P.lost };
  let saved = true;
  try { await api("/api/bench", r); } catch { saved = false; }
  showBenchResult(r, saved);
  $("#bench").style.cursor = "default";
}
const fmtPct = (v, px) => v == null ? "–" : `${v}%` + (px != null ? `<small>${px}px</small>` : "");
const fmtSec = v => v == null ? "–" : `${(v / 1000).toFixed(2)}초`;
function showBenchResult(r, saved) {
  $("#benchEngine").textContent = `· ${state.engine ?? ""}${saved ? "" : " · 저장 못 함"}`;
  const rows = [
    ["시선 오차 (9점)", fmtPct(r.err_pct, r.err_px) + "<small>화면 대각선 대비</small>"],
    ["흔들림", fmtPct(r.jit_pct, r.jit_px)],
    ["9칸 맞힘", `${r.grid_hit} / ${r.grid_n}` + (r.grid_lost ? `<small>얼굴 놓침 ${r.grid_lost}</small>` : "")],
    ["깜빡임 뒤 다시 잡힘", fmtSec(r.blink_ms) + `<small>성공 ${r.blink_ok}/${r.blink_n} · 가장 크게 튐 ${r.blink_jump_pct ?? "–"}%</small>`],
    [`응시 선택 (${r.dwell_sec}초)`, `${r.dwell_ok} / ${r.dwell_n}` + (r.dwell_s != null ? `<small>평균 ${r.dwell_s}초 걸림</small>` : "")],
    ["자세 바꾼 뒤 오차 (5점)", fmtPct(r.pose_err_pct, r.pose_err_px) + `<small>5칸 맞힘 ${r.pose_hit}/${r.pose_n}</small>`],
  ];
  $("#benchTbl").innerHTML = rows.map(([k, v]) => `<tr><th>${k}</th><td>${v}</td></tr>`).join("");
  $("#benchResult").hidden = false;
}
$("#benchDone").addEventListener("click", () => go("dash"));

// ───────── 환자 화면 ─────────
async function startPatient() {
  await refreshState();
  if (!state.calibrated) { toast("먼저 시선 보정을 하세요"); startDash(); return; }
  if (!state.items.length) { toast("먼저 물건을 등록하세요"); startDash(); return; }
  await enterFS(); show("patient");
  const stage = $("#pStage"), img = $("#pDesk"), layer = $(".boxes", stage);
  const [dw0, dh0] = state.desk_size;
  const layout = () => {                             // 책상 영상을 비율 유지하며 화면에 꽉 차게
    const s = Math.min(innerWidth / dw0, innerHeight / dh0), w = dw0 * s, h = dh0 * s;
    Object.assign(stage.style, { width: w + "px", height: h + "px", left: (innerWidth - w) / 2 + "px", top: (innerHeight - h) / 2 + "px" });
  };
  layout(); addEventListener("resize", layout);
  feed(img, "/api/desk.jpg"); applyFace();
  layer.innerHTML = ""; state.items.forEach((it, i) => layer.append(boxEl(it, i, "target")));
  $$(".lab", layer).forEach((l, i) => l.textContent = state.items[i].name);
  const boxes = $$(".box", layer), choices = $$(".choice");
  $("#pSec").textContent = S.dwell;
  $("#confirm").hidden = true; $("#done").hidden = true;

  let phase = "pick", dw = new Dwell(S.dwell), picked = null, rob = null, robSeq = -1, robEnd = 0;
  const toPick = () => { phase = "pick"; $("#confirm").hidden = true; $("#done").hidden = true; $("#robot").hidden = true; feed($("#rCam")); dw = new Dwell(S.dwell); };
  const stopBtn = [$("#rStop")];
  const toRobot = name => {                          // 로봇이 움직이는 동안: 새 선택은 받지 않고 멈춤만 받는다
    phase = "robot"; robEnd = 0; robSeq = rob?.seq ?? -1; $("#confirm").hidden = true; $("#done").hidden = true;
    $("#rItem").textContent = name ?? ""; $("#rMsg").textContent = "가져오는 중이에요"; $("#rSub").textContent = "";
    $("#robot").classList.remove("halted"); $("#robot").hidden = false; feed($("#rCam"), "/api/robot/camera.jpg"); dw = new Dwell(STOP_DWELL, 300);
  };
  const poll = async () => {                         // 로봇 상태는 0.4초마다
    if (!state.robot) return;
    try { rob = await api("/api/robot/state", undefined, 2000); } catch { rob = { connected: false }; }
  };
  const pollT = state.robot ? setInterval(poll, 400) : null; poll();
  const robotTick = () => {
    if (!rob) return;
    if (!rob.connected) { $("#rMsg").textContent = "로봇과 연결이 끊겼어요"; $("#rSub").textContent = "직원을 불러 주세요"; return; }
    const halted = rob.state === "stopped" || rob.state === "error";
    $("#robot").classList.toggle("halted", halted);
    if (rob.state === "idle") {
      if (rob.seq <= robSeq) return;                 // 출발 전에 받은 옛 상태
      if (!robEnd) {                                 // 끝: 결과를 잠깐 보여주고 다시 고르기
        robEnd = performance.now();
        $("#rMsg").textContent = ROBOT_END[rob.result] ?? "끝났어요"; $("#rSub").textContent = rob.result === "refused" ? rob.message : "";
      } else if (performance.now() - robEnd > 3500) toPick();
      return;
    }
    robEnd = 0;
    $("#rMsg").textContent = halted ? (rob.result === "released" ? "티슈를 가져가세요" : "멈췄어요") : rob.state === "stopping" ? "멈추는 중이에요" : rob.message || "가져오는 중이에요";
    $("#rSub").textContent = halted ? "직원이 확인할 때까지 기다려 주세요" : rob.state === "handover" ? "살짝 위로 밀면 놓아요" : "";
  };
  const openConfirm = i => {
    const r = boxes[i].getBoundingClientRect();     // 방금 본 물건의 화면 위치 (쓰면서 보정용)
    api("/api/adapt/mark", { x: (r.left + r.width / 2) / innerWidth, y: (r.top + r.height / 2) / innerHeight, sec: S.dwell }).catch(() => { });
    picked = state.items[i]; phase = "confirm"; dw = new Dwell(S.hold);
    $("#cName").textContent = picked.name;
    const snapImg = new Image();
    snapImg.onload = () => {                         // 고른 물건만 잘라서 크게 보여줌
      const cv = $("#cThumb"), sw = picked.w * snapImg.naturalWidth, sh = picked.h * snapImg.naturalHeight;
      const k = Math.min(innerWidth * 0.4 / sw, innerHeight * 0.24 / sh);
      cv.width = sw * k; cv.height = sh * k;
      cv.getContext("2d").drawImage(snapImg, picked.x * snapImg.naturalWidth, picked.y * snapImg.naturalHeight, sw, sh, 0, 0, cv.width, cv.height);
    };
    snapImg.src = "/api/desk.jpg?" + Date.now();
    $("#confirm").hidden = false;
  };
  mode = {
    fs: true,
    async tick() {
      const p = gazePoint();
      $("#pNoGaze").hidden = !!p || gaze.blink;
      if (phase === "pick" && rob?.connected && rob.state !== "idle") toRobot(rob.item);   // 로봇이 아직 일하는 중
      if (phase === "robot") {
        robotTick();
        const hit = dw.update(hitTest(p, stopBtn), gaze.blink); paint(stopBtn, dw);
        if (hit !== null && rob?.state !== "stopped" && rob?.state !== "error") { robotStop("시선"); dw = new Dwell(STOP_DWELL, 1500); }
        return;
      }
      if (phase === "pick") {
        const done = dw.update(hitTest(p, boxes), gaze.blink); paint(boxes, dw);
        if (done !== null) { paint(boxes, { cand: null }); openConfirm(done); }
      } else if (phase === "confirm") {
        const done = dw.update(hitTest(p, choices), gaze.blink); paint(choices, dw);
        if (done === null) return;
        phase = "done"; paint(choices, { cand: null });
        const yes = done === 0;
        const sent = api("/api/select", { name: picked.name, answer: yes ? "yes" : "no" });
        $("#doneMsg").textContent = yes ? `${picked.name}, 가져다드릴게요` : "취소했어요";
        $("#done").hidden = false;
        if (yes && state.robot) {
          let r = null;
          try { r = (await sent).robot; } catch { }
          if (r?.accepted) { await sleep(1200); if (mode && phase === "done") toRobot(picked.name); return; }
          $("#doneMsg").textContent = "로봇이 지금 가져올 수 없어요";
          toast(r?.error ?? "로봇 서버와 연결이 안 돼요");
        }
        await sleep(yes ? 2500 : 1200);
        if (mode && phase === "done") toPick();
      }
    },
    stop() { removeEventListener("resize", layout); feed(img); feed($("#pFaceImg")); clearInterval(pollT); $("#robot").hidden = true; feed($("#rCam")); }
  };
}

go("dash");
