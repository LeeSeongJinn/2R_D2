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
  const starts = { dash: startDash, setup: startSetup, calib: startCalib, align: startAlign, test: startTest, patient: startPatient };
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
  $("#pillEngine").textContent = `시선 엔진 · ${state.engine ?? "?"}${state.fps ? ` · ${state.fps} fps` : ""}`;
  const step = (id, cls, text) => { const li = $(id); li.className = cls; $(".st-detail", li).textContent = text; };
  step("#stCalib", state.calibrated ? "done" : "",
    state.calibrated ? [state.calibrated_at ?? "완료",
      state.calib_err != null ? `오차 ${state.calib_err}%` : "",
      state.aligned_at ? `위치 맞춤 ${state.aligned_at.slice(11)}` : "",
      state.adapted ? `쓰면서 보정 ${state.adapted}회` : ""].filter(Boolean).join(" · ") : "아직 안 했어요");
  const t = state.last_test;
  step("#stTest", t ? (t.hit >= 18 ? "done" : "warn") : "",
    t ? `${t.hit}/${t.total}${t.hit >= 18 ? " · 좋아요" : " · 18 이상이 목표예요"}` : "목표 18/20 이상");
  step("#stItems", state.items.length ? "done" : "",
    state.items.length ? state.items.map(i => i.name).join(", ") : "아직 없어요");
}
async function renderCompare() {
  const rows = await api("/api/compare");
  const fmt = r => r.last_test ? `${r.last_test.hit}/${r.last_test.total}` : "–";
  $("#cmpBody").innerHTML = rows.length ? rows.map(r => `<tr class="${r.current ? "cur" : ""}">
      <td>${esc(r.title)}${r.current ? ' <span class="tag yes">사용 중</span>' : ""}</td>
      <td>${r.calib_err != null ? r.calib_err + "%" : "–"}</td>
      <td><b>${fmt(r)}</b></td><td>${r.fps ?? "–"}</td></tr>`).join("")
    : `<tr><td colspan="4" class="empty">아직 기록이 없어요</td></tr>`;
}
async function renderLog() {
  const rows = await api("/api/log");
  $("#logList").innerHTML = rows.length ? rows.map(r =>
    `<li><time>${r.at.slice(5, 16)}</time><span>${esc(r.name)}</span>
     <span class="tag ${r.answer === "yes" ? "yes" : "no"}">${r.answer === "yes" ? "가져다줌" : "취소"}</span></li>`).join("")
    : `<li class="empty">아직 없어요</li>`;
}
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function startDash() {
  if (document.fullscreenElement) document.exitFullscreen();
  show("dash");
  feed($("#dDesk"), "/api/desk.jpg"); applyFace();
  let robFeed = false;                               // 로봇 주소가 있을 때만 로봇 카메라 칸을 보여준다
  const robotCam = () => { if (state.robot && !robFeed) { robFeed = true; $("#robFig").hidden = false; feed($("#dRobot"), "/api/robot/camera.jpg"); } };
  refreshState().then(renderDash).then(() => mode && robotCam()); renderLog().catch(() => { }); renderCompare().catch(() => { });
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
async function startCalib() {
  let on = true; const alive = () => on;
  mode = { fs: true, noDot: true, stop() { on = false; $("#calibDot").className = ""; } };
  const msg = (a, b = "") => { $("#calibMsg").textContent = a; $("#calibSub").textContent = b; };
  msg("보정을 준비하고 있어요", ""); $("#calibDot").className = "";      // 네트워크 기다리기 전에 먼저 글자를 띄움
  await enterFS(); show("calib");
  try {
    await api("/api/calib/start", { w: innerWidth, h: innerHeight });
    msg("화면 가운데를 보고 머리를 편하게 두세요", "얼굴을 찾는 중…");
    await waitFace(alive, msg);
    for (let r = 0; r < ROUNDS.length && on; r++) {
      const R = ROUNDS[r];
      await countdown(alive, msg, R.title, `${r + 1}/${ROUNDS.length}단계 · ${R.sub}`, r ? 4 : 3);
      await waitFace(alive, msg);
      await showPoints(R.pts, alive, msg, "", `${r + 1}/${ROUNDS.length}단계 · `, r);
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

// ───────── 정확도 테스트 (4칸 × 20번) ─────────
async function startTest() {
  await refreshState();
  if (!state.calibrated) { toast("먼저 시선 보정을 하세요"); startDash(); return; }
  const TOTAL = 20; let n = 0, hit = 0, goal = 0, dw = null, wait = false;
  const grid = $("#testGrid");
  grid.innerHTML = [1, 2, 3, 4].map(i => `<div class="cell target">${i}<div class="ring"></div></div>`).join("");
  const cells = $$(".cell", grid);
  $("#testResult").hidden = true; grid.hidden = false;
  const next = () => {
    goal = Math.floor(Math.random() * 4); dw = new Dwell(S.hold);
    cells.forEach((c, i) => { c.className = "cell target" + (i === goal ? " goal" : ""); });
    $("#testBar").innerHTML = `초록 점이 있는 칸을 바라보세요 · <b>${n + 1}</b> / ${TOTAL}`;
  };
  mode = {
    fs: true,
    async tick() {
      if (wait) return;
      const done = dw.update(hitTest(gazePoint(), cells), gaze.blink); paint(cells, dw);
      if (done === null) return;
      wait = true; n++; if (done === goal) hit++;
      cells[done].classList.add(done === goal ? "hit" : "miss");
      await sleep(500);
      if (n < TOTAL) { next(); wait = false; return; }
      grid.hidden = true; $("#testBar").textContent = "";
      $("#testScore").textContent = `${hit} / ${TOTAL}`;
      $("#testVerdict").textContent = hit >= 18 ? "좋아요. 환자 화면을 써도 됩니다."
        : "조금 부족해요. 밝기와 거리를 확인하고 다시 보정해 보세요.";
      $("#testResult").hidden = false; $("#test").style.cursor = "default";
      api("/api/test", { hit, total: TOTAL });
    },
    stop() { $("#test").style.cursor = ""; }
  };
  await enterFS(); show("test"); next();
}
$("#testDone").addEventListener("click", () => go("dash"));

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
