// backend의 /api/state를 그린다. 고른 것은 pick() 한 곳에서만 보낸다 (눈으로 고르기도 여기를 쓴다).
const $ = id => document.getElementById(id);
const esc = t => String(t).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
// 눈으로 고르기 모드. 주소 끝이 #eyetest면 고르는 대신 얼마나 맞게 고르는지 잰다 (아무것도 보내지 않는다)
let eyes = false, last = null, practiced = "", noEyes = "";      // practiced: 연습에서 방금 고른 물건 이름
const eyeTest = location.hash.includes("eyetest") ? new EyeTest() : null;
let gazeOn = true, eyesAt = -1e9, canCalibrate = false, canInput = false, picks = [], shown = "", drawn = "", sending = false, stopFailedAt = -1e9;

async function pick(target, by = "touch") {
  const stop = target === "stop";                 // 멈춤은 다른 타일의 입력 잠금을 기다리지 않는다
  if ((sending && !stop) || !canInput) return;
  sending = true;
  try {
    const r = await fetch("/pick", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pick: target, item: shown, by }) });
    if (!r.ok) throw new Error(r.status);
    if (stop) stopFailedAt = -1e9;
  } catch {
    if (stop) stopFailedAt = performance.now();
    $("sub").textContent = stop ? STOP_FAILED : "누른 것이 전달되지 않았어요. 말로 해 주세요";
  }
  setTimeout(() => (sending = false), 800);      // 연달아 누르기 방지
}

const STOP_FAILED = "멈춤이 전달되지 않았어요. “멈춰”라고 말해 주세요";
// 누를 수 없는 것은 버튼이 아니라 그림으로만 둔다 (눌러도 아무 일이 없는 버튼을 만들지 않는다. 눈으로 고르기도 data-pick만 본다)
const tile = (pickId, cls, inner) => picks.includes(pickId)
  ? `<button type="button" class="tile ${cls}" data-pick="${esc(pickId)}">${inner}</button>` : `<div class="tile ${cls}">${inner}</div>`;
const only = (pickId, html) => (picks.includes(pickId) ? html : "");      // 그림으로도 둘 뜻이 없는 것(취소, 멈춤)
// 눈으로 고르기 모드로 들어가는 칸. data-pick이 아니라서 눈으로는 고를 수 없다
const eyesTile = () => `<button type="button" class="tile eyes" data-eyes>${I.eye}<b>눈으로<br>고르기</b></button>`;
const stopTile = () => only("stop", tile("stop", "stop", `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="5" width="14" height="14" rx="2" fill="currentColor"/></svg><b>멈춤</b>`));
const cancelTile = () => only("cancel", answer("cancel", "취소", '<path d="M9 14l-4-4 4-4M5 10h9a5 5 0 010 10h-3"/>', "#475569"));
const answer = (id, word, mark, color) => tile(id, `${id === "yes" ? "yes" : "no"}`,
  `<span class="pic"><svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="${color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${mark}</svg></span><b>${word}</b>`);
const figure = id => THING_KEY[id] ? `<span class="pic"><svg viewBox="0 0 200 200" aria-hidden="true"><ellipse cx="100" cy="166" rx="66" ry="10" fill="#c3d4e3"/>${THING[THING_KEY[id]]}</svg></span>` : `<span class="pic"></span>`;
const THING_KEY = { water: "물통", cup: "컵", tissue: "휴지", charger: "충전기", snack: "과자", plug: "꽂기", feed: "과자" };

// 고른 환자가 지금 받을 수 없는 물건은 흐리게, 이유와 함께. 누르면 manager가 이유를 말하며 거절한다
const thing = (t, why) => tile(t.id, why ? "cannot" : "", `${figure(t.id)}${why ? `<i class="why">${esc(why)}</i>` : ""}<b>${esc(t.name)}</b>`);
// 로봇 옆 사람의 확인. data-pick을 붙이지 않는다: 눈으로는 고를 수 없다. 질문이 막 바뀌었을 때 누른 것은 버린다 (두 번 누르기가 다음 질문까지 답하지 않게)
let askId = 0, askAt = 0;
const askPanel = a => `<div class="ask" role="group" aria-label="옆 사람 확인"><p>${esc(a.text)}</p><div class="row"><button type="button" class="main" data-answer="1">확인했어요</button><button type="button" data-answer="">아니오</button></div></div>`;
async function reply(ok) {
  if (performance.now() - askAt < 700) return;
  askAt = performance.now();
  try {
    const r = await fetch("/answer", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: askId, ok }) });
    if (!r.ok && r.status !== 409) throw new Error(r.status);      // 409: 그 사이 질문이 바뀌었다. 새 질문이 곧 그려진다
  } catch {
    $("sub").textContent = "누른 것이 전달되지 않았어요. 다시 눌러 주세요";
  }
}
const PICKVIEW = `<div class="live pickview"><div class="frame"><img alt="로봇 카메라 화면" hidden></div></div>`;
// 시선 프로그램이 있는 PC에서는 첫 화면이 늘 물건 칸이고, 카메라는 눈으로 고르기에서 본다 (2026-12-29 사용자)
const onCamera = v => !v.held && !v.gaze_url && (v.screen === "idle" || v.screen === "done") && !!v.camera && !!v.gaze_toggle && v.gaze_on !== false;

function body(v) {
  // manager·robot 소식이 끊기면 로봇이 움직이는지 알 수 없으므로 멈춤을 남긴다. backend에 못 닿으면 보낼 곳이 없어 두지 않는다
  if (v.screen === "offline") return (eyeTest ? eyesTile() : "") + stopTile();      // 재기는 로봇 프로그램 없이도 한다
  if (v.held) return v.tiles.map(t => thing(t, "")).join("") + letGoTile();      // 놓기 전에는 물건을 고를 수 없다
  if (v.screen === "confirm") return answer("yes", "예", '<path d="M5 13l4 4L19 7"/>', "#15803d") + answer("no", "아니오", '<path d="M6 6l12 12M18 6L6 18"/>', "#475569") + cancelTile();
  if (v.ask) return askPanel(v.ask) + stopTile();
  if (v.screen === "eating") return live("그림", "") + only("full", answer("full", "그만 먹을래요", '<path d="M5 13l4 4L19 7"/>', "#475569")) + stopTile();
  // 시선을 켜면 물건 타일 대신 로봇 카메라에서 고른다. 영상이 없으면 타일 (빈 화면이면 고를 것이 없다)
  if (onCamera(v)) return PICKVIEW + eyesTile();
  if (v.screen === "idle" || v.screen === "done") return v.tiles.map(t => thing(t, v.patient?.cannot?.[t.card || t.id])).join("") + (v.restore ? `<div class="sidecol">${eyesTile()}${saveTile()}${restoreTile()}</div>` : eyesTile());
  // 취소는 팔이 물건을 가져가기 전에만 (움직이는 중의 팔은 취소해도 제자리로 못 돌아가고 선다. 그때는 멈춤)
  if (v.screen === "busy" || v.screen === "moving" || v.screen === "stopped")
    // 물건은 가져가는 중에만 그린다 (들고 있지 않은데 든 것처럼 보이면 안 된다. 꽂기는 확인하거나 누르는 동안 들고 있지 않아서 그리지 않는다)
    return live(v.screen === "stopped" ? "멈춤" : "그림", v.screen === "moving" && !["plug", "feed"].includes(v.item) ? THING[THING_KEY[v.item]] || "" : "") + (v.screen === "busy" ? cancelTile() : "") + (v.screen === "stopped" ? "" : stopTile());
  // 로봇 카메라 영상 위에 물건마다 고를 곳을 올린다. 상자는 placeBoxes가 따로 놓는다 (여기 넣으면 영상이 계속 다시 그려진다)
  if (v.screen === "choose") return PICKVIEW + cancelTile();
  return live("그림", "");                       // 거부, 실패. 누를 것은 없고 이유는 제목 아래에 나온다
}

// 시선을 켰을 때 물건 칸 자리에 놓는 것 (시계, 제목, 음성 줄은 그대로다. 2026-12-29 사용자): 왼쪽에 책상 카메라(고르는 곳)를 크게, 오른쪽에 로봇 카메라(보기만)를 작게, 그 아래 버튼. ""이면 원래 칸을 쓴다
const DESKVIEW = `<div class="live deskcam"><p>책상 카메라를 켜고 있어요</p><div class="frame"><img data-feed="desk" alt="책상 카메라 화면" hidden></div></div>`;
const ROBOTVIEW = `<div class="live robotcam"><p>로봇 카메라 없음</p><img alt="로봇 카메라 화면" hidden></div>`;
const word = (id, text) => only(id, tile(id, id === "yes" ? "yes word" : "no word", `<b>${text}</b>`));
function eyeBody(v) {
  if (v.held) return "";                         // [놓기]는 손으로만 누른다
  if (eyeTest) return DESKVIEW;
  if (v.ask) return "";                          // 옆 사람이 손으로 답한다
  if (!["idle", "done", "choose", "confirm", "busy", "moving", "eating"].includes(v.screen)) return "";
  const asks = v.screen === "confirm" ? word("yes", "예") + word("no", "아니오") : "";
  const cancel = ["choose", "confirm", "busy"].includes(v.screen) ? word("cancel", "취소") : v.screen === "eating" ? word("full", "그만 먹기") : "";
  return DESKVIEW + `<div class="eyeside">${ROBOTVIEW}${asks || cancel ? `<div class="eyerow">${asks}${cancel}</div>` : ""}<div class="eyebtns">${stopTile()}</div></div>`;        // 간호사 버튼은 두지 않는다 (2026-12-29 사용자). 말로는 부를 수 있다
}
const EYE_PROBLEM = { "끊김": "시선 프로그램을 켜고 있어요", "책상 카메라 없음": "책상 카메라가 안 보여요", "얼굴 카메라 없음": "얼굴 카메라가 안 보여요",
  "얼굴 안 보임": "얼굴이 안 보여요", "보정 필요": "시선을 먼저 맞춰 주세요", "가운데 보기": "책상 가운데 점을 봐 주세요", "맞추기 실패": "시선이 어긋났어요. 다시 맞춰 주세요" };
// 제목 아래에 쓰는 말 (재기에서는 제목 자리). ""이면 원래 말을 쓴다
function eyeSay(v) {
  const problem = Gaze.problem(), boxes = Gaze.boxes().filter(b => b.id);
  if (!eyeTest && v.screen === "idle" && Gaze.outside()) return Gaze.whyNot();      // 얼굴이 안 보여도 점이 옛것이라는 말이 먼저다
  if (problem && (eyeTest || v.screen === "idle")) return EYE_PROBLEM[problem];
  if (eyeTest) {
    if (Calib.active) return "";
    const id = eyeTest.ask(boxes.map(b => b.id), performance.now());
    if (eyeTest.over) return `맞음 ${eyeTest.hit} · 다른 물건 ${eyeTest.wrong} · 못 고름 ${eyeTest.none}`;
    if (!id) return "물건을 두 개 이상 보이게 놓아 주세요";
    return `${eyeTest.done + 1}/${eyeTest.total}  ${(boxes.find(b => b.id === id) || { name: "물건" }).name} 보기`;
  }
  if (v.screen === "confirm") return Gaze.cards().length && v.eye_pick ? "책상의 1번 점: 예 · 2번 점: 아니오" : "";
  if (v.screen !== "idle") return "";
  if (!boxes.length) return Gaze.whyNot() || "보이는 물건이 없어요";
  return v.eye_pick ? "책상의 물건을 3초 보거나 말씀하세요" : practiced ? `연습: ${practiced} 고름` : "연습이에요. 골라도 로봇은 움직이지 않아요";
}
// 가운데 점 안내는 책상을 보고 있어 화면을 못 보므로 소리로도 한다
let alignSaid = 0;
function sayAlign() {
  const a = Gaze.align(), speak = text => { window.speechSynthesis?.cancel(); window.speechSynthesis?.speak(Object.assign(new SpeechSynthesisUtterance(text), { lang: "ko-KR" })); };
  if (!eyes || Calib.active) return (alignSaid = 0);
  if (a && a.n && a.n !== alignSaid) { alignSaid = a.n; speak(a.text); }
  else if (!a && alignSaid && !Gaze.problem()) { alignSaid = 0; speak("맞췄어요"); }
}
const gazeMode = on => fetch("/gaze-mode", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ on }) }).then(r => r.ok, () => false);
async function setEyes(on) {
  // 시선을 꺼 둔 채 눈으로 고르기를 누르면 시선도 같이 켠다 (끈 채로는 들어가자마자 나온다)
  if (on && !gazeOn) {
    if (!(await gazeMode(true))) return ($("sub").textContent = "시선을 켜지 못했어요. 다시 눌러 주세요");
    gazeOn = true;
  }
  if (on) eyesAt = performance.now();
  eyes = Gaze.mode(on, last?.gaze_url);
  practiced = "";
  if (last) render(last);
  if (on && !eyes) return ($("sub").textContent = noEyes = "이 PC에는 시선 프로그램이 없어요");
  if (!on) Calib.close();
}

// [멈춤] 뒤 쥔 것 놓기. data-pick을 붙이지 않는다: 눈으로는 고를 수 없다
const letGoTile = () => `<button type="button" class="tile letgo" data-letgo><b>놓기</b></button>`;
async function letGo() {
  try {
    const r = await fetch("/let-go", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    if (!r.ok) throw new Error(r.status);
  } catch {
    $("sub").textContent = "누른 것이 전달되지 않았어요. 다시 눌러 주세요";
  }
}

// 저장과 되돌리기 (통합 프로그램만). data-pick을 붙이지 않는다: 눈으로는 고를 수 없다
const saveTile = () => `<button type="button" class="tile small" data-save><b>저장</b></button>`;
const restoreTile = () => `<button type="button" class="tile small" data-restore><b>되돌리기</b></button>`;
const LATER = "누른 것이 전달되지 않았어요. 다시 눌러 주세요";
async function post(url, data) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
  if (!r.ok) throw new Error(r.status);
}
async function save() {
  if (sending || !canInput) return;
  sending = true;
  try { await post("/save", {}); $("sub").textContent = "저장하는 중이에요"; } catch { $("sub").textContent = LATER; }
  setTimeout(() => (sending = false), 800);
}

// 되돌리기 목록. 위가 로봇 쪽인 작은 그림으로 컵과 병이 어디 있었는지 보인다. 로봇의 왼쪽(+y)은 마주 앉은 사람의 오른쪽
let savedAt = 0;
const spotX = y => Math.max(8, Math.min(92, 50 + y * 120)), spotY = x => Math.max(8, Math.min(62, (x - 0.2) * 100));
const savedMap = things => `<svg viewBox="0 0 100 70" aria-hidden="true"><rect x="1" y="1" width="98" height="68" rx="5" fill="#e6eef5"/><path d="M42 1h16v4H42z" fill="#475569"/>${things.map(o => {
  const b = o.id === "bottle", x = spotX(o.y), y = spotY(o.x);
  return `<circle cx="${x}" cy="${y}" r="7.5" fill="${b ? "#0369a1" : "#bfe3f7"}" stroke="#0369a1" stroke-width="1.5"/><text x="${x}" y="${y + 3.2}" text-anchor="middle" font-size="9" font-weight="800" fill="${b ? "#fff" : "#0c2f47"}">${b ? "병" : "컵"}</text>`;
}).join("")}</svg>`;
const closeSaved = () => { $("saved").hidden = true; };
async function openSaved() {
  if (!canInput) return;
  try {
    const r = await fetch("/api/saved", { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    const got = await r.json();
    $("savedMsg").textContent = got.length ? "언제로 되돌릴까요? 누르면 바로 움직여요" : "저장한 것이 없어요. [저장]을 먼저 눌러 주세요";
    $("savedList").innerHTML = got.map((e, i) => `<button type="button" data-saved="${esc(e.id)}">${savedMap(e.things)}<b>${esc(e.when)}</b><small>${esc([i ? "" : "가장 최근", e.name, e.things.map(o => o.name).join(", ")].filter(Boolean).join(" · "))}</small></button>`).join("");
    $("saved").hidden = false;
    savedAt = performance.now();
  } catch {
    $("sub").textContent = "저장한 목록을 읽지 못했어요. 다시 눌러 주세요";
  }
}
async function pickSaved(id) {
  if (sending || !canInput || performance.now() - savedAt < 500) return;      // 두 번 누르기가 첫 칸까지 고르지 않게
  sending = true;
  try { await post("/restore", { id }); closeSaved(); } catch { $("savedMsg").textContent = LATER; }
  setTimeout(() => (sending = false), 800);
}

// 음성 명령과 로봇 말소리. 음성을 꺼도 "멈춰"와 "아파"는 듣는다
const SOUND = { 0: "끔", 40: "작게", 100: "크게" }, NEXT = { 100: 40, 40: 0, 0: 100 };
async function voiceSet(change) {
  if (!canInput || !last) return;
  try {
    await post("/voice-setting", { listen: last.listen, volume: last.volume, ...change });
    render({ ...last, ...change });
  } catch { $("sub").textContent = LATER; }
}

// 정지 해제. data-pick을 붙이지 않는다: 눈으로는 고를 수 없다
const releaseTile = () => `<button type="button" class="tile no" data-release><span class="pic"></span><b>정지 해제</b></button>`;
const closeRelease = () => { $("release").hidden = true; $("releaseMsg").textContent = ""; };

async function release() {
  $("releaseMsg").textContent = "요청하는 중이에요";
  try {
    const r = await fetch("/release", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    if (!r.ok) throw new Error(r.status);
    const d = await r.json();
    if (d.ok) return closeRelease();
    $("releaseMsg").textContent = `풀지 못했어요: ${d.reason}`;
  } catch {
    $("releaseMsg").textContent = "전달되지 않았어요";
  }
}

const BOX_MIN = { w: 0.13, h: 0.2 };            // 눈으로 고를 수 있게 작은 물건도 이만큼은 (영상에 대한 비율, 임시값)
function placeBoxes(boxes) {
  const frame = document.querySelector(".pickview .frame");
  if (!frame) return;
  const keep = new Set(boxes.map(b => b.id));
  frame.querySelectorAll(".pickbox").forEach(el => keep.has(el.dataset.box) || el.remove());
  for (const b of boxes) {
    let el = frame.querySelector(`[data-box="${CSS.escape(b.id)}"]`);
    if (!el) {
      el = document.createElement(picks.includes(b.id) ? "button" : "div");
      el.className = "tile pickbox";
      el.dataset.box = b.id;
      if (picks.includes(b.id)) { el.type = "button"; el.dataset.pick = b.id; }
      el.innerHTML = `<b>${esc(b.name)}</b>`;
      frame.append(el);
    }
    const w = Math.max(b.w, BOX_MIN.w), h = Math.max(b.h, BOX_MIN.h);
    const at = (c, size) => Math.min(Math.max(c - size / 2, 0), 1 - size) * 100 + "%";
    Object.assign(el.style, { left: at(b.x + b.w / 2, w), top: at(b.y + b.h / 2, h), width: w * 100 + "%", height: h * 100 + "%", zIndex: 1000 - Math.round(w * h * 900) });   // 작은 것이 위
  }
}

// 책상 영상 위의 물건 상자와, 물을 때의 예·아니오 점. 위치만 바꾸므로 차오르던 것이 끊기지 않는다
function placeEyes(v) {
  const frame = document.querySelector(".deskcam .frame");
  if (!frame) return;
  frame.style.setProperty("--aspect", Gaze.aspect());
  const cards = v.screen === "confirm" && !eyeTest ? Gaze.cards().map(([x, y], i) => ({ key: "card" + i, cls: "eyecard", id: ["yes", "no"][i], name: ["예", "아니오"][i], x, y, w: 0, h: 0 })) : [];
  const align = Gaze.align();                    // 가운데 점을 보는 동안은 그 점만
  const things = align ? (align.failed ? [] : [{ key: "align", cls: "eyealign", id: "", name: "책상의 이 점을 보세요", x: align.at[0], y: align.at[1], w: 0, h: 0 }]) : [...Gaze.boxes().map(b => ({ ...b, key: "box" + b.n, cls: "eyebox" })), ...cards];
  const keep = new Set(things.map(t => t.key));
  frame.querySelectorAll("[data-key]").forEach(el => keep.has(el.dataset.key) || el.remove());
  for (const t of things) {
    let el = frame.querySelector(`[data-key="${t.key}"]`);
    if (!el) {
      el = document.createElement("div");
      el.dataset.key = t.key;
      el.append(document.createElement("b"));
      frame.append(el);
    }
    el.className = `${t.cls}${t.id ? "" : " unknown"}${el.classList.contains("looking") ? " looking" : ""}`;
    el.dataset.eye = t.id;
    if (el.firstChild.textContent !== t.name) el.firstChild.textContent = t.name;
    Object.assign(el.style, { left: t.x * 100 + "%", top: t.y * 100 + "%", width: t.w * 100 + "%", height: t.h * 100 + "%" });
  }
}

// 환자 고르기: 고른 사람의 목소리와 환자 카드로 바뀐다. data-pick이 아니라서 눈으로는 고를 수 없다
let whoOpen = false, whoDrawn = "", whoSaid = "";
function drawWho(v) {
  const p = v.patient;
  $("cWho").hidden = !p || !v.input && !p.id;
  if (!p) return ($("who").hidden = true);
  $("cWho").textContent = p.name ? `환자: ${p.name}` : "환자 고르기";
  $("cWho").classList.toggle("off", !!p.problem);
  if (!v.input) whoOpen = false;
  $("cWho").setAttribute("aria-expanded", whoOpen);
  $("who").hidden = !whoOpen;
  const html = p.people.map(q => `<button type="button" data-who="${esc(q.id)}" aria-pressed="${q.id === p.id}"${v.patient_free ? "" : " disabled"}><b>${esc(q.name)}</b><small>${q.voice ? "목소리 등록됨" : "목소리 없음"}</small></button>`).join("")
    + `<p>${esc(whoSaid || (v.patient_free ? "" : "로봇이 쉴 때 바꿀 수 있어요"))}</p>`;
  if (html !== whoDrawn) $("who").innerHTML = whoDrawn = html;
}
async function choose(id) {
  whoSaid = "";
  try {
    const r = await fetch("/patient", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id }) });
    if (r.ok) whoOpen = false;
    else whoSaid = r.status === 409 ? "로봇이 쉴 때 바꿀 수 있어요" : "바꾸지 못했어요. 다시 눌러 주세요";
  } catch {
    whoSaid = "바꾸지 못했어요. 다시 눌러 주세요";
  }
  if (last) drawWho(last);
}

function render(v) {
  last = v;
  canInput = v.input;
  picks = v.picks || [];
  shown = v.item || "";
  if ((v.ask?.id || 0) !== askId) { askId = v.ask?.id || 0; askAt = performance.now(); }
  gazeOn = v.gaze_on !== false;
  $("cGaze").hidden = !v.gaze_toggle && !eyes;
  const lit = eyes || (!v.gaze_url && gazeOn);        // 시선 켬 = 눈으로 고르기 (2026-12-29 사용자). 시선 프로그램이 없는 PC에서는 "저거"의 시선만 켜고 끈다
  $("cGaze").innerHTML = `<span class="sw" aria-hidden="true"></span>시선 ${lit ? "켬" : "끔"}`;
  $("cGaze").setAttribute("aria-pressed", lit);
  if (eyes && !gazeOn && performance.now() - eyesAt > 2000) setTimeout(setEyes, 0, false);      // 시선을 끄면 모드에서도 나온다. 막 켰을 때는 켜기 전에 읽은 상태가 늦게 올 수 있다
  drawWho(v);
  Gaze.screen(v.screen);
  const free = v.screen === "idle" || v.screen === "done" || !!eyeTest;
  canCalibrate = !!v.gaze_url && free;
  if (!free) Calib.close();                      // 일이 시작되면 멈춤을 가리지 않는다
  if (v.gaze_url === "" && !Gaze.mouse && eyes) setTimeout(setEyes, 0, false);      // 시선 없이 다시 켜진 backend
  const eyeHtml = eyes ? eyeBody(v) : "";
  document.body.classList.toggle("eyes", !!eyeHtml);
  $("eyeCalib").hidden = !eyes || !canCalibrate;
  const say = eyeHtml ? eyeSay(v) : "";
  document.body.dataset.s = v.screen;
  const lost = v.screen === "offline";
  $("title").textContent = eyeTest && say || v.title;
  // 누를 수 없는 화면에서 "누르세요"라고 하지 않는다
  const sub = v.held ? v.sub : v.screen === "idle" && !(onCamera(v) ? v.boxes : v.tiles).some(t => picks.includes(t.id)) ? "말씀하세요"
    : v.screen === "confirm" && !picks.includes("yes") ? "드시려면 “응”이라고 말하세요" : v.sub;
  $("sub").textContent = v.held ? v.sub : v.screen === "idle" && noEyes || (!gazeOn && v.screen === "idle" ? "말씀하세요" : !gazeOn && v.screen === "choose" ? "이름을 말씀하세요" : sub);
  if (say) $("sub").textContent = eyeTest ? "" : say;
  if (v.patient?.problem && v.screen === "idle") $("sub").textContent = v.patient.problem;
  if (v.called) $("sub").textContent = `${eyeHtml ? "" : $("sub").textContent + " · "}${v.nurse_watching ? "간호사 호출을 보냈어요" : "침대 호출벨을 눌러 주세요"}`;      // 말로 부른 것. 화면에는 부르는 단추가 없다 (2026-12-29 사용자)
  if (performance.now() - stopFailedAt < 5000) $("sub").textContent = STOP_FAILED;
  // 사람이 고쳐야 하는 것은 눈에 띄게. 시선 쪽이면 바로 맞추기로 간다
  const refit = !!eyeHtml && v.screen === "idle" && canCalibrate && (Gaze.outside() || ["보정 필요", "맞추기 실패"].includes(Gaze.problem()));
  $("fix").hidden = !refit;
  $("fix").textContent = Gaze.outside() ? "점 다시 찍기" : "시선 맞추기";
  $("sub").classList.toggle("warn", refit || !!v.patient?.problem && v.screen === "idle" || $("sub").textContent === STOP_FAILED);
  [["cMic", v.voice && !lost, I.mic, "음성"], ["cRobot", v.robot && !lost, I.bot, "로봇"]].forEach(([id, on, icon, name]) => {
    $(id).innerHTML = `${icon}${name}${on ? "" : " 끊김"}`;
    $(id).classList.toggle("off", !on);
  });
  if (Calib.active) {                             // 맞추는 동안 제목 자리에. 줄 수가 같아야 책상 사진이 움직이지 않는다
    $("title").textContent = "시선 맞추기";
    $("sub").textContent = "네 점 → 거리 → 눈으로 보기";
    $("sub").classList.remove("warn");
    $("fix").hidden = $("eyeCalib").hidden = true;
  }
  const deaf = v.input && v.voice && v.listen === false;
  if (v.input && v.voice && !lost) $("cMic").innerHTML = `<span class="sw" aria-hidden="true"></span>음성 ${deaf ? "끔" : "켬"}`;
  $("cMic").setAttribute("aria-pressed", !deaf);
  $("cMic").disabled = !v.input || !v.voice || lost;
  $("cSound").hidden = !v.input || lost;
  $("cSound").textContent = `소리 ${SOUND[v.volume] || "크게"}`;
  $("cSound").classList.toggle("mute", v.volume === 0);
  if (!v.restore || v.held || !["idle", "done"].includes(v.screen)) closeSaved();
  if (deaf && v.screen === "idle" && $("sub").textContent.endsWith("말씀하세요")) $("sub").textContent = "눌러서 고르세요";
  if (v.screen !== "stopped") closeRelease();
  const html = eyeHtml || body(v) + (v.screen === "stopped" && v.release ? releaseTile() : "");
  if (html !== drawn) $("main").innerHTML = drawn = html;      // 같으면 다시 그리지 않는다 (움직임·초점 유지)
  sayAlign();
  if (eyeHtml) placeEyes(v);
  else if (v.screen === "choose" || onCamera(v)) placeBoxes(v.boxes || []);
  $("steps").style.display = v.show_steps && !lost ? "" : "none";
  $("steps").innerHTML = v.steps.map((t, j) => {
    const cls = j < v.done ? "done" : j === v.done ? v.mark : "";
    return `<li class="${cls}">${I[{ done: "ok", now: "now", fail: "x" }[cls] || "todo"]}${esc(t)}</li>`;
  }).join("");
  $("say").style.display = lost ? "none" : "";
  // "듣고 있어요"와 "멈춰"는 음성이 살아 있을 때만 말한다
  $("say").innerHTML = v.voice
    ? `<span class="micbtn" aria-hidden="true">${I.mic}</span><span>${esc(v.prompt ? `“${v.prompt}”` : deaf ? "음성을 껐어요. 눌러서 고르세요" : "듣고 있어요")}</span><span class="stop"><em>멈춰</em> 하면 섭니다</span>`
    : `<span>음성이 안 들려요. 급하면 병상의 호출 버튼을 누르세요</span>`;
}

$("releaseOk").addEventListener("click", release);
$("releaseNo").addEventListener("click", closeRelease);
$("main").addEventListener("click", e => {
  if (e.target.closest("[data-release]")) return ($("release").hidden = false);
  if (e.target.closest("[data-letgo]")) return letGo();
  if (e.target.closest("[data-save]")) return save();
  if (e.target.closest("[data-restore]")) return openSaved();
  const said = e.target.closest("[data-answer]");
  if (said) return reply(!!said.dataset.answer);
  if (e.target.closest("[data-eyes]")) return setEyes(true);
  const b = e.target.closest("[data-pick]");
  if (b) pick(b.dataset.pick);
});
$("cGaze").addEventListener("click", () => {
  if (!eyes) return last?.gaze_url ? setEyes(true) : gazeMode(!gazeOn);
  setEyes(false);
  if (canInput) { gazeOn = false; gazeMode(false); }      // "저거"의 시선도 같이 끈다
});
$("cMic").addEventListener("click", () => voiceSet({ listen: !last?.listen }));
$("cSound").addEventListener("click", () => voiceSet({ volume: NEXT[last?.volume] ?? 100 }));
$("savedClose").addEventListener("click", closeSaved);
$("savedList").addEventListener("click", e => { const b = e.target.closest("[data-saved]"); if (b) pickSaved(b.dataset.saved); });
$("cWho").addEventListener("click", () => { if (!last?.input) return; whoOpen = !whoOpen; whoSaid = ""; drawWho(last); });
$("who").addEventListener("click", e => { const b = e.target.closest("[data-who]"); if (b && !b.disabled) choose(b.dataset.who); });
$("fix").addEventListener("click", () => canCalibrate && (Calib.open(Gaze.outside()), render(last)));
$("eyeCalib").addEventListener("click", () => canCalibrate && (Calib.open(), render(last)));
Gaze.onPick(id => {
  if (eyeTest) return eyeTest.picked(id);
  if (last?.eye_pick || ["stop", "no", "cancel", "full"].includes(id)) return pick(id, "eyes");
  practiced = Gaze.boxes().find(b => b.id === id)?.name || practiced;        // 연습: 보내지 않는다 (backend도 거절한다)
});

async function poll() {
  try {
    const r = await fetch("/api/state", { cache: "no-store", signal: AbortSignal.timeout(1500) });
    if (!r.ok) throw new Error(r.status);
    render(await r.json());
  } catch {
    render({ screen: "offline", title: "화면 연결이 끊겼어요", sub: "“멈춰”라고 말하거나 병상의 호출 버튼을 누르세요", steps: [], tiles: [], input: false, mock: false, voice: false, robot: false, gaze_on: gazeOn });
  }
  setTimeout(poll, 250);
}
poll();

// 로봇 카메라: 움직이거나 멈춘 화면의 그림 자리에 한 장씩 받아 덮는다. 못 받으면 숨겨 그림이 보인다 (멈춘 옛 화면을 남기지 않는다)
const ROBOT_IMG = ".live img:not([data-feed])";
let camUrl = "";
async function camera() {
  if (!document.querySelector(ROBOT_IMG)) return setTimeout(camera, 300);
  let next = "";
  try {
    const r = await fetch("/api/camera", { cache: "no-store", signal: AbortSignal.timeout(1500) });
    if (r.ok) next = URL.createObjectURL(await r.blob());
  } catch { /* 아래에서 숨긴다 */ }
  const img = document.querySelector(ROBOT_IMG);        // 그 사이 화면이 다시 그려졌을 수 있다
  if (img) {
    img.hidden = !next;
    if (next) img.src = next;
    const label = img.parentElement.querySelector("span");
    if (label) {
      label.dataset.plain ??= label.textContent;
      label.textContent = next && label.dataset.plain === "그림" ? "카메라" : label.dataset.plain;
    }
  }
  if (camUrl) URL.revokeObjectURL(camUrl);
  camUrl = next;
  setTimeout(camera, next ? 100 : 1000);
}
camera();

// 책상과 얼굴 카메라: 보이는 자리(data-feed)가 있을 때만 한 장씩 받는다. 못 받으면 숨긴다
function feed(name) {
  let url = "";
  const places = () => [...document.querySelectorAll(`img[data-feed="${name}"]`)].filter(img => !img.closest("#calib[hidden], .off"));
  (async function next() {
    if (!eyes || !places().length) {
      document.querySelectorAll(`img[data-feed="${name}"]`).forEach(img => { img.hidden = true; img.removeAttribute("src"); });
      return setTimeout(next, 300);
    }
    let got = "";
    try {
      const r = await fetch(`/api/${name}`, { cache: "no-store", signal: AbortSignal.timeout(1500) });
      if (r.ok) got = URL.createObjectURL(await r.blob());
    } catch { /* 아래에서 숨긴다 */ }
    for (const img of places()) { img.hidden = !got; if (got) img.src = got; }
    if (url) URL.revokeObjectURL(url);
    url = got;
    setTimeout(next, got ? 80 : 500);
  })();
}
feed("desk");
feed("face");
