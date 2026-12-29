// backend의 /api/state를 그린다. 고른 것은 pick() 한 곳에서만 보낸다 (눈으로 고르기도 여기를 쓴다).
const $ = id => document.getElementById(id);
const esc = t => String(t).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
let gazeOn = true, canCalibrate = false, canInput = false, picks = [], shown = "", drawn = "", sending = false, stopFailedAt = -1e9;

async function pick(target) {
  const stop = target === "stop";                 // 멈춤은 다른 타일의 입력 잠금을 기다리지 않는다
  if ((sending && !stop) || !canInput) return;
  sending = true;
  try {
    const r = await fetch("/pick", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pick: target, item: shown }) });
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
// 받는 알림 화면이 없으면 "보냈어요"라고 하지 않는다
let watching = false;
const nurse = called => tile("nurse", called ? "nurse called" : "nurse", `${I.bell}<b>${!called ? "간호사<br>부르기" : watching ? "호출을<br>보냈어요" : "침대 호출벨을<br>눌러 주세요"}</b>`);
const stopTile = () => only("stop", tile("stop", "stop", `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="5" width="14" height="14" rx="2" fill="currentColor"/></svg><b>멈춤</b>`));
const cancelTile = () => only("cancel", answer("cancel", "취소", '<path d="M9 14l-4-4 4-4M5 10h9a5 5 0 010 10h-3"/>', "#475569"));
const answer = (id, word, mark, color) => tile(id, `${id === "yes" ? "yes" : "no"}`,
  `<span class="pic"><svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="${color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${mark}</svg></span><b>${word}</b>`);
const figure = id => THING_KEY[id] ? `<span class="pic"><svg viewBox="0 0 200 200" aria-hidden="true"><ellipse cx="100" cy="166" rx="66" ry="10" fill="#c3d4e3"/>${THING[THING_KEY[id]]}</svg></span>` : `<span class="pic"></span>`;
const THING_KEY = { water: "물통", tissue: "휴지", charger: "충전기" };

const PICKVIEW = `<div class="live pickview"><div class="frame"><img alt="로봇 카메라 화면" hidden></div></div>`;
const onCamera = v => (v.screen === "idle" || v.screen === "done") && !!v.camera && !!v.gaze_toggle && v.gaze_on !== false;

function body(v) {
  // manager·robot 소식이 끊기면 로봇이 움직이는지 알 수 없으므로 멈춤을 남긴다. backend에 못 닿으면 보낼 곳이 없어 두지 않는다
  if (v.screen === "offline") return stopTile();
  if (v.screen === "confirm") return answer("yes", "예", '<path d="M5 13l4 4L19 7"/>', "#15803d") + answer("no", "아니오", '<path d="M6 6l12 12M18 6L6 18"/>', "#475569") + cancelTile() + nurse(v.called);
  // 시선을 켜면 물건 타일 대신 로봇 카메라에서 고른다. 영상이 없으면 타일 (빈 화면이면 고를 것이 없다)
  if (onCamera(v)) return PICKVIEW + nurse(v.called);
  if (v.screen === "idle" || v.screen === "done") return v.tiles.map(t => tile(t.id, "", `${figure(t.id)}<b>${esc(t.name)}</b>`)).join("") + nurse(v.called);
  // 취소는 팔이 물건을 가져가기 전에만 (움직이는 중의 팔은 취소해도 제자리로 못 돌아가고 선다. 그때는 멈춤)
  if (v.screen === "busy" || v.screen === "moving" || v.screen === "stopped")
    // 물건은 가져가는 중에만 그린다 (들고 있지 않은데 든 것처럼 보이면 안 된다)
    return live(v.screen === "stopped" ? "멈춤" : "그림", v.screen === "moving" ? THING[THING_KEY[v.item]] || "" : "") + (v.screen === "busy" ? cancelTile() : "") + (v.screen === "stopped" ? "" : stopTile()) + nurse(v.called);
  // 로봇 카메라 영상 위에 물건마다 고를 곳을 올린다. 상자는 placeBoxes가 따로 놓는다 (여기 넣으면 영상이 계속 다시 그려진다)
  if (v.screen === "choose") return PICKVIEW + cancelTile() + nurse(v.called);
  return nurse(v.called);                        // 거부, 실패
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

function render(v) {
  canInput = v.input;
  watching = !!v.nurse_watching;
  picks = v.picks || [];
  shown = v.item || "";
  gazeOn = v.gaze_on !== false;
  Gaze.enable(gazeOn);
  $("cGaze").hidden = !v.gaze_toggle;
  $("cGaze").innerHTML = `<span class="sw" aria-hidden="true"></span>시선 ${gazeOn ? "켬" : "끔"}`;
  $("cGaze").setAttribute("aria-pressed", gazeOn);
  $("cEye").hidden = !gazeOn;
  Gaze.connect(v.gaze_url);
  Gaze.relock(v.relock_s);
  Gaze.screen(v.screen);
  canCalibrate = gazeOn && !!v.gaze_url && (v.screen === "idle" || v.screen === "done");
  if (!gazeOn || v.screen !== "idle" && v.screen !== "done") Calib.close();      // 일이 시작되면 멈춤을 가리지 않는다
  if (canCalibrate && !location.hash.includes("gaze=mouse")) Calib.offer();
  const eye = Gaze.problem();
  document.body.dataset.s = v.screen;
  const lost = v.screen === "offline";
  $("title").textContent = v.title;
  // 누를 수 없는 화면에서 "누르세요"라고 하지 않는다
  const sub = v.screen === "idle" && !(onCamera(v) ? v.boxes : v.tiles).some(t => picks.includes(t.id)) ? "말씀하세요"
    : v.screen === "confirm" && !picks.includes("yes") ? "드시려면 “응”이라고 말하세요" : v.sub;
  $("sub").textContent = !gazeOn && v.screen === "idle" ? "말씀하세요" : !gazeOn && v.screen === "choose" ? "이름을 말씀하세요"
    : !eye && v.screen === "idle" ? "바라보거나 말씀하세요" : sub;
  if (performance.now() - stopFailedAt < 5000) $("sub").textContent = STOP_FAILED;
  $("cEye").innerHTML = `${I.eye}시선${eye ? " " + eye : ""}`;
  $("cEye").classList.toggle("off", !!eye);
  [["cMic", v.voice && !lost, I.mic, "음성"], ["cRobot", v.robot && !lost, I.bot, "로봇"]].forEach(([id, on, icon, name]) => {
    $(id).innerHTML = `${icon}${name}${on ? "" : " 끊김"}`;
    $(id).classList.toggle("off", !on);
  });
  if (v.screen !== "stopped") closeRelease();
  const html = body(v) + (v.screen === "stopped" && v.release ? releaseTile() : "");
  if (html !== drawn) $("main").innerHTML = drawn = html;      // 같으면 다시 그리지 않는다 (움직임·초점 유지)
  if (v.screen === "choose" || onCamera(v)) placeBoxes(v.boxes || []);
  $("steps").style.display = v.show_steps && !lost ? "" : "none";
  $("steps").innerHTML = v.steps.map((t, j) => {
    const cls = j < v.done ? "done" : j === v.done ? v.mark : "";
    return `<li class="${cls}">${I[{ done: "ok", now: "now", fail: "x" }[cls] || "todo"]}${esc(t)}</li>`;
  }).join("");
  $("say").style.display = lost ? "none" : "";
  // "듣고 있어요"와 "멈춰"는 음성이 살아 있을 때만 말한다
  $("say").innerHTML = v.voice
    ? `<span class="micbtn" aria-hidden="true">${I.mic}</span><span>${esc(v.prompt ? `“${v.prompt}”` : "듣고 있어요")}</span><span class="stop"><em>멈춰</em> 하면 섭니다</span>`
    : `<span>음성이 안 들려요. 급하면 병상의 호출 버튼을 누르세요</span>`;
}

$("releaseOk").addEventListener("click", release);
$("releaseNo").addEventListener("click", closeRelease);
$("main").addEventListener("click", e => {
  if (e.target.closest("[data-release]")) return ($("release").hidden = false);
  const b = e.target.closest("[data-pick]");
  if (b) pick(b.dataset.pick);
});
$("cEye").addEventListener("click", () => canCalibrate && Calib.open());
$("cGaze").addEventListener("click", () => fetch("/gaze-mode", { method: "POST", headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ on: !gazeOn }) }).catch(() => {}));        // 결과는 다음 상태 읽기가 그린다
const tick = () => ($("clock").textContent = new Date().toTimeString().slice(0, 5));
tick();
setInterval(tick, 5000);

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
let camUrl = "";
async function camera() {
  if (!document.querySelector(".live img")) return setTimeout(camera, 300);
  let next = "";
  try {
    const r = await fetch("/api/camera", { cache: "no-store", signal: AbortSignal.timeout(1500) });
    if (r.ok) next = URL.createObjectURL(await r.blob());
  } catch { /* 아래에서 숨긴다 */ }
  const img = document.querySelector(".live img");        // 그 사이 화면이 다시 그려졌을 수 있다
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
