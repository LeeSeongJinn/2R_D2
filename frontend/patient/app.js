// backend의 /api/state를 그린다. 고른 것은 pick() 한 곳에서만 보낸다 (눈으로 고르기도 여기를 쓴다).
const $ = id => document.getElementById(id);
const esc = t => String(t).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
let canCalibrate = false, canInput = false, drawn = "", sending = false, stopFailedAt = -1e9;

async function pick(target) {
  const stop = target === "stop";                 // 멈춤은 다른 타일의 입력 잠금을 기다리지 않는다
  if ((sending && !stop) || !canInput) return;
  sending = true;
  try {
    const r = await fetch("/pick", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pick: target }) });
    if (!r.ok) throw new Error(r.status);
    if (stop) stopFailedAt = -1e9;
  } catch {
    if (stop) stopFailedAt = performance.now();
    $("sub").textContent = stop ? STOP_FAILED : "누른 것이 전달되지 않았어요. 말로 해 주세요";
  }
  setTimeout(() => (sending = false), 800);      // 연달아 누르기 방지
}

const STOP_FAILED = "멈춤이 전달되지 않았어요. “멈춰”라고 말해 주세요";
const tile = (pickId, cls, inner) => `<button type="button" class="tile ${cls}" data-pick="${esc(pickId)}">${inner}</button>`;
const nurse = called => tile("nurse", called ? "nurse called" : "nurse", `${I.bell}<b>${called ? "호출을<br>보냈어요" : "간호사<br>부르기"}</b>`);
const stopTile = () => tile("stop", "stop", `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="5" width="14" height="14" rx="2" fill="currentColor"/></svg><b>멈춤</b>`);
const answer = (id, word, mark, color) => tile(id, `${id === "yes" ? "yes" : "no"}`,
  `<span class="pic"><svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="${color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${mark}</svg></span><b>${word}</b>`);
const figure = id => THING_KEY[id] ? `<span class="pic"><svg viewBox="0 0 200 200" aria-hidden="true"><ellipse cx="100" cy="166" rx="66" ry="10" fill="#c3d4e3"/>${THING[THING_KEY[id]]}</svg></span>` : `<span class="pic"></span>`;
const THING_KEY = { water: "물통", tissue: "휴지", charger: "충전기" };

function body(v) {
  // manager·robot 소식이 끊기면 로봇이 움직이는지 알 수 없으므로 멈춤을 남긴다. backend에 못 닿으면 보낼 곳이 없어 두지 않는다
  if (v.screen === "offline") return v.input ? stopTile() : "";
  if (v.screen === "confirm") return answer("yes", "예", '<path d="M5 13l4 4L19 7"/>', "#15803d") + answer("no", "아니오", '<path d="M6 6l12 12M18 6L6 18"/>', "#475569") + nurse(v.called);
  if (v.screen === "idle" || v.screen === "done") return v.tiles.map(t => tile(t.id, "", `${figure(t.id)}<b>${esc(t.name)}</b>`)).join("") + nurse(v.called);
  if (v.screen === "busy" || v.screen === "moving" || v.screen === "stopped")
    // 물건은 가져가는 중에만 그린다 (들고 있지 않은데 든 것처럼 보이면 안 된다)
    return live(v.screen === "stopped" ? "멈춤" : "그림", v.screen === "moving" ? THING[THING_KEY[v.item]] || "" : "") + (v.screen === "stopped" ? "" : stopTile()) + nurse(v.called);
  return nurse(v.called);                        // 거부, 실패
}

function render(v) {
  canInput = v.input;
  Gaze.connect(v.gaze_url);
  Gaze.relock(v.relock_s);
  Gaze.screen(v.screen);
  canCalibrate = !!v.gaze_url && (v.screen === "idle" || v.screen === "done");
  if (v.screen !== "idle" && v.screen !== "done") Calib.close();      // 일이 시작되면 멈춤을 가리지 않는다
  if (canCalibrate && !location.hash.includes("gaze=mouse")) Calib.offer();
  const eye = Gaze.problem();
  document.body.dataset.s = v.screen;
  $("mock").hidden = !v.mock;
  const lost = v.screen === "offline";
  $("title").textContent = v.title;
  $("sub").textContent = !eye && v.screen === "idle" ? "바라보거나 말씀하세요" : v.sub;
  if (performance.now() - stopFailedAt < 5000) $("sub").textContent = STOP_FAILED;
  $("cEye").innerHTML = `${I.eye}시선${eye ? " " + eye : ""}`;
  $("cEye").classList.toggle("off", !!eye);
  [["cMic", v.voice && !lost, I.mic, "음성"], ["cRobot", v.robot && !lost, I.bot, "로봇"]].forEach(([id, on, icon, name]) => {
    $(id).innerHTML = `${icon}${name}${on ? "" : " 끊김"}`;
    $(id).classList.toggle("off", !on);
  });
  const html = body(v);
  if (html !== drawn) $("main").innerHTML = drawn = html;      // 같으면 다시 그리지 않는다 (움직임·초점 유지)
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

$("main").addEventListener("click", e => {
  const b = e.target.closest("[data-pick]");
  if (b) pick(b.dataset.pick);
});
$("cEye").addEventListener("click", () => canCalibrate && Calib.open());
const tick = () => ($("clock").textContent = new Date().toTimeString().slice(0, 5));
tick();
setInterval(tick, 5000);

async function poll() {
  try {
    const r = await fetch("/api/state", { cache: "no-store", signal: AbortSignal.timeout(1500) });
    if (!r.ok) throw new Error(r.status);
    render(await r.json());
  } catch {
    render({ screen: "offline", title: "화면 연결이 끊겼어요", sub: "“멈춰”라고 말하거나 병상의 호출 버튼을 누르세요", steps: [], tiles: [], input: false, mock: false, voice: false, robot: false });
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
