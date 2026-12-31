// 눈으로 고르기 모드가 켜져 있을 때만 시선으로 고른다 (끄고 켜는 것은 app.js).
// 책상의 무엇을 보는지는 backend의 자식(desk_child.py)이 정하고, 여기서는 얼마나 오래 봤는지만 잰다.
// 시선 없이 시험: 주소 끝에 #gaze=mouse (책상 영상 위의 마우스를 시선으로 본다. 책상 카메라는 있어야 한다)
const HOLD = { yes: 2000, no: 2000 }, HOLD_ITEM = 3000, STALE_MS = 1000, HINT_MS = 1500, CARD_NEAR = 0.07;
// 고를 것이 같은 자리에 그대로 있는 화면끼리는 보던 것을 잇는다
const SAME_VIEW = { idle: "items", done: "items", choose: "items", confirm: "answer" };

// 찾았지만 고를 수 없는 것이 있으면 그 까닭. 없으면 ""
function whyNot(skipped) {
  const out = (skipped || []).filter(s => s.why === "책상 밖"), near = (skipped || []).filter(s => s.why !== "책상 밖");
  const names = list => [...new Set(list.map(s => s.label))].join(", ");
  if (out.length) return `${names(out)}: 찍어 둔 점 밖이에요`;
  return near.length ? `${names(near)}: 예·아니오 점과 가까워요` : "";
}

// 마우스 흉내: 책상 영상의 (x, y)에 있는 물건이나 점
function under(x, y, boxes, cards) {
  const card = cards.findIndex(([u, v]) => Math.hypot(u - x, v - y) < CARD_NEAR);
  const box = boxes.find(b => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h);
  return { spot: [x, y], target: box?.id || null, card: ["yes", "no"][card] ?? null };
}

const Gaze = (() => {
  if (typeof document === "undefined") return null;
  const dwell = new Dwell(), mouse = location.hash.includes("gaze=mouse");
  let url = "", source = null, at = -1e9, msg = null, view = "", on = false, paused = false, blockedAt = null, onPick = () => {}, cursor = null;
  const fresh = () => !!msg && performance.now() - at <= STALE_MS;
  if (mouse) addEventListener("mousemove", e => (cursor = [e.clientX, e.clientY]));

  // 모드를 켠 동안만 이어 둔다. backend는 이 연결이 있을 때만 카메라를 켠다
  function connect() {
    source?.close();
    source = msg = null;
    if (!on) return;
    source = new EventSource(url);
    source.onmessage = e => { msg = JSON.parse(e.data); at = performance.now(); };
  }
  // "" 이면 시선을 쓸 수 있다
  function problem() {
    if (!fresh()) return "끊김";
    if (!msg.desk) return "책상 카메라 없음";
    if (mouse) return "";
    if (!msg.cam) return "얼굴 카메라 없음";
    if (msg.align) return msg.align.failed ? "맞추기 실패" : msg.face ? "가운데 보기" : "얼굴 안 보임";      // 켤 때마다 가운데 점을 한 번 본다 (calib.py Center)
    if (!msg.ready) return "보정 필요";
    return msg.face ? "" : "얼굴 안 보임";
  }
  const rect = () => document.querySelector(".deskcam .frame")?.getBoundingClientRect();
  function look() {
    if (problem()) return null;
    if (!mouse) return msg;
    const r = rect();
    return r && cursor ? { blink: false, ...under((cursor[0] - r.left) / r.width, (cursor[1] - r.top) / r.height, msg.boxes, msg.cards) } : null;
  }
  function frame() {
    const now = performance.now(), active = on && !paused, g = active ? look() : null, r = g && rect();
    const target = !g ? null : view === "items" ? g.target : view === "answer" ? g.card : null;
    let picked = null;
    if (!active) dwell.reset();
    else if (g && (g.spot || g.blink)) picked = dwell.update(target, HOLD[dwell.cand] ?? HOLD_ITEM, g.blink, now, view === "items");
    else dwell.update(null, HOLD_ITEM, true, now);          // 시선을 잠깐 놓친 것은 깜빡임처럼 봐준다. 1초가 넘으면 처음부터
    const hold = HOLD[dwell.cand] ?? HOLD_ITEM;
    document.querySelectorAll("[data-pick], [data-eye]").forEach(t => {
      const looking = dwell.cand !== null && (t.dataset.pick ?? t.dataset.eye) === dwell.cand;
      t.classList.toggle("looking", looking);
      if (looking) t.style.setProperty("--w", `${dwell.progress(hold, now) * 100}%`);
    });
    const dot = document.getElementById("gazedot"), spot = r && g.spot;
    dot.hidden = !spot;
    if (spot) {
      const [x, y] = spot.map(v => Math.min(1, Math.max(0, v)));
      dot.classList.toggle("out", x !== spot[0] || y !== spot[1]);           // 책상 영상 밖을 보면 가장자리에
      dot.style.transform = `translate(${r.left + x * r.width}px, ${r.top + y * r.height}px)`;
    }
    blockedAt = g && dwell.blocked ? blockedAt ?? now : null;
    document.getElementById("gazehint").hidden = blockedAt === null || now - blockedAt < HINT_MS;
    if (picked) onPick(picked);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  return {
    mouse, problem,
    boxes: () => (fresh() && msg.desk ? msg.boxes : []),
    whyNot: () => (fresh() && msg.desk ? whyNot(msg.skipped) : ""),
    outside: () => fresh() && msg.desk && (msg.skipped || []).some(s => s.why === "책상 밖"),
    cards: () => (fresh() && msg.desk ? msg.cards : []),
    // 안내를 로봇 목소리로 읽는다 (backend → voice). 못 읽어도 글은 화면에 있다
    say: text => { fetch("/gaze-say", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) }).catch(() => {}); },
    align: () => (!mouse && fresh() && msg.desk && msg.align) || null,
    aspect: () => msg?.aspect || 4 / 3,
    // 돌려주는 값: 지금 켜져 있나 (시선 프로그램이 없는 PC에서는 켜지지 않는다)
    mode(value, gazeUrl) { on = value && !!gazeUrl; url = gazeUrl; connect(); dwell.reset(); return on; },
    pause(value) { paused = value; dwell.reset(); },
    onPick(f) { onPick = f; },
    screen(name) {
      const next = SAME_VIEW[name] ?? name;
      if (next !== view) { view = next; dwell.reset(); }
    },
  };
})();
if (typeof module !== "undefined") module.exports = { under, whyNot };
