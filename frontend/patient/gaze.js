// 눈으로 고르기 모드가 켜져 있을 때만 시선으로 고른다 (끄고 켜는 것은 app.js). 시선 계산은 backend의 자식이 하고 여기서는 그 좌표(화면 비율)만 받는다.
// 좌표는 보정한 화면 기준이므로 보정과 같은 모니터에서 전체 화면으로 써야 한다.
// 카메라 없이 시험: 주소 끝에 #gaze=mouse (마우스 위치를 시선으로 본다)
const HOLD = { yes: 2000, no: 2000, stop: 1000 }, HOLD_ITEM = 3000, STALE_MS = 700, HINT_MS = 1500;
// 고를 것이 같은 자리에 그대로 있는 화면끼리는 보던 것을 잇는다 (멈춤을 보는 중에 "찾는 중 → 가져오는 중"이 되어도)
const SAME_VIEW = { idle: "camera", done: "camera", choose: "camera", busy: "stop", moving: "stop" };
const Gaze = (() => {
  const dwell = new Dwell(), mouse = location.hash.includes("gaze=mouse");
  let url = "", source = null, at = -1e9, msg = null, hist = [], view = "", on = false, paused = false, blockedAt = null, onPick = () => {};
  const median = a => [...a].sort((p, q) => p - q)[a.length >> 1];

  function receive(g) {
    at = performance.now();
    msg = g;
    if (g.x === null) { if (!g.blink) hist = []; return; }
    hist.push([g.x, g.y]);
    if (hist.length > 7) hist.shift();
  }
  if (mouse) {
    let p = [0.5, 0.05];
    addEventListener("mousemove", e => (p = [e.clientX / innerWidth, e.clientY / innerHeight]));
    setInterval(() => receive({ face: true, blink: false, x: p[0], y: p[1] }), 50);
  }
  // 모드를 켠 동안만 이어 둔다. backend는 이 연결이 있을 때만 웹캠을 켠다
  function connect() {
    source?.close();
    source = null;
    hist = [];
    if (mouse || !on) return;
    source = new EventSource(url);
    source.onmessage = e => receive(JSON.parse(e.data));
  }
  const full = () => mouse || !!document.fullscreenElement || matchMedia("(display-mode: fullscreen)").matches;
  // "" 이면 시선을 쓸 수 있다
  function problem() {
    if (performance.now() - at > STALE_MS) return "끊김";
    if (!msg.face) return "얼굴 안 보임";
    if (msg.x === null && !msg.blink && !hist.length) return "보정 필요";
    if (!full()) return "전체 화면 아님";              // 보정 좌표가 안 맞는다
    return "";
  }
  function point() {
    if (problem() || !hist.length) return null;
    return [median(hist.map(v => v[0])) * innerWidth, median(hist.map(v => v[1])) * innerHeight];
  }
  // 카메라 화면에서는 가장 가까운 물건, 나머지 화면에서는 보고 있는 칸
  function target(p) {
    const frame = document.querySelector(".eyecam .frame");
    if (!frame) return document.elementFromPoint(p[0], p[1])?.closest("[data-pick]")?.dataset.pick ?? null;
    if (frame.querySelector("img").hidden) return null;          // 영상이 끊기면 상자도 옛것이다
    return aim(p[0], p[1], [...frame.querySelectorAll("[data-eye]")].map(el => {
      const r = el.getBoundingClientRect();
      return { id: el.dataset.eye, x: r.left, y: r.top, w: r.width, h: r.height };
    }), innerHeight);
  }
  function frame() {
    const now = performance.now(), active = on && !paused, p = active ? point() : null;
    let picked = null;
    if (!active) dwell.reset();
    else if (p) picked = dwell.update(target(p), HOLD[dwell.cand] ?? HOLD_ITEM, !!msg.blink, now);
    else dwell.lost(now);
    const hold = HOLD[dwell.cand] ?? HOLD_ITEM;
    document.querySelectorAll("[data-pick], [data-eye]").forEach(t => {
      const looking = dwell.cand !== null && (t.dataset.pick ?? t.dataset.eye) === dwell.cand;
      t.classList.toggle("looking", looking);
      if (looking) t.style.setProperty("--w", `${dwell.progress(hold, now) * 100}%`);
    });
    const dot = document.getElementById("gazedot");
    dot.hidden = !p;
    if (p) dot.style.transform = `translate(${p[0]}px, ${p[1]}px)`;
    blockedAt = p && dwell.blocked ? blockedAt ?? now : null;
    document.getElementById("gazehint").hidden = blockedAt === null || now - blockedAt < HINT_MS;
    if (picked) onPick(picked);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  return {
    mouse, problem,
    // 돌려주는 값: 지금 켜져 있나 (시선 프로그램이 없는 PC에서는 켜지지 않는다)
    mode(value, gazeUrl) { on = value && (mouse || !!gazeUrl); url = gazeUrl; connect(); dwell.reset(); return on; },
    pause(value) { paused = value; dwell.reset(); },
    onPick(f) { onPick = f; },
    screen(name) {
      const next = SAME_VIEW[name] ?? name;
      if (next !== view) { view = next; dwell.reset(); }
    },
  };
})();
