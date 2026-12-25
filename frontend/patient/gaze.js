// 시선을 받아 타일을 고른다. 시선 계산은 gaze_ui/web/app.py가 하고 여기서는 그 좌표(화면 비율)만 받는다.
// 좌표는 보정한 화면 기준이므로 보정과 같은 모니터에서 전체 화면(F11)으로 써야 한다.
// 카메라 없이 시험: 주소 끝에 #gaze=mouse (마우스 위치를 시선으로 본다)
const HOLD = { yes: 2000, no: 2000, stop: 1000 }, HOLD_ITEM = 3000, STALE_MS = 700;
const Gaze = (() => {
  const dwell = new Dwell(), mouse = location.hash.includes("gaze=mouse");
  let url = "", source = null, at = -1e9, msg = null, hist = [], screen = "", paused = false;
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
  function connect(gazeUrl) {
    if (mouse || !gazeUrl || gazeUrl === url) return;
    source?.close();
    url = gazeUrl;
    source = new EventSource(url);
    source.onmessage = e => receive(JSON.parse(e.data));
  }
  // "" 이면 시선을 쓸 수 있다
  function problem() {
    if (performance.now() - at > STALE_MS) return "끊김";
    if (!msg.face) return "얼굴 안 보임";
    if (msg.x === null && !msg.blink && !hist.length) return "보정 필요";
    return "";
  }
  function point() {
    if (problem() || !hist.length) return null;
    return [median(hist.map(v => v[0])) * innerWidth, median(hist.map(v => v[1])) * innerHeight];
  }
  function frame() {
    const now = performance.now(), p = paused ? null : point(), blink = !!msg?.blink;
    const el = p && document.elementFromPoint(p[0], p[1])?.closest("[data-pick]");
    const target = el ? el.dataset.pick : null, hold = HOLD[target] ?? HOLD_ITEM;
    let picked = null;
    if (p) picked = dwell.update(target, HOLD[dwell.cand] ?? HOLD_ITEM, blink, now);
    else dwell.reset();                                   // 시선을 잃으면 처음부터
    document.querySelectorAll("[data-pick]").forEach(t => {
      const on = t.dataset.pick === dwell.cand;
      t.classList.toggle("looking", on);
      if (on) t.style.setProperty("--w", `${dwell.progress(hold, now) * 100}%`);
    });
    const dot = document.getElementById("gazedot");
    dot.hidden = !p;
    if (p) dot.style.transform = `translate(${p[0]}px, ${p[1]}px)`;
    document.getElementById("gazehint").hidden = !(p && target && !dwell.armed);
    if (picked) pick(picked);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  return { connect, problem, pause(on) { paused = on; dwell.reset(); }, screen(name) {
    if (name === screen) return;
    screen = name;
    // 멈춤을 보는 중에 화면이 바뀌어도 (찾는 중 → 가져오는 중) 세던 것을 잇는다
    if (!(dwell.cand === "stop" && ["busy", "moving", "offline"].includes(name))) dwell.reset();
  } };
})();
