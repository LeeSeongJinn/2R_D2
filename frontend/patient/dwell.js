// 시선 응시로 고르는 규칙. 화면(DOM)을 모른다. node --test로 시험한다.
//   - 평소에는 잠겨 있다. 위쪽 글을 0.5초 보면 풀리고, 고르거나 화면이 바뀌거나 20초 동안 안 고르면 다시 잠긴다.
//   - 같은 대상을 hold 동안 보면 고른다. 깜빡임과 짧은 이탈은 봐준다.
//   - 멈춤은 잠금과 상관없다. 다만 멈춤 타일이 나타난 뒤 밖을 한 번 본 다음에만 센다 ("예"를 보던 자리에 생겨 바로 서지 않게).
const OPEN_MS = 500, REARM_MS = 500, GRACE_MS = 400, BLINK_MAX_MS = 1000, LOST_LOCK_MS = 700;

class Dwell {
  constructor(relockMs = 20000) { this.relockMs = relockMs; this.stopShown(); this.reset(); }
  // 화면이 바뀜, 하나를 고름: 잠그고 처음부터
  reset() { this.open = null; this.titleSince = null; this.lostAt = null; this.clear(); }
  clear() { this.cand = null; this.since = 0; this.away = null; this.blinkAt = null; }
  // 멈춤 타일이 새로 나타남
  stopShown() { this.stopReady = false; this.stopOut = null; }

  // 얼굴·시선을 놓침: 응시는 처음부터. 잠금은 오래 놓쳤을 때만 (한 프레임 놓칠 때마다 위쪽 글로 돌아가지 않게)
  lost(now) {
    this.clear();
    this.titleSince = null;
    this.stopOut = null;
    if (now - (this.lostAt ??= now) > LOST_LOCK_MS) this.open = null;
  }

  // target: 보고 있는 대상 이름 또는 null. onTitle: 위쪽 글을 보고 있음. 돌려주는 값: 이번에 고른 대상 또는 null
  update(target, hold, blink, now, onTitle = false) {
    this.lostAt = null;
    if (blink) {
      this.blinkAt ??= now;
      if (now - this.blinkAt > BLINK_MAX_MS) { this.cand = null; this.stopOut = null; this.titleSince = null; }   // 눈을 감고 있으면 고르지 않는다
      return null;
    }
    if (this.blinkAt !== null) { this.since += now - this.blinkAt; this.blinkAt = null; }  // 감은 시간은 응시에서 뺀다
    if (target === "stop") this.stopOut = null;
    else if (now - (this.stopOut ??= now) >= REARM_MS) this.stopReady = true;
    if (!onTitle) this.titleSince = null;
    else if (now - (this.titleSince ??= now) >= OPEN_MS) this.open = now;
    if (this.open !== null && this.cand === null && now - this.open >= this.relockMs) this.open = null;
    const allowed = target === "stop" ? this.stopReady : this.open !== null;
    const seen = allowed ? target : null;
    if (seen === this.cand) this.away = null;
    else if (this.cand !== null && now - (this.away ??= now) < GRACE_MS) return null;
    else { this.cand = seen; this.since = now; this.away = null; }
    if (this.cand === null || now - this.since < hold) return null;
    const picked = this.cand;
    this.reset();
    if (picked === "stop") this.stopShown();
    return picked;
  }

  progress(hold, now) { return this.cand === null ? 0 : Math.min(1, ((this.blinkAt ?? now) - this.since) / hold); }
}
if (typeof module !== "undefined") module.exports = { Dwell };
