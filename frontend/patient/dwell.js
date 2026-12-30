// 시선 응시로 고르는 규칙. 화면(DOM)을 모른다. node --test로 시험한다.
//   - 같은 대상을 hold 동안 보면 고른다. 깜빡임과 짧은 이탈은 봐준다. 더 오래 벗어나면 처음부터. 물건(slow)은 벗어난 만큼만 뺀다 (2026-12-29: 처음부터 다시 세니 시선이 튈 때마다 0이 되어 실물에서 고를 수 없었다).
//     두 물건을 번갈아 보면 서로 빼므로 골라지지 않는다.
//   - 화면이 바뀌거나 하나를 고른 뒤에는, 눈을 뗀 적이 있는 것만 센다. 보던 자리에 "예"나 "멈춤"이 생겨 저절로 골라지지 않게 하고,
//     가만히 보고 있는 물건을 되풀이해 고르지 않게 한다.
const AWAY_MS = 500, GRACE_MS = 400, BLINK_MAX_MS = 1000;

class Dwell {
  constructor() { this.reset(); }
  reset() { this.clear(); this.ready = new Set(); this.seen = new Map(); this.from = null; this.blocked = false; }
  clear() { this.cand = null; this.since = 0; this.away = null; this.awayAt = null; this.blinkAt = null; }

  // 얼굴·시선을 놓침: 응시는 처음부터. 안 보인 시간은 눈을 뗀 것으로 치지 않는다
  lost(now) {
    this.clear();
    if (this.from !== null) this.from = now;
    for (const id of this.seen.keys()) this.seen.set(id, now);
  }

  // 마지막으로 본 지(본 적이 없으면 화면이 바뀐 지) 0.5초가 지난 것만 센다
  counts(target, now) {
    if (target === null) return false;
    if (!this.ready.has(target) && now - (this.seen.get(target) ?? this.from) >= AWAY_MS) this.ready.add(target);
    this.seen.set(target, now);
    return this.ready.has(target);
  }

  // target: 보고 있는 대상 이름 또는 null. slow: 물건 고르기. 돌려주는 값: 이번에 고른 대상 또는 null
  update(target, hold, blink, now, slow = false) {
    if (blink) {
      this.blinkAt ??= now;
      if (now - this.blinkAt > BLINK_MAX_MS) { const at = this.blinkAt; this.lost(now); this.blinkAt = at; }   // 눈을 감고 있으면 고르지 않는다
      return null;
    }
    if (this.blinkAt !== null) { this.since += now - this.blinkAt; if (this.awayAt !== null) this.awayAt += now - this.blinkAt; this.blinkAt = null; }  // 감은 시간은 응시에서 뺀다
    this.from ??= now;
    const seen = this.counts(target, now) ? target : null;
    this.blocked = target !== null && seen === null;
    if (seen === this.cand) this.away = this.awayAt = null;
    else {
      if (this.cand !== null) {
        if (now - (this.away ??= now) < GRACE_MS) return null;
        if (slow) this.since += 2 * (now - (this.awayAt ?? this.away));      // 벗어난 동안 찬 것을 물리고, 그만큼 더 뺀다
        this.awayAt = now;
        if (slow && this.since < now) return null;
      }
      this.cand = seen; this.since = now; this.away = this.awayAt = null;
    }
    if (this.cand === null || now - this.since < hold) return null;
    const picked = this.cand;
    this.reset();
    return picked;
  }

  progress(hold, now) { return this.cand === null ? 0 : Math.min(1, ((this.blinkAt ?? now) - this.since) / hold); }
}
if (typeof module !== "undefined") module.exports = { Dwell };
