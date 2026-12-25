// 시선 응시로 고르는 규칙. 화면(DOM)을 모른다. node --test로 시험한다.
//   - 같은 대상을 hold 동안 보면 고른다. 깜빡임과 짧은 이탈은 봐준다.
//   - 화면이 바뀌거나 하나를 고른 뒤에는, 대상 밖을 한 번 본 다음에만 다시 고른다
//     (확인 화면의 "예"가 방금 보던 자리에 생겨도 저절로 눌리지 않게).
const REARM_MS = 500, GRACE_MS = 400, BLINK_MAX_MS = 1000;

class Dwell {
  constructor() { this.reset(); }
  reset() { this.armed = false; this.cand = null; this.since = 0; this.out = null; this.away = null; this.blinkAt = null; }

  // target: 보고 있는 대상 이름 또는 null. 돌려주는 값: 이번에 고른 대상 또는 null
  update(target, hold, blink, now) {
    if (blink) {
      this.blinkAt ??= now;
      if (now - this.blinkAt > BLINK_MAX_MS) { this.cand = null; this.out = null; }   // 눈을 감고 있으면 고르지 않는다
      return null;
    }
    if (this.blinkAt !== null) { this.since += now - this.blinkAt; this.blinkAt = null; }  // 감은 시간은 응시에서 뺀다
    if (!this.armed) {
      if (target !== null) { this.out = null; return null; }
      this.out ??= now;
      if (now - this.out >= REARM_MS) this.armed = true;
      return null;
    }
    if (target === this.cand) this.away = null;
    else if (this.cand !== null && now - (this.away ??= now) < GRACE_MS) return null;
    else { this.cand = target; this.since = now; this.away = null; }
    if (this.cand === null || now - this.since < hold) return null;
    const picked = this.cand;
    this.reset();
    return picked;
  }

  progress(hold, now) { return this.cand === null ? 0 : Math.min(1, ((this.blinkAt ?? now) - this.since) / hold); }
}
if (typeof module !== "undefined") module.exports = { Dwell };
