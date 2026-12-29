// 눈으로 얼마나 맞게 고르는지 센다. 화면(DOM)을 모른다. node --test로 시험한다.
// "컵을 보세요"를 total번 하고 맞게 골랐는지 센다. 로봇에는 아무것도 보내지 않는다
class EyeTest {
  constructor(total = 20, limitMs = 12000, random = Math.random) {
    Object.assign(this, { total, limitMs, random, hit: 0, wrong: 0, none: 0, target: null, last: null, since: 0 });
  }
  get done() { return this.hit + this.wrong + this.none; }
  get over() { return this.done >= this.total; }
  finish(kind, id = this.target) { this[kind]++; this.last = id; this.target = null; }      // last: 지금 보고 있을 물건. 눈을 떼야 세므로 바로 또 묻지 않는다
  picked(id) { if (this.target !== null) this.finish(id === this.target ? "hit" : "wrong", id); }
  // 지금 봐야 할 물건. 다 했거나 물건이 둘보다 적으면 null
  ask(ids, now) {
    if (this.target !== null && !ids.includes(this.target)) this.since = now;      // 물건이 화면에서 사라진 동안은 재지 않는다
    if (this.target !== null && now - this.since > this.limitMs) this.finish("none");
    if (this.over) return null;
    if (this.target === null) {
      if (ids.length < 2) return null;
      const next = ids.filter(id => id !== this.last);
      this.target = next[Math.floor(this.random() * next.length)];
      this.since = now;
    }
    return this.target;
  }
}
if (typeof module !== "undefined") module.exports = { EyeTest };
