// 시선이 어느 물건을 보는지 고르고, 얼마나 맞게 고르는지 센다. 화면(DOM)을 모른다. node --test로 시험한다.
// 시선은 화면의 가로 10%, 세로 13%쯤 빗나간다 (2026-12-25). 상자 안을 정확히 보지 않아도 가장 가까운 것을 고른다.
const CLEARLY = 0.7, REACH = 0.3;                   // 둘째로 가까운 것보다 이만큼 가까워야 한다, 화면 높이의 이 안이어야 한다 (임시값)

// boxes: {id, x, y, w, h}. x y는 왼쪽 위. 시선(x, y)과 같은 단위. 애매하면 null
function aim(x, y, boxes, height) {
  const inside = b => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h;
  const hit = boxes.filter(inside);
  if (hit.length === 1) return hit[0].id;
  const [first, second] = boxes.map(b => ({ id: b.id, d: Math.hypot(b.x + b.w / 2 - x, b.y + b.h / 2 - y) })).sort((p, q) => p.d - q.d);
  if (!first || (!hit.length && first.d > REACH * height)) return null;
  return second && first.d > CLEARLY * second.d ? null : first.id;
}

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
if (typeof module !== "undefined") module.exports = { aim, EyeTest };
