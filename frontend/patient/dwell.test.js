// node --test frontend/patient/dwell.test.js
const test = require("node:test");
const assert = require("node:assert");
const { Dwell } = require("./dwell.js");

// 0.1초마다 같은 대상을 ms 동안 본다. 고른 것들을 돌려준다.
function look(d, clock, target, ms, hold = 3000, blink = false) {
  const picks = [];
  for (let i = 0; i < ms / 100; i++) {
    clock.t += 100;
    const p = d.update(target, hold, blink, clock.t);
    if (p) picks.push(p);
  }
  return picks;
}
function ready() {                                  // 화면이 뜬 뒤 아무것도 아닌 곳을 잠깐 봄
  const d = new Dwell(), c = { t: 0 };
  look(d, c, null, 700);
  return [d, c];
}

test("3초 보면 한 번 고른다", () => {
  const [d, c] = ready();
  assert.deepStrictEqual(look(d, c, "water", 2800), []);
  assert.deepStrictEqual(look(d, c, "water", 500), ["water"]);
});

test("고른 뒤 계속 보고 있어도 다시 고르지 않는다", () => {
  const [d, c] = ready();
  look(d, c, "water", 3300);
  assert.deepStrictEqual(look(d, c, "water", 20000), []);
  look(d, c, null, 700);
  assert.deepStrictEqual(look(d, c, "water", 3300), ["water"]);
});

test("보던 자리에 생긴 예는 눈을 떼기 전에는 안 센다", () => {
  const [d, c] = ready();
  look(d, c, "water", 3300);
  d.reset();
  assert.deepStrictEqual(look(d, c, "yes", 8000, 2000), []);
  assert.ok(d.blocked);
  look(d, c, null, 700);
  look(d, c, "yes", 500, 2000);
  assert.ok(!d.blocked);
  assert.deepStrictEqual(look(d, c, "yes", 1800, 2000), ["yes"]);
});

test("시선이 떨려 첫 순간에 다른 곳으로 잡혀도 보던 자리는 안 센다", () => {
  const d = new Dwell(), c = { t: 0 };
  look(d, c, null, 200);
  assert.deepStrictEqual(look(d, c, "yes", 8000, 2000), []);
});

test("다른 것을 보다 옮기면 바로 센다", () => {
  const [d, c] = ready();
  look(d, c, "no", 800, 2000);
  assert.deepStrictEqual(look(d, c, "yes", 2600, 2000), ["yes"]);
});

test("잠깐 벗어남은 봐주고 오래 벗어나면 처음부터", () => {
  const [d, c] = ready();
  look(d, c, "water", 2000);
  look(d, c, null, 200);
  assert.deepStrictEqual(look(d, c, "water", 1100), ["water"]);
  look(d, c, null, 700);
  look(d, c, "water", 2000);
  look(d, c, null, 700);
  assert.deepStrictEqual(look(d, c, "water", 2000), []);
});

test("눈을 감은 시간은 세지 않는다", () => {
  const [d, c] = ready();
  look(d, c, "water", 1500);
  assert.deepStrictEqual(look(d, c, "water", 5000, 3000, true), []);
  assert.deepStrictEqual(look(d, c, "water", 1500), []);
});

test("얼굴을 놓치면 처음부터. 놓친 시간은 눈을 뗀 것으로 치지 않는다", () => {
  const [d, c] = ready();
  look(d, c, "water", 2500);
  d.lost((c.t += 100));
  assert.deepStrictEqual(look(d, c, "water", 2500), []);
  d.reset();
  look(d, c, "yes", 300, 2000);
  for (let i = 0; i < 20; i++) d.lost((c.t += 100));
  assert.deepStrictEqual(look(d, c, "yes", 5000, 2000), []);
});

test("멈춤은 1초", () => {
  const [d, c] = ready();
  assert.deepStrictEqual(look(d, c, "stop", 1200, 1000), ["stop"]);
  assert.deepStrictEqual(look(d, c, "stop", 5000, 1000), []);
});
