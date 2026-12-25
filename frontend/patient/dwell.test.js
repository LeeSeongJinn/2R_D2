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
function ready() {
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
  assert.deepStrictEqual(look(d, c, "yes", 6000, 2000), []);     // 같은 자리에 생긴 "예"
  look(d, c, null, 700);
  assert.deepStrictEqual(look(d, c, "yes", 2300, 2000), ["yes"]);
});

test("화면이 바뀌면 밖을 보기 전에는 고르지 않는다", () => {
  const d = new Dwell(), c = { t: 0 };
  assert.deepStrictEqual(look(d, c, "yes", 8000, 2000), []);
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
