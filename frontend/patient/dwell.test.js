// node --test frontend/patient/dwell.test.js
const test = require("node:test");
const assert = require("node:assert");
const { Dwell } = require("./dwell.js");

// 0.1초마다 같은 대상을 ms 동안 본다. 고른 것들을 돌려준다.
function look(d, clock, target, ms, hold = 3000, blink = false, onTitle = false) {
  const picks = [];
  for (let i = 0; i < ms / 100; i++) {
    clock.t += 100;
    const p = d.update(target, hold, blink, clock.t, onTitle);
    if (p) picks.push(p);
  }
  return picks;
}
const title = (d, c, ms = 700) => look(d, c, null, ms, 3000, false, true);
function ready() {
  const d = new Dwell(), c = { t: 0 };
  title(d, c);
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
  title(d, c);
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
  title(d, c);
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

test("타일 밖을 봐도 위쪽 글을 안 보면 고르지 않는다", () => {      // 천장, 화면 밖
  const d = new Dwell(), c = { t: 0 };
  look(d, c, null, 5000);
  assert.deepStrictEqual(look(d, c, "water", 6000), []);
});

test("위쪽 글을 스치기만 하면 풀리지 않는다", () => {
  const d = new Dwell(), c = { t: 0 };
  title(d, c, 300);
  assert.deepStrictEqual(look(d, c, "water", 6000), []);
});

test("고른 뒤에는 다시 위쪽 글", () => {
  const [d, c] = ready();
  look(d, c, "water", 3300);
  look(d, c, null, 700);
  assert.deepStrictEqual(look(d, c, "tissue", 4000), []);
});

test("20초 동안 안 고르면 다시 잠긴다", () => {
  const [d, c] = ready();
  look(d, c, null, 20100);
  assert.deepStrictEqual(look(d, c, "water", 4000), []);
});

test("얼굴을 잠깐 놓치면 풀린 채, 오래 놓치면 잠긴다", () => {
  const [d, c] = ready();
  d.lost((c.t += 100)); d.lost((c.t += 300));
  assert.deepStrictEqual(look(d, c, "water", 3300), ["water"]);
  title(d, c);
  d.lost((c.t += 100)); d.lost((c.t += 800));
  assert.deepStrictEqual(look(d, c, "water", 4000), []);
});

test("멈춤은 위쪽 글 없이 1초", () => {
  const d = new Dwell(), c = { t: 0 };
  d.stopShown();
  look(d, c, null, 700);
  assert.deepStrictEqual(look(d, c, "stop", 1200, 1000), ["stop"]);
});

test("눈 앞에 생긴 멈춤은 밖을 보기 전에는 안 센다", () => {
  const d = new Dwell(), c = { t: 0 };
  d.stopShown();
  assert.deepStrictEqual(look(d, c, "stop", 5000, 1000), []);
});

test("고른 멈춤을 계속 봐도 다시 고르지 않는다", () => {
  const d = new Dwell(), c = { t: 0 };
  look(d, c, null, 700);
  look(d, c, "stop", 1200, 1000);
  assert.deepStrictEqual(look(d, c, "stop", 5000, 1000), []);
});

test("얼굴을 놓치거나 화면이 바뀌어도 멈춤은 된다", () => {      // 타일이 그대로 있으면 다시 밖을 볼 필요가 없다
  const d = new Dwell(), c = { t: 0 };
  d.stopShown();
  look(d, c, null, 700);
  look(d, c, "stop", 500, 1000);
  d.lost((c.t += 100)); d.lost((c.t += 1000));
  assert.deepStrictEqual(look(d, c, "stop", 800, 1000), []);        // 응시 시간은 처음부터
  assert.deepStrictEqual(look(d, c, "stop", 400, 1000), ["stop"]);
  look(d, c, null, 700);
  d.reset();                                                        // 찾는 중 → 가져오는 중
  assert.deepStrictEqual(look(d, c, "stop", 1200, 1000), ["stop"]);
});
