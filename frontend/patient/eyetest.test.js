// node --test frontend/patient/eyetest.test.js
const test = require("node:test");
const assert = require("node:assert");
const { EyeTest } = require("./eyetest.js");

test("재기: 맞음, 다른 물건, 못 고름을 센다", () => {
  const t = new EyeTest(3, 10000, () => 0);
  assert.strictEqual(t.ask(["cup", "water"], 0), "cup");
  assert.strictEqual(t.ask(["cup", "water"], 100), "cup");           // 끝날 때까지 같은 것
  t.picked("cup");
  assert.strictEqual(t.ask(["cup", "water"], 200), "water");         // 같은 것을 잇달아 묻지 않는다
  t.picked("cup");
  t.ask(["cup", "water"], 300);
  t.ask(["cup", "water"], 10400);                                    // 10초 넘게 못 고름
  assert.deepStrictEqual([t.hit, t.wrong, t.none, t.over], [1, 1, 1, true]);
  assert.strictEqual(t.ask(["cup", "water"], 10500), null);
});

test("재기: 물건이 둘보다 적으면 묻지 않는다", () => assert.strictEqual(new EyeTest(3).ask(["cup"], 0), null));

test("재기: 물건이 안 잡히는 동안은 못 고름으로 세지 않는다", () => {
  const t = new EyeTest(3, 10000, () => 0);
  t.ask(["cup", "water"], 0);
  for (let now = 0; now < 30000; now += 250) t.ask(["water"], now);
  assert.deepStrictEqual([t.ask(["cup", "water"], 30100), t.none], ["cup", 0]);
});

test("재기: 잘못 고른 물건을 바로 묻지 않는다", () => {
  const t = new EyeTest(3, 10000, () => 0), ids = ["cup", "water", "tissue"];
  t.ask(ids, 0);
  t.picked("water");
  assert.strictEqual(t.ask(ids, 100), "cup");
  t.picked("cup");
  assert.strictEqual(t.ask(ids, 200), "water");
});
