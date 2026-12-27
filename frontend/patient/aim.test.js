// node --test frontend/patient/aim.test.js
const test = require("node:test");
const assert = require("node:assert");
const { aim, EyeTest } = require("./aim.js");

const W = 1920, H = 1080;
const box = (id, x, y, w = 200, h = 200) => ({ id, x: x - w / 2, y: y - h / 2, w, h });
const CUP = box("cup", 500, 500), WATER = box("water", 1300, 500);
const at = (x, y, boxes = [CUP, WATER]) => aim(x, y, boxes, H);

test("상자를 빗나가도 가까운 물건", () => {
  assert.strictEqual(at(500, 500), "cup");
  assert.strictEqual(at(500 + W * 0.1, 500 + H * 0.13), "cup");      // 12-25에 잰 오차만큼 빗나감
  assert.strictEqual(at(1300 - W * 0.1, 500 - H * 0.13), "water");
});

test("두 물건 사이는 고르지 않는다", () => assert.strictEqual(at(900, 500), null));
test("물건에서 먼 곳은 고르지 않는다", () => assert.strictEqual(at(500, 1000), null));
test("물건이 없으면 없음", () => assert.strictEqual(at(500, 500, []), null));

test("큰 물건 안이면 작은 물건의 가운데가 더 가까워도 큰 물건", () => {
  const big = box("tissue", 600, 500, 600, 400), small = box("cup", 980, 500, 100, 100);
  assert.strictEqual(at(860, 500, [big, small]), "tissue");
});

test("겹친 상자 안에서는 뚜렷이 가까운 것만", () => {
  const a = box("a", 500, 500, 300, 300), b = box("b", 640, 500, 300, 300);
  assert.strictEqual(at(480, 500, [a, b]), "a");
  assert.strictEqual(at(570, 500, [a, b]), null);
});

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
