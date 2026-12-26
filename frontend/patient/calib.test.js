// node --test frontend/patient/calib.test.js
const test = require("node:test");
const assert = require("node:assert");
const { calibrate } = require("./calib.js");

function io(stopAfter = 1e9) {
  const calls = [];
  return { calls, post: async (cmd, body) => { calls.push([cmd, body]); return { ok: true, n: 10, err_pct: 3 }; },
    sleep: async () => {}, show: () => {}, face: () => true, alive: () => calls.length < stopAfter };
}

test("점 19개를 모으고 계산을 시킨다", async () => {
  const t = io();
  assert.deepStrictEqual(await calibrate(t), { ok: true, n: 10, err_pct: 3 });
  assert.deepStrictEqual(t.calls.map(c => c[0]), ["start", ...Array(19).fill("collect"), "finish"]);
  assert.deepStrictEqual(t.calls[1][1], { x: 0.5, y: 0.5, ms: 1200 });
});

test("중간에 닫으면 더 모으지 않고 계산도 시키지 않는다", async () => {
  const t = io(4);
  assert.strictEqual(await calibrate(t), null);
  assert.deepStrictEqual(t.calls.map(c => c[0]), ["start", "collect", "collect", "collect"]);
});

test("얼굴이 보일 때까지 점을 모으지 않는다", async () => {
  const t = io();
  let seen = 0;
  t.face = () => ++seen > 3;
  t.post = async cmd => { if (cmd === "collect") assert.ok(seen > 3); return { ok: true }; };
  await calibrate(t);
});

test("서버가 거절하면 그 이유를 돌려준다", async () => {
  const t = io();
  t.post = async () => ({ ok: false, msg: "시선 프로그램이 응답하지 않아요" });
  assert.deepStrictEqual(await calibrate(t), { ok: false, msg: "시선 프로그램이 응답하지 않아요" });
});
