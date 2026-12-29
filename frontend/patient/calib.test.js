// node --test frontend/patient/calib.test.js
const test = require("node:test");
const assert = require("node:assert");
const { stage, stepOf, rulers } = require("./calib.js");

const s = more => ({ ready: true, calibrated: false, marking: false, corners: [], checked: null, warn: "", error: "", saved: false, calib: null, ...more });
const four = [[0, 0], [1, 0], [1, 1], [0, 1]];

test("점 4개를 차례로 묻는다", () => {
  assert.match(stage(s({ marking: true })).text, /1번/);
  assert.match(stage(s({ marking: true, corners: four.slice(0, 2) })).text, /9번/);
  assert.deepStrictEqual(stage(s({ marking: true })).buttons, []);
});
test("점을 확인한 뒤에만 시작할 수 있다", () => {
  assert.deepStrictEqual(stage(s({ marking: true, corners: four })).buttons, []);
  assert.deepStrictEqual(stage(s({ marking: true, corners: four, checked: four })).buttons, ["start", "redo"]);
});
test("점만 저장하는 것은 시선 보정이 있을 때만", () => {
  assert.deepStrictEqual(stage(s({ marking: true, corners: four, checked: four, calibrated: true })).buttons, ["start", "points", "redo"]);
});
test("보정하는 동안은 닫기만 있다", () => assert.deepStrictEqual(stage(s({ calib: { active: true, message: "5번" } })), { text: "5번", buttons: [] }));
test("오차가 크면 사람이 고른다", () => {
  assert.deepStrictEqual(stage(s({ calib: { active: false, message: "평균 9도", result: { good: false }, can_keep: true } })).buttons, ["start", "keep", "redo"]);
});
test("거절된 이유를 보이고 다시 찍게 한다", () => assert.deepStrictEqual(stage(s({ marking: true, corners: four, error: "점이 화면 밖이에요" })), { text: "점이 화면 밖이에요", buttons: ["redo"], sizes: true }));
test("켜지기 전에는 누를 것이 없다", () => assert.deepStrictEqual(stage(s({ ready: false })).buttons, []));
test("물건이 저장된 점 밖이면 점부터 다시 찍게 한다", () => {
  const s = { ready: true, calibrated: true, marking: false, corners: [], checked: null, warn: "", error: "", outside: true, calib: { active: false, result: { saved: true } } };
  assert.deepStrictEqual(stage(s).buttons, ["redo"]);
  assert.ok(stage({ ...s, outside: false }).buttons.includes("start"));
  assert.match(stage({ ...s, marking: true }).text, /1번/);
});
test("자로 잴 곳을 찍은 점 위에 보인다", () => {
  const cm = { grid: [60, 40], eye: [30, 50] }, texts = n => rulers(four.slice(0, n), cm).map(l => l.text);
  assert.deepStrictEqual([texts(1), texts(2), texts(4)], [[], ["가로 60cm"], ["가로 60cm", "세로 40cm", "눈까지 30cm"]]);
  const eye = rulers([[0.2, 0.2], [0.8, 0.2], [0.8, 0.6], [0.2, 0.6]], cm)[2];
  assert.deepStrictEqual(eye.from, [0.5, 0.6]);
  assert.ok(eye.to[1] > 0.6 && eye.to[1] <= 0.98);
});
test("지금 몇 단계인지", () => {
  assert.deepStrictEqual([s({ ready: false }), s({}), s({ marking: true }), s({ marking: true, corners: four }), s({ calib: { active: true } }), s({ calib: { active: false, result: {} } })].map(stepOf), [0, 0, 1, 2, 3, 3]);
  assert.strictEqual(stepOf(s({ outside: true, calib: { active: false, result: {} } })), 0);
});
