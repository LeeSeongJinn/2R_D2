// node --test frontend/patient/calib.test.js
const test = require("node:test");
const assert = require("node:assert");
const { stage } = require("./calib.js");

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
test("거절된 이유를 보이고 다시 찍게 한다", () => assert.deepStrictEqual(stage(s({ marking: true, corners: four, error: "점이 화면 밖이에요" })), { text: "점이 화면 밖이에요", buttons: ["redo"] }));
test("켜지기 전에는 누를 것이 없다", () => assert.deepStrictEqual(stage(s({ ready: false })).buttons, []));
