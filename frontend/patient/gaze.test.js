// node --test frontend/patient/gaze.test.js
const test = require("node:test");
const assert = require("node:assert");
const { under, whyNot } = require("./gaze.js");

const boxes = [{ id: "cup", x: 0.1, y: 0.1, w: 0.2, h: 0.2 }, { id: "", x: 0.5, y: 0.5, w: 0.1, h: 0.1 }], cards = [[0.05, 0.05], [0.5, 0.05]];

test("마우스 아래의 물건", () => assert.strictEqual(under(0.2, 0.2, boxes, cards).target, "cup"));
test("우리가 주는 물건이 아니면 고르지 않는다", () => assert.strictEqual(under(0.55, 0.55, boxes, cards).target, null));
test("점 근처는 예, 아니오", () => {
  assert.strictEqual(under(0.06, 0.06, boxes, cards).card, "yes");
  assert.strictEqual(under(0.5, 0.1, boxes, cards).card, "no");
  assert.strictEqual(under(0.3, 0.4, boxes, cards).card, null);
});
test("찾았지만 고를 수 없으면 까닭을 말한다", () => {
  assert.match(whyNot([{ label: "휴지", why: "책상 밖" }, { label: "휴지", why: "책상 밖" }]), /^휴지: 찍어 둔 점 밖/);
  assert.match(whyNot([{ label: "컵", why: "예/아니오 카드 옆" }]), /^컵: 예·아니오 점/);
  assert.strictEqual(whyNot([]) + whyNot(undefined), "");
});
