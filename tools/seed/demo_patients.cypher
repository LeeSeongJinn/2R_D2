// 시연용 가짜 데이터. 실제 환자 정보를 넣지 않는다. 구조는 docs/DB.md.
// 실행할 때 $now(로컬 시각 문자열)를 준다. updated_at이 12시간보다 오래되면 거부되므로 시연 전에 다시 넣는다.
// vision/scene_graph가 지우는 라벨(Item, State 등)은 쓰지 않는다. MERGE라서 다시 실행해도 중복되지 않는다.

// 전달하는 물건
UNWIND [
  {id: 'water',   names: ['물', '물통', '생수'],        intake: 'drink', ml: 200, ingredients: []},
  {id: 'juice',   names: ['주스', '오렌지주스'],         intake: 'drink', ml: 200, ingredients: ['sugar']},
  {id: 'milk',    names: ['우유'],                      intake: 'drink', ml: 200, ingredients: ['milk']},
  {id: 'tissue',  names: ['곽티슈', '휴지', '티슈'],     intake: 'none',  ml: 0,   ingredients: []},
  {id: 'charger', names: ['충전기', '충전선'],           intake: 'none',  ml: 0,   ingredients: []},
  {id: 'cup',     names: ['컵', '물컵', '종이컵'],       intake: 'drink', ml: 200, ingredients: []},
  {id: 'airpods', names: ['에어팟', '이어폰'],           intake: 'none',  ml: 0,   ingredients: []}
] AS p
MERGE (x:Product {id: p.id})
SET x.names = p.names, x.intake = p.intake, x.ml = p.ml, x.info_checked = true
WITH x, p
UNWIND p.ingredients AS ing
MERGE (i:Ingredient {id: ing})
MERGE (x)-[:CONTAINS]->(i);

// 환자
UNWIND [
  {id: 'demo-01', npo: false, swallow: 'normal',   head_up: true, limit: 400},    // 수분 한도: 물 200ml 두 번까지, 세 번째는 거절
  {id: 'demo-02', npo: true,  swallow: 'normal',   head_up: true, limit: 1500},
  {id: 'demo-03', npo: false, swallow: 'normal',   head_up: true, limit: 1000},
  {id: 'demo-04', npo: false, swallow: 'impaired', head_up: false, limit: 1500}
] AS d
MERGE (p:Patient {id: d.id})
SET p.npo = d.npo, p.swallow = d.swallow, p.head_up = d.head_up, p.fluid_limit_ml = d.limit,
    p.allergy_checked = true, p.updated_at = localdatetime($now), p.updated_by = 'seed';

// demo-03: 우유 알레르기, 당뇨(당 금지)
MATCH (p:Patient {id: 'demo-03'})
MERGE (m:Ingredient {id: 'milk'})
MERGE (s:Ingredient {id: 'sugar'})
MERGE (c:Condition {id: 'diabetes'})
MERGE (p)-[:ALLERGIC_TO]->(m)
MERGE (c)-[:FORBIDS_INGREDIENT]->(s)
MERGE (p)-[:HAS_CONDITION]->(c);
