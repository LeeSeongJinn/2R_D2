// 아이콘과 물건 그림 (실제 사진은 나중에)
const ic = d => `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true">${d}</svg>`;
const I = {
  eye: ic('<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>'),
  mic: ic('<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>'),
  bot: ic('<path d="M4 21h9M8 21v-5l-3-5 6-6 5 4M16 9l3-1M16 9l1 4"/><circle cx="11" cy="5" r="1.5"/>'),
  bell: ic('<path d="M6 16V11a6 6 0 0 1 12 0v5l2 2H4zM10 21h4"/>'),
  ok: ic('<path d="M5 13l4 4L19 7"/>'), x: ic('<path d="M6 6l12 12M18 6L6 18"/>'),
  now: ic('<circle cx="12" cy="12" r="6" fill="currentColor"/>'), todo: ic('<circle cx="12" cy="12" r="6"/>'),
};
/* 사진 자리: 실제로는 손목 카메라에서 잘라 온 물건 사진이 들어간다 (저장하지 않음) */
const THING = {
  물통: '<path d="M88 32h24v14H88z" fill="#0c2f47"/><path d="M88 46c0 12-18 14-18 34v68c0 7 5 12 12 12h36c7 0 12-5 12-12V80c0-20-18-22-18-34z" fill="#bfe3f7" stroke="#0369a1" stroke-width="3"/><path d="M70 96h60v34H70z" fill="#0369a1"/>',
  컵: '<path d="M64 62h72l-9 92c-1 6-5 10-11 10H84c-6 0-10-4-11-10z" fill="#bfe3f7" stroke="#0369a1" stroke-width="3"/><path d="M68 100h64l-5 53c-1 5-4 8-9 8H82c-5 0-8-3-9-8z" fill="#0369a1" opacity=".45"/><ellipse cx="100" cy="62" rx="36" ry="7" fill="#fff" stroke="#0369a1" stroke-width="3"/>',
  휴지: '<path d="M46 98h108v56H46z" fill="#fff" stroke="#0c2f47" stroke-width="3"/><path d="M46 98l16-18h76l16 18z" fill="#dbeafe" stroke="#0c2f47" stroke-width="3"/><path d="M88 88c-12-14-4-40 10-46 2 14 14 12 20 6 6 16 2 30-6 40z" fill="#fff" stroke="#0c2f47" stroke-width="3"/>',
  충전기: '<path d="M62 70h56v60H62z" rx="8" fill="#fff" stroke="#0c2f47" stroke-width="3"/><path d="M76 70V48M104 70V48" stroke="#0c2f47" stroke-width="7"/><path d="M90 130c0 42 70 34 70-10V92" fill="none" stroke="#0c2f47" stroke-width="7"/><path d="M149 72h22v22h-22z" fill="#0c2f47"/>',
  꽂기: '<path d="M34 128h132v34H34z" fill="#fff" stroke="#0c2f47" stroke-width="3"/><path d="M50 145h12M138 145h12" stroke="#0c2f47" stroke-width="7" stroke-linecap="round"/><path d="M74 58h52v46H74z" fill="#bfe3f7" stroke="#0369a1" stroke-width="3"/><path d="M88 104v20M112 104v20" stroke="#0c2f47" stroke-width="7"/><path d="M100 14v26M89 31l11 12 11-12" fill="none" stroke="#0369a1" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>',
};
THING.과자 = '<ellipse cx="100" cy="152" rx="62" ry="12" fill="#fff" stroke="#0c2f47" stroke-width="3"/><path d="M74 62h52v88H74z" fill="#c98a4b" stroke="#0c2f47" stroke-width="3"/><path d="M74 62h52v40c-9 8-17-4-26 3s-17 4-26-2z" fill="#5b3418"/>';
const pic = n => `<span class="pic"><svg viewBox="0 0 200 200" preserveAspectRatio="xMidYMid meet" aria-hidden="true"><ellipse cx="100" cy="166" rx="66" ry="10" fill="#c3d4e3"/>${THING[n]}</svg></span>`;
const live = (label, thing = "") => `<div class="live"><img alt="로봇 카메라 화면" hidden><svg class="scene" viewBox="0 0 800 340" preserveAspectRatio="xMidYMid slice" aria-label="로봇 그림">
  <rect width="800" height="340" fill="#dbe7f1"/><path d="M0 250h800v90H0z" fill="#b9cbdb"/>
  <path d="M120 168h40v92h-40z" fill="#fff" opacity=".5"/>
  <g class="robot-arm"><path d="M690 340V250L610 100L450 92L420 150" fill="none" stroke="#64748b" stroke-width="34" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="610" cy="100" r="24" fill="#fff" stroke="#64748b" stroke-width="10"/><circle cx="450" cy="92" r="22" fill="#fff" stroke="#64748b" stroke-width="10"/>
    <g transform="translate(320,112)">${thing}</g><path d="M386 150h68v18M386 168v42M454 168v42" fill="none" stroke="#334155" stroke-width="12" stroke-linecap="round"/></g>
</svg><span>${label}</span></div>`;
