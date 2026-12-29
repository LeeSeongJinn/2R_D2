# manager → backend(화면). 요청이 어느 단계에 있고 어떻게 됐는지. 바뀔 때와 0.5초마다 보낸다.
std_msgs/Header header
string request_id
string step                # "" | choose(화면에서 고르기) | find(찾기) | confirm(확인) | safety(안전 살피기) | grasp(잡기) | done(끝). 꽂기(item plug)는 find, plug_check(옆 사람 확인), grasp, plug(꽂기), press(누르기), done
string result              # idle | running | done | refused | failed | cancelled | not_found | no_answer | stopped
string item                # 물건 label (water, tissue, charger)이나 plug(충전기 꽂기). 없으면 빈 문자열
string reason              # 거부·실패 이유 (환자에게 보일 문장)
