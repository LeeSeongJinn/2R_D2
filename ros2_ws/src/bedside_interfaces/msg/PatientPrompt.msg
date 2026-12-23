# 환자용 화면에 보여 줄 질문 (manager → backend). 대답은 음성으로 받는다
std_msgs/Header header
string request_id
string question
string object_id           # 확인 중인 물체. 없으면 빈 문자열
