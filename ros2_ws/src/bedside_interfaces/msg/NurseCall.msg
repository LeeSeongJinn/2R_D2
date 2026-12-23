# 간호사 호출 (manager → backend)
std_msgs/Header header
string call_id             # manager가 만든 고유 번호 (DB가 꺼져도 호출할 수 있게)
string request_id
bool urgent
string reason
string said                # 환자가 한 말
