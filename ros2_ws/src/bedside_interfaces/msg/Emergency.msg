# 정지·긴급 (voice, 환자 화면 → robot 직통, manager, backend)
uint8 STOP=0                # "멈춰": 정지만
uint8 EMERGENCY=1           # "아파": 정지 + 간호사 호출
std_msgs/Header header
uint8 kind
string event_id            # 긴급 호출의 NurseCall.call_id와 같다 (중복 거르기)
string source              # voice, screen 등
string text                # 들은 말
