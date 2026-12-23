# 로봇 상태 (robot → manager, backend)
uint8 IDLE=0
uint8 MOVING=1
uint8 STOPPED=2
uint8 ERROR=3

std_msgs/Header header
uint8 state
string request_id
string phase               # 예: 접근, 잡기, 이동, 놓기
string reason              # 정지·오류 이유 (사람이 읽는 문장)

uint8 CAUSE_NONE=0
uint8 CAUSE_VOICE_STOP=1
uint8 CAUSE_EMERGENCY=2
uint8 CAUSE_SAFETY=3        # 검사 위반
uint8 CAUSE_LOST=4          # 연결·감시·생존 신호 끊김, 시간 초과
uint8 stop_cause
bool needs_release
string holding_object_id    # 쥔 물체. 없으면 빈 문자열
