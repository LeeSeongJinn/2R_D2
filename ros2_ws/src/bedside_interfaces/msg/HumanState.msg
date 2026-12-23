# 고정 카메라의 사람 감시 (gaze → robot). header.frame_id 기준, 길이 m
std_msgs/Header header
bool valid                        # 감시를 못 하면 false. 환자가 안 보여도 false
geometry_msgs/Point[] heads
geometry_msgs/Point[] bodies
geometry_msgs/Point[] hands
