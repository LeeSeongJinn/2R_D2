# 시선 (gaze → manager). header.frame_id 기준, 길이 m
std_msgs/Header header
geometry_msgs/Point origin
geometry_msgs/Vector3 direction   # 단위 벡터
float32 confidence                # 0~1
