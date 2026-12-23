# 검출한 물체 하나. 좌표계는 DetectedObjects.header.frame_id, 길이 m, 각도 rad
string id
string label
geometry_msgs/Point position
geometry_msgs/Vector3 size
float32 yaw
float32 confidence
