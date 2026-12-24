# 검출한 물체 하나. 좌표계는 DetectedObjects.header.frame_id, 길이 m, 각도 rad
# position: 물체를 감싸는 상자의 한가운데 (윗면 높이 = position.z + size.z / 2)
# size: x 긴 쪽, y 짧은 쪽, z 높이. yaw: 긴 쪽이 베이스 x축에서 돌아간 각도 [0, pi). 컵과 세운 물통은 0
string id
string label
geometry_msgs/Point position    # 윗면 중심. z는 윗면 높이 (잡는 높이가 아니다)
geometry_msgs/Vector3 size
float32 yaw
float32 confidence
