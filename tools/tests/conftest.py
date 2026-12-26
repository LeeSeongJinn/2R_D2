# 시험은 노드와 신호를 만든다. 터미널 설정과 상관없이 로봇이 쓰는 도메인(60)에서 떼어 놓는다. 2026-12-26: 실제 관절값이 시험에 섞여 들어왔다
import os

os.environ["ROS_DOMAIN_ID"] = str(80 + os.getpid() % 20)
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
os.environ.pop("ROS_STATIC_PEERS", None)
