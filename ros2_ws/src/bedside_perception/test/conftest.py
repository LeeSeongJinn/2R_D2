# 노드 시험은 가짜 영상과 TF를 발행한다. 로봇·mock 도메인과 떼어 놓는다
import os

os.environ["ROS_DOMAIN_ID"] = str(80 + os.getpid() % 20)     # 같은 PC의 다른 시험·mock과 섞이지 않게
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
os.environ.pop("ROS_STATIC_PEERS", None)
