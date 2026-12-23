# 테스트는 emergency 등을 발행한다. 터미널 설정과 상관없이 로봇이 쓰는 도메인에서 떼어 놓는다
import os

os.environ["ROS_DOMAIN_ID"] = "77"
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
os.environ.pop("ROS_STATIC_PEERS", None)
