cmake_minimum_required(VERSION 3.8)
project(bedside_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Utterance.msg"
  "msg/Emergency.msg"
  "msg/GazeRay.msg"
  "msg/GazeTarget.msg"
  "msg/DetectedObject.msg"
  "msg/DetectedObjects.msg"
  "msg/ScreenBox.msg"
  "msg/ScreenBoxes.msg"
  "msg/RobotStatus.msg"
  "msg/NurseCall.msg"
  "msg/PatientPrompt.msg"
  "msg/TaskStatus.msg"
  "msg/Heartbeat.msg"
  "msg/HumanState.msg"
  "srv/ReleaseStop.srv"
  "action/LookAt.action"
  "action/Deliver.action"
  DEPENDENCIES std_msgs geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
