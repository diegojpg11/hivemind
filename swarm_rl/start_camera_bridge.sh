#!/usr/bin/env bash
# Sends each drone's Gazebo camera video into ROS 2 as /drone1/camera,
# /drone2/camera, /drone3/camera (plus lens info on /droneN/camera_info).
# Leave this running in its own window.
#
#   bash start_camera_bridge.sh          # 3 drones (default)
#   bash start_camera_bridge.sh 5        # 5 drones

N=${1:-3}
WORLD=${GZ_WORLD:-default}
MODEL=${DRONE_MODEL:-x500_mono_cam_down}

TOPICS=()
REMAPS=()
for i in $(seq 1 "$N"); do
  GZ_CAM="/world/${WORLD}/model/${MODEL}_${i}/link/camera_link/sensor/camera"
  TOPICS+=("${GZ_CAM}/image@sensor_msgs/msg/Image[gz.msgs.Image")
  TOPICS+=("${GZ_CAM}/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo")
  REMAPS+=(-r "${GZ_CAM}/image:=/drone${i}/camera")
  REMAPS+=(-r "${GZ_CAM}/camera_info:=/drone${i}/camera_info")
done

echo "Bridging ${N} drone cameras into ROS 2..."
exec ros2 run ros_gz_bridge parameter_bridge "${TOPICS[@]}" --ros-args "${REMAPS[@]}"
