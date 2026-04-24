#!/usr/bin/env bash
# Import xarm_ros2 into lite6_ws/src and resolve rosdep dependencies.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
WS="${HERE}/lite6_ws"

if [ ! -f /opt/ros/jazzy/setup.bash ]; then
  echo "ROS 2 Jazzy not found. Run scripts/install_ros2_jazzy.sh first." >&2
  exit 1
fi
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash

mkdir -p "${WS}/src"
cd "${WS}"

if [ ! -d "src/xarm_ros2" ]; then
  vcs import src < "${HERE}/lite6.repos"
  # xarm_ros2 has its own nested submodules / repos:
  if [ -f "src/xarm_ros2/ReadMe.md" ] || [ -f "src/xarm_ros2/README.md" ]; then
    cd src/xarm_ros2
    git submodule sync --recursive || true
    git submodule update --init --recursive
    cd "${WS}"
  fi
fi

rosdep install --from-paths src --ignore-src -r -y \
  --skip-keys "gazebo_ros2_control gazebo_ros_pkgs" || true

echo "bootstrap ok. now: cd ${WS} && colcon build --symlink-install"
