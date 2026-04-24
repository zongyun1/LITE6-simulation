#!/usr/bin/env bash
# Install ROS 2 Jazzy Jalisco + MoveIt 2 + Gazebo on Ubuntu 24.04.
# Safe to re-run; each step is guarded.
set -euo pipefail

if ! grep -q "Ubuntu 24.04" /etc/os-release; then
  echo "warning: this script targets Ubuntu 24.04 (noble); continuing anyway" >&2
fi

sudo apt update
sudo apt install -y software-properties-common curl gnupg lsb-release locales

sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8

sudo add-apt-repository -y universe

# ROS 2 apt repository (official ros-apt-source package)
if ! dpkg -s ros2-apt-source >/dev/null 2>&1; then
  export ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F tag_name | awk -F\" '{print $4}')
  curl -L -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo $VERSION_CODENAME)_all.deb"
  sudo apt install -y /tmp/ros2-apt-source.deb
fi

sudo apt update
sudo apt upgrade -y

# Core ROS + build tools
sudo apt install -y \
  ros-jazzy-desktop \
  ros-dev-tools \
  python3-colcon-common-extensions \
  python3-rosdep \
  python3-vcstool \
  python3-argcomplete

# MoveIt 2 + Gazebo Harmonic bridge
sudo apt install -y \
  ros-jazzy-moveit \
  ros-jazzy-moveit-py \
  ros-jazzy-moveit-resources \
  ros-jazzy-ros-gz \
  ros-jazzy-gz-ros2-control \
  ros-jazzy-ros2-control \
  ros-jazzy-ros2-controllers \
  ros-jazzy-xacro \
  ros-jazzy-joint-state-publisher-gui \
  ros-jazzy-robot-state-publisher \
  ros-jazzy-rviz2

# rosdep DB
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init
fi
rosdep update

# Helpful shell setup (idempotent)
grep -qxF 'source /opt/ros/jazzy/setup.bash' ~/.bashrc || \
  echo 'source /opt/ros/jazzy/setup.bash' >> ~/.bashrc

echo "done. open a new shell or: source /opt/ros/jazzy/setup.bash"
