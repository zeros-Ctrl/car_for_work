#!/usr/bin/env bash
set -eo pipefail

STACK_DIR=/root/competition/nav2_inertial_mppi_avoid

source /opt/ros/humble/setup.bash
if [ -f /opt/tros/humble/setup.bash ]; then
  source /opt/tros/humble/setup.bash
fi
source /userdata/dev_ws/install/setup.bash
source /root/lslidar_ros2/install/setup.bash

build_ws() {
  local ws="$1"
  local package="$2"
  cd "${STACK_DIR}/${ws}"
  colcon build --packages-select "${package}" --symlink-install
  source "${STACK_DIR}/${ws}/install/setup.bash"
}

build_ws avoidance nav2_inertial_mppi_avoid_avoidance
build_ws stage1 stage1_state_machine
build_ws stage2 stage2_state_machine
build_ws stage3 stage3_state_machine

cd "${STACK_DIR}"
colcon build --packages-select nav2_inertial_mppi_avoid --symlink-install

echo "[OK] split workspaces built: avoidance stage1 stage2 stage3 main"
