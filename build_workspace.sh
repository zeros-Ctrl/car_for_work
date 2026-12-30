#!/usr/bin/env bash
set -eo pipefail

STACK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source /opt/ros/humble/setup.bash
if [ -f /opt/tros/humble/setup.bash ]; then
  source /opt/tros/humble/setup.bash
fi
source /userdata/dev_ws/install/setup.bash
source /root/lslidar_ros2/install/setup.bash

cd "${STACK_DIR}"
colcon build --packages-select nav2_inertial_mppi_avoid

echo "[OK] workspace built: nav2_inertial_mppi_avoid"
