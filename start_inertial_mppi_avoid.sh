#!/usr/bin/env bash
set -eo pipefail

STACK_DIR=/root/competition/nav2_inertial_mppi_avoid

# V24.4 QR A/B test defaults. Override per run with environment variables if needed.
QR_ENABLED="${QR_ENABLED:-true}"
QR_TEST_ROUTE="${QR_TEST_ROUTE:-counterclockwise}"

source /opt/ros/humble/setup.bash
if [ -f /opt/tros/humble/setup.bash ]; then
  source /opt/tros/humble/setup.bash
fi
source /userdata/dev_ws/install/setup.bash
source /root/lslidar_ros2/install/setup.bash
for ws in avoidance stage1 stage2 stage3; do
  if [ -f "${STACK_DIR}/${ws}/install/setup.bash" ]; then
    source "${STACK_DIR}/${ws}/install/setup.bash"
  fi
done
if [ -f "${STACK_DIR}/install/setup.bash" ]; then
  source "${STACK_DIR}/install/setup.bash"
fi
set -u

python3 -m py_compile \
  "${STACK_DIR}/ackermann_converter.py" \
  "${STACK_DIR}/avoidance/src/nav2_inertial_mppi_avoid_avoidance/cone_board_scan_filter.py" \
  "${STACK_DIR}/avoidance/src/nav2_inertial_mppi_avoid_avoidance/local_avoidance.py" \
  "${STACK_DIR}/avoidance/src/nav2_inertial_mppi_avoid_avoidance/soft_boundary.py" \
  "${STACK_DIR}/stage1/src/stage1_state_machine/stage1_state_machine.py" \
  "${STACK_DIR}/stage2/src/stage2_state_machine/stage2_state_machine.py" \
  "${STACK_DIR}/stage3/src/stage3_state_machine/stage3_state_machine.py" \
  "${STACK_DIR}/inertial_rpp_mppi_followpath.py" \
  "${STACK_DIR}/inertial_mppi_avoid.launch.py"

ros2 pkg prefix origincar_base >/dev/null
ros2 pkg prefix nav2_controller >/dev/null
ros2 pkg prefix nav2_mppi_controller >/dev/null
ros2 pkg prefix nav2_collision_monitor >/dev/null
ros2 pkg prefix nav2_velocity_smoother >/dev/null

if [ "${CHECK_ONLY:-false}" = "true" ]; then
  timeout 6 ros2 launch "${STACK_DIR}/inertial_mppi_avoid.launch.py" --show-args >/dev/null
  echo "[OK] inertial MPPI cone-avoid stack files and launch arguments are valid."
  exit 0
fi

running_processes="$(
  ps -eo pid=,ppid=,stat=,args= | awk -v self_pid="$$" '
    $1 == self_pid { next }
    /awk/ { next }
    /start_inertial_mppi_avoid[.]sh/ { next }
    /ros2 launch .*nav2_inertial_mppi_avoid/ ||
    /origincar_base_node/ ||
    /ekf_node/ ||
    /lslidar_driver_node/ ||
    /controller_server/ ||
    /velocity_smoother/ ||
    /collision_monitor/ ||
    /ackermann_converter[.]py/ ||
    /cone_board_scan_filter[.]py/ ||
    /inertial_rpp_mppi_followpath[.]py/ { print }
  '
)"

if [ -n "${running_processes}" ]; then
  echo "[REFUSE] Another chassis/navigation process is already running." >&2
  echo "Stop the old stack first; this script will not kill it automatically." >&2
  echo "${running_processes}" >&2
  exit 2
fi

echo "[NAV2] V25.2 race-continuity recovery + V25.1 boundary-aware early avoidance + V24.7 frame adapter + MPPI."
echo "[SCAN] V25: 2-point far cones + dense-cone secondary split -> hard cones; continuous boards -> soft boundary."
echo "[CMD]  /cmd_vel_nav -> velocity_smoother -> collision_monitor -> /cmd_vel -> ackermann_converter -> /ackermann_cmd."
echo "[FRAME] Mission x/y stay vx-integrated; outgoing Path is re-anchored to odom_combined->base_footprint TF each refresh."
echo "[QR]   qr_enabled=${QR_ENABLED}, qr_test_route=${QR_TEST_ROUTE}"
echo "[RECOVERY] Behind target/stall -> forward-only Bezier rejoin or cone-safe Ackermann escape; Collision Monitor still owns emergency stop."
echo "[STOP] Ctrl-C or kill launch; collision monitor uses cone-only emergency stop."
exec ros2 launch "${STACK_DIR}/inertial_mppi_avoid.launch.py" \
  qr_enabled:="${QR_ENABLED}" \
  qr_test_route:="${QR_TEST_ROUTE}"
