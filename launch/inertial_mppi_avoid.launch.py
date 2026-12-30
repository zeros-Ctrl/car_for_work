#!/usr/bin/env python3
"""Launch inertial localization with Nav2 MPPI local cone avoidance."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    launch_dir = os.path.dirname(os.path.realpath(__file__))
    project_root = os.path.dirname(launch_dir)
    config_dir = os.path.join(project_root, "config")
    src_dir = os.path.join(project_root, "src")
    nav2_params = os.path.join(config_dir, "nav2_params.yaml")
    collision_params = os.path.join(config_dir, "collision_monitor.yaml")
    lidar_params = os.path.join(config_dir, "lslidar_n10_uart.yaml")
    origincar_share = get_package_share_directory("origincar_base")
    origincar_launch_dir = os.path.join(origincar_share, "launch")
    ekf_config = Path(origincar_share, "config", "ekf.yaml")
    imu_config = Path(origincar_share, "config", "imu.yaml")

    hardware = LaunchConfiguration("hardware")
    base_bringup = LaunchConfiguration("base_bringup")
    mission = LaunchConfiguration("mission")
    qr_enabled = LaunchConfiguration("qr_enabled")
    qr_test_route = LaunchConfiguration("qr_test_route")
    soft_boundary_enabled = LaunchConfiguration("soft_boundary_enabled")

    return LaunchDescription([
        DeclareLaunchArgument("hardware", default_value="true"),
        DeclareLaunchArgument("base_bringup", default_value="true"),
        DeclareLaunchArgument("mission", default_value="true"),
        # V24.4 A/B switch: set qr_enabled:=false to remove QR camera/decoder load.
        DeclareLaunchArgument("qr_enabled", default_value="true"),
        DeclareLaunchArgument("qr_test_route", default_value="counterclockwise"),
        DeclareLaunchArgument("soft_boundary_enabled", default_value="true"),

        Node(
            condition=IfCondition(base_bringup),
            package="origincar_base",
            executable="origincar_base_node",
            name="origincar_base",
            output="screen",
            parameters=[{
                "usart_port_name": "/dev/ttyACM0",
                "serial_baud_rate": 115200,
                "robot_frame_id": "base_footprint",
                "odom_frame_id": "odom_combined",
                "cmd_vel": "/cmd_vel_unused",
                "akm_cmd_vel": "/ackermann_cmd",
                "product_number": 0,
            }],
            remappings=[("imu/data_raw", "/base/imu/data_raw")],
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(origincar_launch_dir, "robot_mode_description.launch.py")
            ),
            condition=IfCondition(base_bringup),
        ),
        Node(
            condition=IfCondition(base_bringup),
            package="tf2_ros",
            executable="static_transform_publisher",
            name="base_to_link",
            arguments=[
                "0.41", "0.12", "0", "0", "0", "0",
                "base_footprint", "base_link",
            ],
        ),
        Node(
            condition=IfCondition(base_bringup),
            package="tf2_ros",
            executable="static_transform_publisher",
            name="base_to_gyro",
            arguments=[
                "0", "0", "0", "0", "0", "0",
                "base_footprint", "gyro_link",
            ],
        ),
        Node(
            condition=IfCondition(base_bringup),
            package="joint_state_publisher",
            executable="joint_state_publisher",
            name="joint_state_publisher",
        ),
        ExecuteProcess(
            condition=IfCondition(base_bringup),
            cmd=["python3", "/root/rdk_imu-main/bmi088_ros2_node.py"],
            output="screen",
        ),
        Node(
            condition=IfCondition(base_bringup),
            package="imu_filter_madgwick",
            executable="imu_filter_madgwick_node",
            parameters=[imu_config],
        ),
        Node(
            condition=IfCondition(base_bringup),
            package="robot_localization",
            executable="ekf_node",
            name="ekf_filter_node",
            output="screen",
            parameters=[ekf_config],
            remappings=[("odometry/filtered", "odom_combined")],
        ),
        Node(
            condition=IfCondition(hardware),
            package="lslidar_driver",
            executable="lslidar_driver_node",
            name="lslidar_driver_node",
            namespace="x10",
            output="screen",
            parameters=[lidar_params],
        ),
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="base_to_laser_frame_tf",
            arguments=[
                "--x", "-0.03", "--y", "0.01", "--z", "0.225",
                "--yaw", "0.0", "--pitch", "0.0", "--roll", "0.0",
                "--frame-id", "base_footprint", "--child-frame-id", "laser_frame",
            ],
        ),
        ExecuteProcess(
            cmd=[
                "python3",
                os.path.join(src_dir, "avoidance", "scan_filter", "cone_board_scan_filter.py"),
                "--ros-args",
                "-p", "input_topic:=/scan",
                "-p", "cone_scan_topic:=/scan_cones_costmap",
                "-p", "soft_boundary_scan_topic:=/scan_soft_boundary_observed",
                "-p", "min_range:=0.05",
                # V25 far/dense cone classification: two returns are enough at ~2m;
                # wide coarse groups are second-stage split before being called a board.
                "-p", "cone_min_points:=2",
                "-p", "cone_min_span_m:=0.03",
                "-p", "cone_max_span_m:=0.38",
                "-p", "board_min_span_m:=0.40",
                "-p", "cone_split_gap_m:=0.075",
                # Linearity filter: reclassify short straight board fragments as soft boundary.
                "-p", "linearity_filter_enabled:=true",
                "-p", "linearity_min_points:=10",
                "-p", "linearity_min_span_m:=0.20",
                "-p", "linearity_max_rms_m:=0.015",
                "-p", "linearity_max_ratio:=0.10",
            ],
            cwd=project_root,
            output="screen",
        ),
        Node(
            package="nav2_controller",
            executable="controller_server",
            name="controller_server",
            output="screen",
            parameters=[nav2_params],
            remappings=[("cmd_vel", "/cmd_vel_nav")],
        ),
        Node(
            package="nav2_velocity_smoother",
            executable="velocity_smoother",
            name="velocity_smoother",
            output="screen",
            parameters=[nav2_params],
            remappings=[
                ("cmd_vel", "/cmd_vel_nav"),
                ("cmd_vel_smoothed", "/cmd_vel_smoothed"),
            ],
        ),
        Node(
            package="nav2_collision_monitor",
            executable="collision_monitor",
            name="collision_monitor",
            output="screen",
            parameters=[collision_params],
        ),
        ExecuteProcess(
            condition=IfCondition(hardware),
            cmd=[
                "python3",
                os.path.join(src_dir, "control", "ackermann_converter.py"),
                "--ros-args",
                "-p", "min_turning_radius:=0.25",
                "-p", "max_forward_speed:=0.80",
                "-p", "max_reverse_speed:=0.25",
                "-p", "command_timeout:=0.25",
            ],
            cwd=project_root,
            output="screen",
        ),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_inertial_mppi_avoid",
            output="screen",
            parameters=[{
                "autostart": True,
                "bond_timeout": 0.0,
                "node_names": [
                    "controller_server",
                    "velocity_smoother",
                    "collision_monitor",
                ],
            }],
        ),
        ExecuteProcess(
            condition=IfCondition(mission),
            cmd=[
                "python3",
                os.path.join(src_dir, "inertial_rpp_mppi_followpath.py"),
                "--odom-topic", "/odom_combined",
                "--cmd-topic", "/cmd_vel_nav",
                "--frame-id", "odom_combined",
                # V24.7: mission keeps vx-integrated race coordinates. Only the outgoing
                # rolling Path is rigidly re-anchored to Nav2's current TF pose.
                "--path-frame-adapter-enabled", "true",
                "--nav-base-frame", "base_footprint",
                "--path-frame-adapter-log-period", "1.0",
                "--qr-enabled", qr_enabled,
                "--qr-test-route", qr_test_route,
                "--qr-launch-file", os.path.join(launch_dir, "qr_bringup.launch.py"),
                "--qr-retry-delay", "0.75",
                "--qr-result-topic", "/qr_result",
                "--vlm-launch-file", os.path.join(launch_dir, "vlm_bringup.launch.py"),
                "--vlm-trigger-topic", "/vlm_capture_trigger",
                # V24.3 curvature-limited FollowPath corridor avoidance. Cruise behavior remains unchanged.
                "--avoidance-enabled",
                "--cone-scan-topic", "/scan_cones_costmap",
                # V24.8: filtered board returns are a finite soft path penalty, NOT
                # a lethal ObstacleLayer source and NOT a Collision Monitor source.
                "--soft-boundary-enabled", soft_boundary_enabled,
                "--soft-boundary-scan-topic", "/scan_soft_boundary_observed",
                "--soft-boundary-status-topic", "/inertial_rpp_mppi/soft_boundary_status",
                "--soft-boundary-influence-distance", "0.30",
                "--soft-boundary-core-distance", "0.06",
                "--soft-boundary-peak-cost", "180",
                "--soft-boundary-max-shift", "0.15",
                "--soft-boundary-start-ramp", "0.24",
                "--soft-boundary-path-step", "0.05",
                "--soft-boundary-timeout", "0.40",
                "--soft-boundary-max-range", "2.60",
                "--soft-boundary-point-spacing", "0.035",
                "--soft-boundary-cone-guard-margin", "0.00",
                "--soft-boundary-log-period", "0.75",
                "--avoid-lidar-x", "-0.03",
                "--avoid-lidar-y", "0.01",
                "--avoid-lidar-yaw-deg", "0.0",
                "--avoid-confirm-scans", "2",
                "--avoid-track-timeout", "0.45",
                "--avoid-horizon", "2.40",
                "--avoid-secondary-split-gap", "0.075",
                "--avoidance-status-topic", "/inertial_rpp_mppi/avoidance_status",
                "--avoid-safety-margin", "0.055",
                "--avoid-max-offset", "0.30",
                # V25.1: score every cone-safe offset against the finite soft boundary.
                # Boundary remains traversable; this only makes a close boundary corridor
                # less attractive than a slightly wider open-side corridor.
                "--avoid-boundary-penalty-weight", "0.32",
                "--avoid-boundary-sample-step", "0.12",
                "--avoid-boundary-switch-bonus", "0.06",
                "--avoid-boundary-switch-min-ahead", "0.55",
                # V24.3: keep normal 30deg steering authority, but make avoidance
                # reference curves target <=16deg whenever there is enough preview.
                "--avoid-comfort-steer-deg", "16.0",
                "--avoid-emergency-steer-deg", "22.0",
                "--avoid-min-ramp-distance", "0.60",
                # V25: reach the selected lateral corridor 0.30m before the first cone,
                # and use most of the already available preview for a longer/lower-curvature ramp.
                "--avoid-pre-cone-hold", "0.30",
                "--avoid-comfort-ramp-scale", "1.45",
                "--avoid-use-available-fraction", "0.85",
                "--avoid-min-return-distance", "0.72",
                "--avoid-return-scale", "1.10",
                "--avoid-path-step", "0.06",
                "--avoid-speed-limit", "0.65",
                "--avoid-emergency-speed-limit", "0.55",
                "--avoid-critical-speed-limit", "0.45",
                # V24.5: after WP1 reverse, MPPI follows a temporary WP2-only merge path.
                # WP3 does not exist in that route until the physical WP2 gate is crossed.
                "--post-backup-join-radius", "0.35",
                "--post-backup-join-gate-half-width", "0.32",
                "--post-backup-join-gate-forward", "0.35",
                "--post-backup-join-path-step", "0.08",
                "--post-backup-join-speed-limit", "0.75",
                "--post-backup-join-min-tangent", "0.22",
                "--post-backup-join-max-tangent", "0.65",
                "--post-backup-join-start-tangent-scale", "0.42",
                "--post-backup-join-end-tangent-scale", "0.32",
                "--post-backup-join-max-heading-error-deg", "55.0",
                "--cruise-speed", "0.80",
                "--min-forward-speed", "0.30",
                "--local-path-length", "2.60",
                "--route-pass-radius", "0.22",
                "--path-skip-margin", "0.03",
                "--nearest-search-points", "8",
                "--progress-match-distance", "0.70",
                "--max-route-advance-points", "3",
                "--behind-route-tolerance", "0.08",
                # V25.2: acute-fold progress may advance only with route-consistent heading.
                "--progress-max-heading-error-deg", "70.0",
                "--pursuit-search-points", "14",
                "--target-forward-search-points", "8",  # legacy short look-ahead; V25.2 recovery uses route-arc search below
                "--target-min-forward", "0.02",
                "--path-entry-back-tolerance", "0.05",
                "--max-path-entry-chord", "0.80",
                "--approach-bridge-distance", "1.00",
                "--approach-bridge-points", "5",
                # V25.2 Race Continuity Recovery: never send a materially behind Path to
                # forward-only MPPI. Rejoin with a forward Bezier; if no rejoin is cone-safe,
                # sample a short forward Ackermann escape arc. Cones remain hard safety.
                "--recovery-behind-trigger", "0.05",
                "--recovery-route-search-distance", "2.60",
                "--recovery-min-forward", "0.25",
                "--recovery-min-rejoin-distance", "0.30",
                "--recovery-max-rejoin-heading-error-deg", "105.0",
                "--recovery-path-step", "0.055",
                "--recovery-min-tangent", "0.24",
                "--recovery-max-tangent", "0.72",
                "--recovery-tangent-scale", "0.46",
                "--recovery-end-tangent-scale", "0.38",
                "--recovery-comfort-steer-deg", "16.0",
                "--recovery-emergency-steer-deg", "22.0",
                "--recovery-cone-extra-margin", "0.02",
                "--recovery-boundary-weight", "0.28",
                "--recovery-speed-limit", "0.75",
                "--recovery-emergency-speed-limit", "0.58",
                "--recovery-tight-speed-limit", "0.45",
                "--recovery-exit-distance", "0.34",
                "--race-stall-speed", "0.08",
                "--race-stall-arm-delay", "0.20",
                "--race-stall-time", "0.35",
                "--race-recovery-cooldown", "0.30",
                "--recovery-escape-length", "0.70",
                "--recovery-escape-max-steer-deg", "22.0",
                "--recovery-escape-speed-limit", "0.40",
                "--recovery-escape-boundary-weight", "0.35",
                "--recovery-escape-replan-distance", "0.16",
                "--follow-goal-period", "0.35",
                "--follow-refresh-distance", "0.10",
                "--finish-radius", "0.20",
                "--finish-slow-radius", "0.50",
                "--finish-slow-speed", "0.20",
                "--speed-limit-topic", "/speed_limit",
                "--finish-timeout", "0.0",
                "--enable-wp1-backup",
            ],
            cwd=project_root,
            output="screen",
        ),
    ])
