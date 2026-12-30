#!/usr/bin/env python3
"""Modular inertial RPP + Nav2 MPPI FollowPath mission orchestrator.

Composed from:
  - mission_common.py (data models, waypoint constants, geometry helpers)
  - mission_route.py (route building, progress tracking, target selection)
  - race_recovery.py (stall watchdog, forward Bezier rejoin, escape arc)
  - side_task_manager.py (QR/VLM subprocess & trigger management)
  - avoidance_integration.py (local_avoidance + soft_boundary adapters)
  - followpath_bridge.py (Path builder, TF adapter, FollowPath action, speed limits)
  - waypoint_stage_logic.py (waypoint transitions, WP1 backup, finish, status log)
"""

import argparse
import math
import os
import signal
import subprocess
import sys
import threading
from typing import Dict, List, Optional, Tuple

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import FollowPath
from nav2_msgs.msg import SpeedLimit
from nav_msgs.msg import Odometry, Path
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

_SRC_DIR = os.path.dirname(os.path.realpath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from avoidance.boundary.soft_boundary import SoftBoundaryConfig, SoftBoundaryPathShaper
from avoidance.integration.avoidance_integration import AvoidanceIntegrationMixin
from avoidance.local.local_avoidance import AvoidanceConfig, LocalAvoidancePlanner
from cruise.bridge.followpath_bridge import FollowPathBridgeMixin
from cruise.common.mission_common import (
    CLOCKWISE_TAIL,
    COUNTERCLOCKWISE_TAIL,
    VLM_TRIGGER_WP_INDEX,
    VLM_WP_INDEX,
    WP1,
    Anchor,
    CruiseState,
    RoutePoint,
    argparse_bool,
    catmull_rom,
    clamp,
    clamp_to_segment_bounds,
    crossed_waypoint_plane,
    dist,
    distance_to_route,
    normalize_angle,
    point_to_segment_distance,
    quaternion_from_yaw,
    sample_catmull,
    stamp_to_sec,
    yaw_from_odom,
)
from cruise.planning.mission_route import MissionRouteMixin
from cruise.recovery.race_recovery import RaceRecoveryMixin
from cruise.tasks.side_task_manager import SideTaskManagerMixin
from cruise.tasks.waypoint_stage_logic import WaypointStageMixin


class DenseRppCruise(
    Node,
    MissionRouteMixin,
    RaceRecoveryMixin,
    SideTaskManagerMixin,
    AvoidanceIntegrationMixin,
    FollowPathBridgeMixin,
    WaypointStageMixin,
):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("dense_rpp_cruise")
        self.args = args
        self.state = CruiseState(args.initial_x, args.initial_y, args.initial_yaw)
        # Direction is intentionally unknown at startup.  The car starts toward WP1
        # immediately while QR decoding runs in parallel; only WP2..WP14 depend on it.
        self.anchors: List[Anchor] = [WP1]
        self.route_direction: Optional[str] = None
        self.qr_value: Optional[int] = None
        self.route_source = "qr_live"
        self.qr_process: Optional[subprocess.Popen] = None
        self.qr_process_done = False
        self.qr_exit_code: Optional[int] = None
        self.qr_lock = threading.Lock()
        self.waiting_for_qr_route = False
        # V22: QR failure is never terminal. If one launch exits without a captured
        # value, restart it after a short cooldown. This applies both while driving
        # Start->WP1 and while temporarily waiting after WP1.
        self.qr_attempt = 0
        self.last_qr_start_s = -math.inf
        self.last_qr_wait_log_s = -math.inf

        # VLM is deliberately NOT part of route selection or path progression.
        # It is launched once after WP7 is route-passed and then runs independently.
        self.vlm_process: Optional[subprocess.Popen] = None
        self.vlm_process_done = False
        self.vlm_exit_code: Optional[int] = None
        self.vlm_started = False
        # WP8 capture trigger is a one-shot side-task event. It never blocks or alters navigation.
        self.vlm_capture_triggered = False

        self.route: List[RoutePoint] = []
        self.anchor_route_index: Dict[int, int] = {}
        # V17 separates confirmed race progress from the point currently pursued.
        # route_index only moves after the car is genuinely close to the nominal route.
        # pursuit_index is free to move within a short ordered forward window so MPPI
        # can chase a nearby point after a cone detour without falsely completing laps.
        self.route_index = 0
        self.pursuit_index = 0
        self.route_start = (args.initial_x, args.initial_y)
        self.last_target_index = 0
        self.last_target = (args.initial_x, args.initial_y)
        self.last_lookahead = args.min_lookahead_distance
        self.last_steer = 0.0
        self.last_cmd_v = 0.0
        self.last_cmd_wz = 0.0
        self.last_stage = "to_wp1"
        self.follow_client = ActionClient(self, FollowPath, args.follow_action)
        self.follow_goal_handle = None
        self.follow_result_future = None
        self.follow_request_future = None
        self.follow_goal_generation = 0
        self.follow_result_generation = 0
        self.last_follow_goal_s = -math.inf
        self.last_follow_log_s = -math.inf
        # V18 decouples steering response from FollowPath refresh.  Rebuilding a local
        # path while the car is almost stationary can make the path entry direction
        # move left/right with pursuit matching and provoke needless steering hunting.
        # Keep the active reference stable until the chassis has actually translated.
        self.last_follow_pose: Optional[Tuple[float, float]] = None
        # V24.2: WP14 uses distance-based soft braking instead of a mandatory timeout.
        # > slow radius: normal MPPI speed.  Inside slow radius: Controller Server speed
        # limit.  Inside stop radius: cancel FollowPath and latch the mission stopped.
        # finish_timeout is retained only as an optional compatibility fallback and is
        # disabled by default / in the supplied launch (0.0).
        self.finish_stage_started_s: Optional[float] = None
        self.finish_brake_active = False
        self.active_nav_speed_limit: Optional[float] = None
        # V24.3: finish braking and avoidance both use Nav2 SpeedLimit. Keep their
        # requests separate and publish the smaller cap so clearing avoidance can never
        # accidentally clear the WP14 0.20 m/s brake limit.
        self.finish_speed_limit_request: Optional[float] = None
        self.avoid_speed_limit_request: Optional[float] = None
        self.join_speed_limit_request: Optional[float] = None
        self.last_finish_brake_log_s = -math.inf
        self.last_follow_result = "idle"
        self.force_next_follow_goal = True
        self.follow_retry_after_s = -math.inf
        self.last_local_path_length = 0.0
        self.last_local_path_poses = 0
        self.last_path_first_segment = 0.0
        self.last_path_entry_index = 0
        self.last_nearest_distance = 0.0
        self.last_pursuit_distance = 0.0
        self.last_progress_confirmed = True
        self.last_backup_log_s = -math.inf

        # V25.2 Race Continuity Recovery. Normal race cruise must never hand a
        # forward-only Ackermann controller a local Path whose entry is behind the car.
        # Recovery remains a Path-level mechanism: it does not publish direct steering,
        # does not bypass cone hard safety / Collision Monitor, and is disabled during
        # the mandatory WP1 reverse and the WP14 terminal stop.
        self.race_recovery_requested = False
        self.race_recovery_active = False
        self.race_recovery_reason = "idle"
        self.race_recovery_mode = "idle"
        self.race_recovery_rejoin_index: Optional[int] = None
        self.race_recovery_started_s: Optional[float] = None
        self.race_stall_started_s: Optional[float] = None
        self.last_race_recovery_trigger_s = -math.inf
        self.last_race_recovery_log_s = -math.inf
        self.last_entry_forward = math.inf
        self.last_target_forward = math.inf
        self.last_recovery_forward = math.inf
        self.last_recovery_max_steer_deg = 0.0
        self.last_recovery_boundary_penalty = 0.0
        self.recovery_speed_limit_request: Optional[float] = None

        # V24.7 Path Frame Adapter:
        # mission x/y remain the proven vx-integrated competition coordinates. Nav2,
        # however, evaluates FollowPath in its TF frame (odom_combined->base_footprint),
        # whose absolute x/y may be biased. Never feed mission absolute coordinates to
        # Nav2 unchanged. At each rolling FollowPath refresh, rigidly re-anchor the entire
        # local path so its vehicle-relative geometry is identical in Nav2's current TF.
        self.tf_buffer = Buffer() if self.args.path_frame_adapter_enabled else None
        self.tf_listener = (
            TransformListener(self.tf_buffer, self, spin_thread=False)
            if self.tf_buffer is not None else None
        )
        self.last_frame_adapter_warn_s = -math.inf
        self.last_frame_adapter_log_s = -math.inf
        self.last_nav_tf_pose: Optional[Tuple[float, float, float]] = None
        self.last_frame_adapter_translation = 0.0
        self.last_frame_adapter_yaw_delta = 0.0
        self.last_adapted_goal_distance = 0.0

        # V24.5: the mandatory WP1 reverse may end at a slightly different pose each run.
        # Do not let that pose reshape the official WP2->WP14 race route. Instead run a
        # temporary MPPI-controlled join path that contains WP2 only; until the physical
        # WP2 join gate is satisfied there is literally no WP3 sample available to chase.
        self.post_backup_join_active = False
        self.post_backup_join_started_s: Optional[float] = None

        # V24: keep the proven cruise / pursuit / FollowPath behavior unchanged.
        # Avoidance is a stateful route-anchored Path modifier placed *before* FollowPath;
        # it never publishes cmd_vel and therefore never fights MPPI for steering authority.
        self.avoidance = LocalAvoidancePlanner(
            AvoidanceConfig(
                enabled=bool(args.avoidance_enabled),
                lidar_x=float(args.avoid_lidar_x),
                lidar_y=float(args.avoid_lidar_y),
                lidar_yaw=math.radians(float(args.avoid_lidar_yaw_deg)),
                confirm_scans=max(1, int(args.avoid_confirm_scans)),
                track_timeout=max(0.10, float(args.avoid_track_timeout)),
                horizon=max(0.60, float(args.avoid_horizon)),
                secondary_split_gap=clamp(float(args.avoid_secondary_split_gap), 0.03, 0.14),
                safety_margin=max(0.0, float(args.avoid_safety_margin)),
                max_offset=max(0.06, float(args.avoid_max_offset)),
                wheelbase=max(0.05, float(args.wheelbase)),
                comfort_steer_deg=max(5.0, float(args.avoid_comfort_steer_deg)),
                emergency_steer_deg=max(
                    float(args.avoid_comfort_steer_deg),
                    float(args.avoid_emergency_steer_deg),
                ),
                minimum_ramp_distance=max(0.30, float(args.avoid_min_ramp_distance)),
                pre_cone_hold=max(0.05, float(args.avoid_pre_cone_hold)),
                comfort_ramp_scale=max(1.0, float(args.avoid_comfort_ramp_scale)),
                use_available_fraction=clamp(float(args.avoid_use_available_fraction), 0.0, 1.0),
                minimum_return_distance=max(0.30, float(args.avoid_min_return_distance)),
                return_distance_scale=max(1.0, float(args.avoid_return_scale)),
                path_sample_step=clamp(float(args.avoid_path_step), 0.03, 0.12),
                avoid_speed_limit=max(0.10, float(args.avoid_speed_limit)),
                emergency_speed_limit=max(0.10, float(args.avoid_emergency_speed_limit)),
                critical_speed_limit=max(0.10, float(args.avoid_critical_speed_limit)),
                boundary_penalty_weight=max(0.0, float(args.avoid_boundary_penalty_weight)),
                boundary_sample_step=clamp(float(args.avoid_boundary_sample_step), 0.06, 0.30),
                boundary_side_switch_bonus=max(0.0, float(args.avoid_boundary_switch_bonus)),
                boundary_switch_min_ahead=max(0.0, float(args.avoid_boundary_switch_min_ahead)),
            )
        )
        self.last_avoid_log_s = -math.inf

        # V24.8: finite soft boundary penalty. Board/boundary returns are intentionally
        # NOT inserted into Nav2 ObstacleLayer, because that would make them lethal like
        # cones. Instead a bounded mission-frame path bias discourages the rolling Path
        # from approaching/crossing the boundary while still allowing it as a last resort.
        self.soft_boundary = SoftBoundaryPathShaper(
            SoftBoundaryConfig(
                enabled=bool(args.soft_boundary_enabled),
                lidar_x=float(args.avoid_lidar_x),
                lidar_y=float(args.avoid_lidar_y),
                lidar_yaw=math.radians(float(args.avoid_lidar_yaw_deg)),
                max_range=max(0.50, float(args.soft_boundary_max_range)),
                observation_timeout=max(0.10, float(args.soft_boundary_timeout)),
                point_spacing=clamp(float(args.soft_boundary_point_spacing), 0.02, 0.12),
                influence_distance=max(0.10, float(args.soft_boundary_influence_distance)),
                core_distance=max(0.0, float(args.soft_boundary_core_distance)),
                peak_cost=clamp(float(args.soft_boundary_peak_cost), 1.0, 252.0),
                max_shift=clamp(float(args.soft_boundary_max_shift), 0.0, 0.19),
                start_ramp_distance=max(0.08, float(args.soft_boundary_start_ramp)),
                max_point_step=clamp(float(args.soft_boundary_path_step), 0.03, 0.12),
                cone_guard_margin=max(0.0, float(args.soft_boundary_cone_guard_margin)),
            )
        )
        self.last_soft_boundary_log_s = -math.inf

        # V25.1: connect finite soft-boundary cost into the cone corridor selector itself.
        # If boundary is disabled/stale the evaluator returns zero and V25 cone-only
        # selection is recovered. Boundary is never a hard candidate veto.
        self.avoidance.set_boundary_cost_evaluator(
            self.soft_boundary.normalized_cost_at_point if self.args.soft_boundary_enabled else None
        )

        # Normal MPPI/controller traffic goes through cmd_topic (/cmd_vel_nav).
        # WP1 reverse keeps the original known-good direct chassis command.
        self.cmd_pub = self.create_publisher(Twist, args.cmd_topic, 10)
        self.backup_pub = self.create_publisher(Twist, args.backup_cmd_topic, 10)
        self.path_pub = self.create_publisher(Path, args.path_topic, 1)
        # Nav2 Controller Server consumes nav2_msgs/SpeedLimit. percentage=False means
        # speed_limit is an absolute m/s cap; speed_limit=0.0 clears the restriction.
        self.speed_limit_pub = self.create_publisher(
            SpeedLimit, args.speed_limit_topic, 10
        )
        self.odom_sub = self.create_subscription(
            Odometry, args.odom_topic, self.odom_callback, 20
        )
        cone_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.cone_scan_sub = self.create_subscription(
            LaserScan, args.cone_scan_topic, self.cone_scan_callback, cone_qos
        )
        self.boundary_scan_sub = None
        if self.args.soft_boundary_enabled:
            self.boundary_scan_sub = self.create_subscription(
                LaserScan, args.soft_boundary_scan_topic, self.boundary_scan_callback, cone_qos
            )
        self.avoid_status_pub = self.create_publisher(
            String, args.avoidance_status_topic, 10
        )
        self.soft_boundary_status_pub = self.create_publisher(
            String, args.soft_boundary_status_topic, 10
        )
        # VLM camera keeps overwriting its latest frame after WP7. At WP8 we publish
        # exactly one trigger so the VLM side task snapshots the newest frame in background.
        self.vlm_trigger_pub = self.create_publisher(
            String, args.vlm_trigger_topic, 10
        )
        # V24.4 A/B test switch. In QR-disabled mode do not even create the QR
        # subscription or child process; this removes QR camera/decoder/retry load from
        # the machine while a deterministic test route supplies WP2..WP14.
        self.qr_result_sub = None
        if self.args.qr_enabled:
            # Optional direct result channel. The mission also parses qr_bringup stdout.
            self.qr_result_sub = self.create_subscription(
                String, args.qr_result_topic, self.qr_result_callback, 10
            )
        else:
            self.configure_fixed_test_route(self.args.qr_test_route)

        self.control_timer = self.create_timer(1.0 / args.control_hz, self.control_loop)
        self.log_timer = self.create_timer(args.log_period, self.log_status)
        if self.args.qr_enabled:
            self.start_qr_process()
        self.build_route_from_pose(self.state.next_anchor_index, "to_wp1")
        self.get_logger().info(
            "inertial nearest-route -> Nav2 MPPI start pose=(%.2f, %.2f, %.1f deg), cruise_speed=%.2f, anchors=%d, route_points=%d"
            % (
                self.state.x,
                self.state.y,
                math.degrees(self.state.yaw),
                args.cruise_speed,
                14,
                len(self.route),
            )
        )
        self.get_logger().info(
            "route semantics=V25_2_RACE_CONTINUITY: vx-integrated pose -> cone-hard/boundary-soft avoidance -> forward-only recovery guard -> SE2 adapter -> MPPI"
        )
        if self.args.qr_enabled:
            self.get_logger().info(
                "QR MODE=LIVE: qr_bringup + result topic + retry enabled; Start->WP1 cruises while decoding"
            )
        else:
            self.get_logger().warn(
                "QR MODE=DISABLED FOR A/B TEST: no QR launch/camera/decoder/retry/subscription; fixed route=%s"
                % self.route_direction.upper()
            )
        self.get_logger().info(
            "avoidance=V25_EARLY: 2.4m preview + dense-cone split + early long quintic ramp + 0.30m pre-cone full-offset hold; physical 30deg authority unchanged"
        )
        self.get_logger().info(
            "path_frame_adapter=%s: mission=vx_integrated, nav_frame=%s, nav_base=%s; TF x/y are used ONLY to place the rolling FollowPath, never for waypoint/progress decisions"
            % (
                "ON" if self.args.path_frame_adapter_enabled else "OFF",
                self.args.frame_id,
                self.args.nav_base_frame,
            )
        )
        self.get_logger().info(
            "soft_boundary=%s: topic=%s influence=%.2fm core=%.2fm peak_cost=%.0f/252 max_shift=%.2fm; finite/non-lethal, cone guards have priority"
            % (
                "ON" if self.args.soft_boundary_enabled else "OFF",
                self.args.soft_boundary_scan_topic,
                self.args.soft_boundary_influence_distance,
                self.args.soft_boundary_core_distance,
                self.args.soft_boundary_peak_cost,
                self.args.soft_boundary_max_shift,
            )
        )
        self.get_logger().info(
            "race_recovery=ON: behind_entry<=%.2fm -> forward Bezier rejoin, search<=%.2fm; stall vx<%.2f for %.2fs -> force refresh; escape arc only when no cone-safe rejoin exists"
            % (
                -self.args.recovery_behind_trigger,
                self.args.recovery_route_search_distance,
                self.args.race_stall_speed,
                self.args.race_stall_time,
            )
        )
        self.get_logger().info(
            "confirmed progress: dense_step=%.2fm window=%d (~%.2fm) match<=%.2fm max_advance=%d pts/cycle"
            % (
                self.args.dense_step,
                self.args.nearest_search_points,
                self.args.nearest_search_points * self.args.dense_step,
                self.args.progress_match_distance,
                self.args.max_route_advance_points,
            )
        )
        self.get_logger().info(
            "pursuit: search=%d pts (~%.2fm), local_path=%.2fm, direct_entry<=%.2fm, approach_bridge=%.2fm/%dpts; no region / no REJOIN / no waypoint gate"
            % (
                self.args.pursuit_search_points,
                self.args.pursuit_search_points * self.args.dense_step,
                self.args.local_path_length,
                self.args.max_path_entry_chord,
                self.args.approach_bridge_distance,
                self.args.approach_bridge_points,
            )
        )
        self.get_logger().info(
            "finish=SOFT_BRAKE: center=(0.30,0.20), slow<=%.2fm -> vmax %.2fm/s, stop<=%.2fm; timeout=%.2fs (%s)"
            % (
                self.args.finish_slow_radius,
                self.args.finish_slow_speed,
                self.args.finish_radius,
                self.args.finish_timeout,
                "disabled" if self.args.finish_timeout <= 0.0 else "optional fallback",
            )
        )
        self.get_logger().info(
            "WP1 backup=FORCED_ON direct_topic=%s: %.1fs at %.2fm/s, steer=%.1fdeg"
            % (
                self.args.backup_cmd_topic,
                self.args.backup_seconds,
                self.args.backup_speed,
                self.args.backup_steer_deg,
            )
        )


    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1.0e-9


    def force_follow_refresh(self) -> None:
        self.force_next_follow_goal = True
        self.follow_retry_after_s = -math.inf


    def odom_callback(self, msg: Odometry) -> None:
        msg_time = stamp_to_sec(msg, self)
        raw_yaw = yaw_from_odom(msg)
        if self.state.yaw_offset is None:
            self.state.yaw_offset = normalize_angle(self.args.initial_yaw - raw_yaw)
            self.state.yaw = self.args.initial_yaw
            self.state.last_odom_time = msg_time
            self.state.last_wall_time = self.now_sec()
            self.state.odom_seen = True
            self.get_logger().info(
                "odom locked: raw_yaw=%.1f deg, yaw_offset=%.1f deg"
                % (math.degrees(raw_yaw), math.degrees(self.state.yaw_offset))
            )
            return

        dt = msg_time - (self.state.last_odom_time or msg_time)
        self.state.last_odom_time = msg_time
        self.state.last_wall_time = self.now_sec()
        self.state.vx = msg.twist.twist.linear.x
        self.state.vyaw = msg.twist.twist.angular.z
        self.state.yaw = normalize_angle(raw_yaw + self.state.yaw_offset)
        if 0.0 < dt <= self.args.max_odom_dt:
            self.state.x += self.state.vx * math.cos(self.state.yaw) * dt
            self.state.y += self.state.vx * math.sin(self.state.yaw) * dt
        self.state.odom_seen = True


    def extrapolated_pose(self) -> Tuple[float, float, float]:
        if not self.args.pose_extrapolation or self.state.last_wall_time is None:
            return self.state.x, self.state.y, self.state.yaw
        dt = clamp(self.now_sec() - self.state.last_wall_time, 0.0, self.args.max_extrapolation_dt)
        yaw = normalize_angle(self.state.yaw + self.state.vyaw * dt)
        mid_yaw = normalize_angle(self.state.yaw + 0.5 * self.state.vyaw * dt)
        x = self.state.x + self.state.vx * math.cos(mid_yaw) * dt
        y = self.state.y + self.state.vx * math.sin(mid_yaw) * dt
        return x, y, yaw


    def control_loop(self) -> None:
        self.update_follow_state()
        # Live QR decoding runs in parallel with Start->WP1. In V24.4 QR-off test
        # mode this entire acquisition path is skipped, so no camera/decoder/retry load
        # is introduced while measuring controller and avoidance timing.
        if self.args.qr_enabled:
            self.maybe_retry_qr_process()
        if self.state.finished:
            self.publish_cmd(0.0, 0.0)
            return
        if not self.state.odom_seen or self.state.last_wall_time is None:
            self.publish_cmd(0.0, 0.0)
            return
        if self.now_sec() - self.state.last_wall_time > self.args.odom_timeout:
            self.get_logger().warn("odom timeout, stopping")
            self.publish_cmd(0.0, 0.0)
            return
        if self.handle_backup():
            return
        if self.maybe_activate_qr_route():
            return
        pose_x, pose_y, pose_yaw = self.extrapolated_pose()
        self.update_route_progress(pose_x, pose_y, pose_yaw)
        self._update_race_recovery_exit(pose_x, pose_y, pose_yaw)
        self._update_race_stall_watchdog(pose_x, pose_y, pose_yaw)
        if self.maybe_pass_anchor(pose_x, pose_y):
            # WP1 backup and WP14 stop change control mode. WP2 POST_BACKUP_JOIN may
            # rebuild the fixed main route and then deliberately falls through so MPPI
            # receives the new WP2->WP14 FollowPath immediately. WP7/VLM is non-blocking.
            if self.state.backup_until is not None or self.state.finished:
                return
        self.select_target(pose_x, pose_y, pose_yaw)
        self.maybe_send_follow_goal(pose_x, pose_y)



def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inertial confirmed-progress pursuit cruise feeding Nav2 MPPI FollowPath.")
    parser.add_argument("--odom-topic", default="/odom_combined")
    parser.add_argument("--cmd-topic", default="/cmd_vel_nav")
    parser.add_argument("--backup-cmd-topic", default="/cmd_vel", help="Final chassis Twist topic used only for the mandatory WP1 reverse maneuver.")
    parser.add_argument("--frame-id", default="odom_combined")
    parser.add_argument("--path-frame-adapter-enabled", type=argparse_bool, default=True, help="Re-anchor vx-integrated mission local paths to Nav2's current TF pose before FollowPath. Keep enabled when odom_combined absolute x/y are biased.")
    parser.add_argument("--nav-base-frame", default="base_footprint", help="Robot base frame used by Nav2 Controller Server for the rolling Path frame adapter.")
    parser.add_argument("--path-frame-adapter-log-period", type=float, default=1.0, help="Seconds between mission-vs-Nav2 frame adapter diagnostics.")
    parser.add_argument("--follow-action", default="/follow_path")
    parser.add_argument("--controller-id", default="InertialAvoidPath")
    parser.add_argument("--goal-checker-id", default="rolling_goal_checker")
    parser.add_argument("--path-topic", default="/inertial_rpp_mppi/local_path")
    parser.add_argument("--initial-x", type=float, default=0.5)
    parser.add_argument("--initial-y", type=float, default=0.2)
    parser.add_argument("--initial-yaw", type=float, default=0.0)
    parser.add_argument("--control-hz", type=float, default=50.0)
    parser.add_argument("--log-period", type=float, default=1.0)
    parser.add_argument("--cruise-speed", type=float, default=1.0)
    parser.add_argument("--min-forward-speed", type=float, default=0.45)
    parser.add_argument("--wheelbase", type=float, default=0.143)
    parser.add_argument("--max-steer-deg", type=float, default=30.0)
    parser.add_argument("--big-steer-deg", type=float, default=22.0)
    parser.add_argument("--big-steer-speed-gain", type=float, default=0.85)
    parser.add_argument("--max-cmd-yaw-rate", type=float, default=8.0)
    parser.add_argument("--cmd-angular-mode", choices=["yaw_rate", "steer_angle"], default="yaw_rate")
    parser.add_argument("--odom-timeout", type=float, default=0.25)
    parser.add_argument("--max-odom-dt", type=float, default=0.10)
    parser.add_argument("--pose-extrapolation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-extrapolation-dt", type=float, default=0.08)

    # Competition perception tasks. QR selects WP2..WP14; VLM is a non-blocking
    # one-shot side task launched after WP7 and has no navigation output.
    parser.add_argument("--qr-enabled", type=argparse_bool, default=True, help="Launch-friendly true/false switch. false disables QR launch, camera/decoder, retry and result subscription for A/B timing tests.")
    parser.add_argument("--qr-test-route", choices=["clockwise", "counterclockwise"], default="counterclockwise", help="Fixed WP2->WP14 route used only when --qr-enabled=false.")
    parser.add_argument("--qr-launch-file", default=os.path.expanduser("~/launch/qr_bringup.launch.py"))
    parser.add_argument("--qr-result-topic", default="/qr_result", help="Optional std_msgs/String QR result topic used only when QR is enabled; stdout parsing is also enabled in live mode.")
    parser.add_argument("--qr-retry-delay", type=float, default=0.75, help="Seconds before relaunching QR if a launch exits without a captured integer. Ignored when QR is disabled.")
    parser.add_argument("--vlm-launch-file", default=os.path.expanduser("~/launch/vlm_bringup.launch.py"))
    parser.add_argument("--vlm-trigger-topic", default="/vlm_capture_trigger", help="std_msgs/String one-shot capture trigger published when WP8 is route-passed.")

    # V17 pursuit-style tracking.  These are local matching windows, not regions.
    parser.add_argument("--dense-step", type=float, default=0.18)
    parser.add_argument("--route-pass-radius", type=float, default=0.22)
    parser.add_argument("--path-skip-margin", type=float, default=0.03)
    parser.add_argument("--nearest-search-points", type=int, default=8, help="Confirmed-progress matching window ahead of route_index.")
    parser.add_argument("--progress-match-distance", type=float, default=0.70, help="route_index may advance only while a future sample in the local ordered window is within this distance.")
    parser.add_argument("--max-route-advance-points", type=int, default=3, help="Maximum confirmed dense-route advance per 50 Hz cycle.")
    parser.add_argument("--behind-route-tolerance", type=float, default=0.08, help="Route-plane distance used by V25.2 sequential confirmed progress; no longer advances solely because a point is behind vehicle heading.")
    parser.add_argument("--progress-max-heading-error-deg", type=float, default=70.0, help="Maximum car-vs-local-route heading error for distance/route-plane based progress advancement on acute folds.")
    parser.add_argument("--pursuit-search-points", type=int, default=14, help="Independent ordered forward window used to choose the nearby point currently pursued; does not confirm route progress.")
    parser.add_argument("--target-forward-search-points", type=int, default=8, help="Look a few route samples past pursuit_index if the normal lookahead point is behind.")
    parser.add_argument("--target-min-forward", type=float, default=0.02, help="Minimum forward projection for a preferred lookahead target.")
    parser.add_argument("--path-entry-back-tolerance", type=float, default=0.05, help="Pursuit sample may lie only this far behind the car along its heading.")
    parser.add_argument("--max-path-entry-chord", type=float, default=0.80, help="Maximum direct current-pose to route-entry chord. Farther entries use a short interpolated approach instead.")
    parser.add_argument("--approach-bridge-distance", type=float, default=1.00, help="Length of the stateless straight pursuit approach when the selected route entry is farther than max_path_entry_chord.")
    parser.add_argument("--approach-bridge-points", type=int, default=5, help="Number of short segments in the far-entry approach path so MPPI never receives one metres-long first segment.")

    # V25.2 Race Continuity Recovery. These only activate when a route entry is behind or
    # an active normal-cruise FollowPath has stalled; normal forward cruise is unchanged.
    parser.add_argument("--recovery-behind-trigger", type=float, default=0.05, help="If the selected Path entry is farther than this behind the car along heading, never send it to forward-only MPPI.")
    parser.add_argument("--recovery-route-search-distance", type=float, default=2.60, help="Ordered route-arc distance searched for a forward rejoin candidate.")
    parser.add_argument("--recovery-min-forward", type=float, default=0.25, help="Minimum forward projection of a rejoin route sample in the vehicle frame.")
    parser.add_argument("--recovery-min-rejoin-distance", type=float, default=0.30)
    parser.add_argument("--recovery-max-rejoin-heading-error-deg", type=float, default=105.0)
    parser.add_argument("--recovery-path-step", type=float, default=0.055)
    parser.add_argument("--recovery-min-tangent", type=float, default=0.24)
    parser.add_argument("--recovery-max-tangent", type=float, default=0.72)
    parser.add_argument("--recovery-tangent-scale", type=float, default=0.46)
    parser.add_argument("--recovery-end-tangent-scale", type=float, default=0.38)
    parser.add_argument("--recovery-comfort-steer-deg", type=float, default=16.0)
    parser.add_argument("--recovery-emergency-steer-deg", type=float, default=22.0)
    parser.add_argument("--recovery-cone-extra-margin", type=float, default=0.02)
    parser.add_argument("--recovery-boundary-weight", type=float, default=0.28)
    parser.add_argument("--recovery-speed-limit", type=float, default=0.60)
    parser.add_argument("--recovery-emergency-speed-limit", type=float, default=0.48)
    parser.add_argument("--recovery-tight-speed-limit", type=float, default=0.38)
    parser.add_argument("--recovery-exit-distance", type=float, default=0.34)
    parser.add_argument("--race-stall-speed", type=float, default=0.08)
    parser.add_argument("--race-stall-arm-delay", type=float, default=0.20)
    parser.add_argument("--race-stall-time", type=float, default=0.35)
    parser.add_argument("--race-recovery-cooldown", type=float, default=0.30)
    parser.add_argument("--recovery-escape-length", type=float, default=0.70)
    parser.add_argument("--recovery-escape-max-steer-deg", type=float, default=22.0)
    parser.add_argument("--recovery-escape-speed-limit", type=float, default=0.34)
    parser.add_argument("--recovery-escape-boundary-weight", type=float, default=0.35)
    parser.add_argument("--recovery-escape-replan-distance", type=float, default=0.16)

    parser.add_argument("--finish-radius", type=float, default=0.20, help="WP14 stop radius in metres. Entering this radius cancels FollowPath and latches zero velocity.")
    parser.add_argument("--finish-slow-radius", type=float, default=0.40, help="WP14 soft-brake radius in metres. Must be larger than finish-radius.")
    parser.add_argument("--finish-slow-speed", type=float, default=0.20, help="Absolute Nav2 speed limit (m/s) inside finish-slow-radius until the stop radius is reached.")
    parser.add_argument("--speed-limit-topic", default="/speed_limit", help="nav2_msgs/SpeedLimit topic consumed by controller_server.")
    parser.add_argument("--finish-timeout", type=float, default=0.0, help="Optional elapsed-time force-stop fallback after WP13; <=0 disables it. Supplied launch keeps it disabled.")
    parser.add_argument("--base-lookahead-distance", type=float, default=0.45)
    parser.add_argument("--lookahead-time-gain", type=float, default=0.35)
    parser.add_argument("--min-lookahead-distance", type=float, default=0.45)
    parser.add_argument("--max-lookahead-distance", type=float, default=0.95)
    parser.add_argument("--bend-max-lookahead", type=float, default=0.70)
    parser.add_argument("--sharp-max-lookahead", type=float, default=0.55)
    parser.add_argument("--curvature-scan-points", type=int, default=8)
    parser.add_argument("--bend-yaw-delta", type=float, default=0.50)
    parser.add_argument("--sharp-yaw-delta", type=float, default=1.00)
    parser.add_argument("--bend-speed-gain", type=float, default=0.85)
    parser.add_argument("--sharp-speed-gain", type=float, default=0.70)
    parser.add_argument("--bend-angular-gain", type=float, default=1.10)
    parser.add_argument("--sharp-angular-gain", type=float, default=1.25)
    parser.add_argument("--sharp-pass-radius", type=float, default=0.35)
    parser.add_argument("--speed-preview-points", type=int, default=6)
    parser.add_argument("--behind-target-tolerance", type=float, default=0.10)
    parser.add_argument("--backup-seconds", type=float, default=2.2)
    parser.add_argument("--backup-speed", type=float, default=-0.55)
    parser.add_argument("--backup-steer-deg", type=float, default=-20.0)
    parser.add_argument(
        "--enable-wp1-backup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compatibility flag; WP1 backup remains mandatory in this competition build.",
    )
    # V24 local avoidance. These defaults preserve the cruise core and only modify
    # the Path when a confirmed cone actually blocks the nominal route corridor.
    parser.add_argument("--avoidance-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cone-scan-topic", default="/scan_cones_costmap")
    parser.add_argument("--avoidance-status-topic", default="/inertial_rpp_mppi/avoidance_status")

    # V24.8 finite soft-boundary cost. The scan is already board-filtered by
    # cone_board_scan_filter.py. It never enters ObstacleLayer / Collision Monitor.
    parser.add_argument("--soft-boundary-enabled", type=argparse_bool, default=True, help="Launch-friendly true/false switch for the finite V24.8 soft-boundary path penalty.")
    parser.add_argument("--soft-boundary-scan-topic", default="/scan_soft_boundary_observed")
    parser.add_argument("--soft-boundary-status-topic", default="/inertial_rpp_mppi/soft_boundary_status")
    parser.add_argument("--soft-boundary-influence-distance", type=float, default=0.30)
    parser.add_argument("--soft-boundary-core-distance", type=float, default=0.06)
    parser.add_argument("--soft-boundary-peak-cost", type=float, default=180.0)
    parser.add_argument("--soft-boundary-max-shift", type=float, default=0.15)
    parser.add_argument("--soft-boundary-start-ramp", type=float, default=0.24)
    parser.add_argument("--soft-boundary-path-step", type=float, default=0.05)
    parser.add_argument("--soft-boundary-timeout", type=float, default=0.40)
    parser.add_argument("--soft-boundary-max-range", type=float, default=2.60)
    parser.add_argument("--soft-boundary-point-spacing", type=float, default=0.035)
    parser.add_argument("--soft-boundary-cone-guard-margin", type=float, default=0.0)
    parser.add_argument("--soft-boundary-log-period", type=float, default=0.75)
    parser.add_argument("--avoid-lidar-x", type=float, default=-0.03)
    parser.add_argument("--avoid-lidar-y", type=float, default=0.01)
    parser.add_argument("--avoid-lidar-yaw-deg", type=float, default=0.0)
    parser.add_argument("--avoid-confirm-scans", type=int, default=2)
    parser.add_argument("--avoid-track-timeout", type=float, default=0.45)
    parser.add_argument("--avoid-horizon", type=float, default=2.40)
    parser.add_argument("--avoid-secondary-split-gap", type=float, default=0.075)
    parser.add_argument("--avoid-safety-margin", type=float, default=0.055)
    parser.add_argument("--avoid-max-offset", type=float, default=0.30)
    # V25.1: boundary is a finite candidate score, never a hard veto. With peak_cost=180,
    # weight=0.32 contributes at most ~0.23 m equivalent offset cost at the boundary core.
    parser.add_argument("--avoid-boundary-penalty-weight", type=float, default=0.32)
    parser.add_argument("--avoid-boundary-sample-step", type=float, default=0.12)
    parser.add_argument("--avoid-boundary-switch-bonus", type=float, default=0.06)
    parser.add_argument("--avoid-boundary-switch-min-ahead", type=float, default=0.55)
    # V24.3 avoidance geometry / stability. These limit the *reference curve*, not the
    # vehicle's physical steering authority, so normal race corners still keep 30 deg.
    parser.add_argument("--avoid-comfort-steer-deg", type=float, default=16.0)
    parser.add_argument("--avoid-emergency-steer-deg", type=float, default=22.0)
    parser.add_argument("--avoid-min-ramp-distance", type=float, default=0.60)
    parser.add_argument("--avoid-pre-cone-hold", type=float, default=0.30)
    parser.add_argument("--avoid-comfort-ramp-scale", type=float, default=1.45)
    parser.add_argument("--avoid-use-available-fraction", type=float, default=0.85)
    parser.add_argument("--avoid-min-return-distance", type=float, default=0.72)
    parser.add_argument("--avoid-return-scale", type=float, default=1.10)
    parser.add_argument("--avoid-path-step", type=float, default=0.06)
    parser.add_argument("--avoid-speed-limit", type=float, default=0.80)
    parser.add_argument("--avoid-emergency-speed-limit", type=float, default=0.65)
    parser.add_argument("--avoid-critical-speed-limit", type=float, default=0.55)

    # V24.5 post-backup WP2 merge. This temporary route contains WP2 only; after the
    # physical join gate is satisfied the official fixed WP2->WP14 route is installed.
    parser.add_argument("--post-backup-join-radius", type=float, default=0.35)
    parser.add_argument("--post-backup-join-gate-half-width", type=float, default=0.32)
    parser.add_argument("--post-backup-join-gate-forward", type=float, default=0.35)
    parser.add_argument("--post-backup-join-path-step", type=float, default=0.08)
    parser.add_argument("--post-backup-join-speed-limit", type=float, default=0.65)
    parser.add_argument("--post-backup-join-min-tangent", type=float, default=0.22)
    parser.add_argument("--post-backup-join-max-tangent", type=float, default=0.65)
    parser.add_argument("--post-backup-join-start-tangent-scale", type=float, default=0.42)
    parser.add_argument("--post-backup-join-end-tangent-scale", type=float, default=0.32)
    parser.add_argument("--post-backup-join-max-heading-error-deg", type=float, default=55.0)

    parser.add_argument("--local-path-length", type=float, default=2.40)
    parser.add_argument("--min-local-path-poses", type=int, default=5)
    parser.add_argument("--follow-goal-period", type=float, default=0.35, help="Minimum interval between FollowPath refreshes; MPPI itself still runs at controller_frequency.")
    parser.add_argument("--follow-refresh-distance", type=float, default=0.10, help="While a FollowPath goal is active, rebuild it only after this much chassis translation. Pure yaw motion does not refresh the path.")
    parser.add_argument("--shutdown-on-finish", action="store_true")
    return parser


def main() -> None:
    rclpy.init()
    args = build_arg_parser().parse_args()
    node = DenseRppCruise(args)

    stop_requested = {"value": False}

    def handle_signal(_signum, _frame) -> None:
        stop_requested["value"] = True
        node.get_logger().info("signal received, stopping")
        node.publish_cmd(0.0, 0.0)
        node.stop_child_launches()
        rclpy.shutdown()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok() and not stop_requested["value"]:
            node.publish_cmd(0.0, 0.0)
        node.stop_child_launches()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
