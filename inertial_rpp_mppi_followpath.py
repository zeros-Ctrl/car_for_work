#!/usr/bin/env python3

import argparse
import math
import os
import re
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass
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
from tf2_ros import Buffer, TransformListener
from std_msgs.msg import String

from local_avoidance import AvoidanceConfig, LocalAvoidancePlanner
from soft_boundary import SoftBoundaryConfig, SoftBoundaryPathShaper


def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def argparse_bool(value) -> bool:
    """Parse launch-friendly true/false strings without relying on flag-only argparse actions."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "enable", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disable", "disabled"}:
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {value!r}")


def yaw_from_odom(msg: Odometry) -> float:
    q = msg.pose.pose.orientation
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def quaternion_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    half = 0.5 * yaw
    return 0.0, 0.0, math.sin(half), math.cos(half)


def stamp_to_sec(msg: Odometry, node: Node) -> float:
    stamp = msg.header.stamp
    if stamp.sec == 0 and stamp.nanosec == 0:
        return node.get_clock().now().nanoseconds * 1.0e-9
    return float(stamp.sec) + float(stamp.nanosec) * 1.0e-9


@dataclass(frozen=True)
class Anchor:
    name: str
    x: float
    y: float
    arrive_radius: float = 0.25


@dataclass
class RoutePoint:
    x: float
    y: float
    yaw: float = 0.0
    anchor_index: Optional[int] = None
    hint: str = "straight"
    pass_radius: float = 0.40
    speed_gain: float = 1.0
    angular_gain: float = 1.0


@dataclass
class CruiseState:
    x: float
    y: float
    yaw: float
    vx: float = 0.0
    vyaw: float = 0.0
    odom_seen: bool = False
    last_odom_time: Optional[float] = None
    last_wall_time: Optional[float] = None
    yaw_offset: Optional[float] = None
    next_anchor_index: int = 0
    backup_until: Optional[float] = None
    backup_done: bool = False
    finished: bool = False


WP1 = Anchor("wp1", 4.50, 1.30)

# Even QR value -> counterclockwise.  This is the route used by V19, with the
# competition finish updated to WP14=(0.30, 0.20).
COUNTERCLOCKWISE_TAIL: List[Anchor] = [
    Anchor("wp2", 2.60, 1.70),
    Anchor("wp3", 2.50, 2.10),
    Anchor("wp4", 2.70, 3.00),
    Anchor("wp5", 3.20, 3.20),
    Anchor("wp6", 4.30, 3.50, arrive_radius=0.22),
    Anchor("wp7", 4.00, 4.30, arrive_radius=0.22),
    Anchor("wp8", 1.20, 4.30),
    Anchor("wp9", 0.70, 3.40),
    Anchor("wp10", 1.00, 3.30),
    Anchor("wp11", 2.30, 2.80),
    Anchor("wp12", 2.50, 2.00),
    Anchor("wp13", 1.00, 1.00),
    Anchor("finish", 0.30, 0.20, arrive_radius=0.20),
]

# Odd QR value -> clockwise.  WP2..WP14 are exactly the competition points
# supplied for the clockwise lap.
CLOCKWISE_TAIL: List[Anchor] = [
    Anchor("wp2", 2.60, 1.70),
    Anchor("wp3", 2.50, 2.10),
    Anchor("wp4", 2.30, 2.80),
    Anchor("wp5", 1.00, 3.30),
    Anchor("wp6", 0.70, 3.40),
    Anchor("wp7", 1.20, 4.30),
    Anchor("wp8", 4.00, 4.30),
    Anchor("wp9", 4.30, 3.50),
    Anchor("wp10", 3.20, 3.20),
    Anchor("wp11", 2.70, 3.00),
    Anchor("wp12", 2.50, 2.30),
    Anchor("wp13", 1.00, 1.00),
    Anchor("finish", 0.30, 0.20, arrive_radius=0.20),
]

VLM_WP_INDEX = 6   # zero-based global index: WP7; start camera/VLM side task
VLM_TRIGGER_WP_INDEX = 7  # zero-based global index: WP8; capture latest frame once


def dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def crossed_waypoint_plane(
    pose: Tuple[float, float],
    previous: Tuple[float, float],
    anchor: Tuple[float, float],
    lateral_limit_m: float,
) -> bool:
    segment_x = anchor[0] - previous[0]
    segment_y = anchor[1] - previous[1]
    segment_length = math.hypot(segment_x, segment_y)
    if segment_length <= 1.0e-6:
        return False
    relative_x = pose[0] - anchor[0]
    relative_y = pose[1] - anchor[1]
    along_track = (
        relative_x * segment_x + relative_y * segment_y
    ) / segment_length
    lateral = abs(
        relative_x * segment_y - relative_y * segment_x
    ) / segment_length
    return along_track >= 0.0 and lateral <= lateral_limit_m


def point_to_segment_distance(
    point: Tuple[float, float],
    start: Tuple[float, float],
    end: Tuple[float, float],
) -> float:
    segment_x = end[0] - start[0]
    segment_y = end[1] - start[1]
    length_squared = segment_x * segment_x + segment_y * segment_y
    if length_squared <= 1.0e-12:
        return dist(point, start)
    projection = clamp(
        (
            (point[0] - start[0]) * segment_x
            + (point[1] - start[1]) * segment_y
        )
        / length_squared,
        0.0,
        1.0,
    )
    closest = (
        start[0] + projection * segment_x,
        start[1] + projection * segment_y,
    )
    return dist(point, closest)


def distance_to_route(point: Tuple[float, float], route: List[RoutePoint]) -> float:
    if not route:
        return math.inf
    if len(route) == 1:
        return dist(point, (route[0].x, route[0].y))
    return min(
        point_to_segment_distance(
            point,
            (route[index].x, route[index].y),
            (route[index + 1].x, route[index + 1].y),
        )
        for index in range(len(route) - 1)
    )


def catmull_rom(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    t: float,
) -> Tuple[float, float]:
    t2 = t * t
    t3 = t2 * t
    return (
        0.5
        * (
            2.0 * p1[0]
            + (-p0[0] + p2[0]) * t
            + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
            + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
        ),
        0.5
        * (
            2.0 * p1[1]
            + (-p0[1] + p2[1]) * t
            + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
            + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
        ),
    )


def clamp_to_segment_bounds(
    xy: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    margin_m: float,
) -> Tuple[float, float]:
    min_x = min(p1[0], p2[0]) - margin_m
    max_x = max(p1[0], p2[0]) + margin_m
    min_y = min(p1[1], p2[1]) - margin_m
    max_y = max(p1[1], p2[1]) + margin_m
    return clamp(xy[0], min_x, max_x), clamp(xy[1], min_y, max_y)


def sample_catmull(
    points: List[Tuple[float, float]],
    step_m: float,
    overshoot_guard_m: float = 0.02,
) -> List[Tuple[float, float]]:
    if len(points) <= 1:
        return points[:]
    dense = [points[0]]
    for i in range(len(points) - 1):
        p0 = points[max(i - 1, 0)]
        p1 = points[i]
        p2 = points[i + 1]
        p3 = points[min(i + 2, len(points) - 1)]
        samples = max(2, int(math.ceil(dist(p1, p2) / step_m)))
        for j in range(1, samples + 1):
            xy = clamp_to_segment_bounds(
                catmull_rom(p0, p1, p2, p3, j / samples),
                p1,
                p2,
                overshoot_guard_m,
            )
            if dist(dense[-1], xy) >= 0.04:
                dense.append(xy)
    return dense


class DenseRppCruise(Node):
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

    def configure_fixed_test_route(self, direction: str) -> None:
        """Select a deterministic WP2->WP14 route without starting any QR resources."""
        direction = str(direction).strip().lower()
        if direction == "clockwise":
            self.route_direction = "clockwise"
            tail = CLOCKWISE_TAIL
            # Synthetic parity marker is used only by legacy status formatting.
            self.qr_value = 1
        elif direction == "counterclockwise":
            self.route_direction = "counterclockwise"
            tail = COUNTERCLOCKWISE_TAIL
            self.qr_value = 2
        else:
            raise ValueError(
                "qr_test_route must be 'clockwise' or 'counterclockwise' when qr_enabled=false"
            )
        self.route_source = "fixed_test"
        self.anchors = [WP1] + list(tail)

    def _launch_process(self, label: str, launch_file: str) -> subprocess.Popen:
        path = os.path.expanduser(launch_file)
        cmd = ["ros2", "launch", path]
        self.get_logger().info("starting %s: %s" % (label, " ".join(cmd)))
        return subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )

    def start_qr_process(self) -> None:
        """Start/restart QR launch while the route value is still unknown.

        A QR launch exiting without a parsed integer is not a permanent mission
        failure.  V22 may relaunch it after qr_retry_delay until a valid odd/even
        value is captured.  If a previous QR process is still alive, do nothing.
        """
        if not self.args.qr_enabled:
            return
        if self.qr_value is not None:
            return
        with self.qr_lock:
            proc = self.qr_process
            if proc is not None and proc.poll() is None:
                return
            now = self.now_sec()
            if now - self.last_qr_start_s < max(0.0, self.args.qr_retry_delay):
                return
            self.qr_attempt += 1
            attempt = self.qr_attempt
            self.last_qr_start_s = now
            self.qr_process_done = False
            self.qr_exit_code = None
            try:
                proc = self._launch_process("QR", self.args.qr_launch_file)
            except Exception as error:
                self.get_logger().error(f"failed to start QR launch attempt={attempt}: {error}")
                self.qr_process = None
                self.qr_process_done = True
                self.qr_exit_code = -1
                return
            self.qr_process = proc
        self.get_logger().info(f"QR launch attempt={attempt} started")
        threading.Thread(
            target=self._watch_qr_process,
            args=(proc, attempt),
            name=f"qr_launch_watch_{attempt}",
            daemon=True,
        ).start()

    def maybe_retry_qr_process(self) -> None:
        """Keep QR acquisition alive until a route value is actually known."""
        if not self.args.qr_enabled:
            return
        if self.qr_value is not None:
            return
        proc = self.qr_process
        if proc is not None and proc.poll() is None:
            return
        # start_qr_process() itself applies the retry cooldown.
        self.start_qr_process()

    def _watch_qr_process(self, proc: subprocess.Popen, attempt: int) -> None:
        try:
            if proc.stdout is not None:
                for raw in proc.stdout:
                    # Preserve child launch output on the competition terminal.
                    sys.stdout.write("[QR] " + raw)
                    sys.stdout.flush()
                    value = self.parse_qr_value(raw)
                    if value is not None:
                        self.accept_qr_value(value, source=f"stdout/attempt{attempt}")
            code = proc.wait()
        except Exception as error:
            self.get_logger().error(f"QR launch watcher failed attempt={attempt}: {error}")
            code = -1
        with self.qr_lock:
            # Ignore stale watcher completion if a newer attempt is already active.
            if self.qr_process is proc:
                self.qr_exit_code = code
                self.qr_process_done = True
        if self.qr_value is None:
            self.get_logger().warn(
                f"QR launch attempt={attempt} exited code={code} without captured route value; will retry"
            )
        else:
            self.get_logger().info(
                f"QR launch attempt={attempt} exited code={code}; route value={self.qr_value} already captured"
            )

    @staticmethod
    def parse_qr_value(text: str) -> Optional[int]:
        """Extract the competition integer from real qr_bringup output.

        Important: ROS launch prefixes contain PIDs, timestamps and camera sizes, so
        never take the first arbitrary integer.  Prefer explicit result phrases from
        qr_wechat_once / voice_broadcast, then use a guarded keyword fallback.
        """
        # Strip common ANSI colour/control sequences before regex matching.
        line = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", text).strip()
        if not line:
            return None

        # Exact integer output is the cleanest possible contract.
        if re.fullmatch(r"[+-]?\d+", line):
            try:
                return int(line)
            except ValueError:
                return None

        # V22: explicit patterns observed on the competition robot, e.g.
        #   QR 解码成功 (crop+clahe): 6666
        #   qr msg: 6666
        #   speaking: 6666,逆时针
        explicit_patterns = (
            r"(?:\bQR\s*)?解码成功.*?[:：]\s*([+-]?\d+)\b",
            r"(?:\bQR\s*)?(?:解码结果|识别结果|识别到|二维码(?:结果|内容)?)"
            r".*?[:：=]\s*([+-]?\d+)\b",
            r"\bqr\s*(?:result|msg|value)\s*[:：=]\s*([+-]?\d+)\b",
            r"\bdecoded(?:\s+(?:qr|result|value))?.*?[:：=]\s*([+-]?\d+)\b",
            r"\bspeaking\s*[:：]\s*([+-]?\d+)\s*[,，]",
        )
        for pattern in explicit_patterns:
            m = re.search(pattern, line, flags=re.IGNORECASE)
            if m is not None:
                try:
                    return int(m.group(1))
                except ValueError:
                    pass

        # Guarded fallback for minor wording changes.  Only result-like lines are
        # eligible, and the final standalone integer is used so ROS prefix timestamps
        # and process IDs cannot become the route value.
        low = line.lower()
        keywords = (
            "qr result", "qr_result", "qr msg", "qr value", "qrcode", "decoded",
            "decode result", "二维码", "解码结果", "解码成功", "识别结果", "识别到",
            "结果", "内容",
        )
        if not any(k in low for k in keywords):
            return None
        nums = re.findall(r"(?<![\d.])([+-]?\d+)(?![\d.])", line)
        if not nums:
            return None
        try:
            return int(nums[-1])
        except ValueError:
            return None

    def qr_result_callback(self, msg: String) -> None:
        if not self.args.qr_enabled:
            return
        value = self.parse_qr_value(msg.data)
        if value is None:
            # Topic payloads are commonly just e.g. "3" but may contain prose.
            m = re.search(r"[+-]?\d+", msg.data)
            if m is not None:
                try:
                    value = int(m.group(0))
                except ValueError:
                    value = None
        if value is not None:
            self.accept_qr_value(value, source=self.args.qr_result_topic)

    def accept_qr_value(self, value: int, source: str) -> None:
        with self.qr_lock:
            if self.qr_value is not None:
                return
            self.qr_value = int(value)
            self.route_source = "qr_live"
            if self.qr_value % 2:
                self.route_direction = "clockwise"
                tail = CLOCKWISE_TAIL
            else:
                self.route_direction = "counterclockwise"
                tail = COUNTERCLOCKWISE_TAIL
            self.anchors = [WP1] + list(tail)
        self.get_logger().info(
            "QR ROUTE selected: value=%d (%s) -> %s, WP2=(%.2f,%.2f), WP7=(%.2f,%.2f), WP14=(%.2f,%.2f)"
            % (
                self.qr_value, source, self.route_direction.upper(),
                self.anchors[1].x, self.anchors[1].y,
                self.anchors[VLM_WP_INDEX].x, self.anchors[VLM_WP_INDEX].y,
                self.anchors[-1].x, self.anchors[-1].y,
            )
        )

    def start_vlm_process(self) -> None:
        """Launch VLM exactly once as a non-blocking side task.

        This function must never cancel FollowPath, publish a stop, wait for VLM,
        alter anchors, route_index/pursuit_index, or rebuild the route.  QR chooses
        the race direction; VLM has no navigation output.
        """
        if self.vlm_started:
            return
        self.vlm_started = True
        self.vlm_process_done = False
        try:
            self.vlm_process = self._launch_process("VLM", self.args.vlm_launch_file)
        except Exception as error:
            self.get_logger().error(f"failed to start VLM launch: {error}")
            self.vlm_process_done = True
            self.vlm_exit_code = -1
            return
        self.get_logger().info(
            "VLM started after WP7 as NON-BLOCKING side task; navigation continues unchanged"
        )
        threading.Thread(
            target=self._watch_vlm_process,
            name="vlm_launch_watch",
            daemon=True,
        ).start()

    def publish_vlm_capture_trigger(self, reason: str = "wp8") -> None:
        """Publish exactly one non-blocking request to snapshot the latest VLM frame."""
        if self.vlm_capture_triggered:
            return
        self.vlm_capture_triggered = True
        msg = String()
        msg.data = str(reason)
        self.vlm_trigger_pub.publish(msg)
        self.get_logger().info(
            "[VLM] capture trigger published: topic=%s reason=%s; navigation continues"
            % (self.args.vlm_trigger_topic, msg.data)
        )

    def _watch_vlm_process(self) -> None:
        proc = self.vlm_process
        if proc is None:
            return
        try:
            if proc.stdout is not None:
                for raw in proc.stdout:
                    sys.stdout.write("[VLM] " + raw)
                    sys.stdout.flush()
            code = proc.wait()
        except Exception as error:
            self.get_logger().error(f"VLM launch watcher failed: {error}")
            code = -1
        self.vlm_exit_code = code
        self.vlm_process_done = True
        self.get_logger().info(
            f"VLM launch exited code={code}; no navigation action is tied to this exit"
        )

    def maybe_activate_qr_route(self) -> bool:
        if not self.state.backup_done or not self.waiting_for_qr_route:
            return False
        if self.route_direction is None:
            # WP2 differs by QR parity, so we cannot safely choose a path yet. This is
            # only a temporary hold: keep/restart QR acquisition and resume immediately
            # when accept_qr_value() receives any valid integer.
            self.publish_cmd(0.0, 0.0)
            self.maybe_retry_qr_process()
            now = self.now_sec()
            if now - self.last_qr_wait_log_s >= 1.0:
                state = "running"
                proc = self.qr_process
                if proc is None or proc.poll() is not None:
                    state = "retry_pending"
                self.get_logger().warn(
                    "WP1 waiting TEMPORARILY for QR route result; qr_state=%s attempt=%d. "
                    "A valid integer will immediately activate WP2->WP14."
                    % (state, self.qr_attempt)
                )
                self.last_qr_wait_log_s = now
            return True
        self.waiting_for_qr_route = False
        self.state.next_anchor_index = 1
        if self.route_source == "fixed_test":
            self.get_logger().warn(
                "FIXED TEST route ready after WP1 backup: %s; enter POST_BACKUP_JOIN to WP2 (QR resources disabled)"
                % self.route_direction.upper()
            )
        else:
            self.get_logger().info(
                "QR route ready after WP1 backup: value=%d -> %s; enter POST_BACKUP_JOIN to WP2"
                % (self.qr_value, self.route_direction.upper())
            )
        self.build_post_backup_join_route()
        self.force_follow_refresh()
        return True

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

    def cone_scan_callback(self, msg: LaserScan) -> None:
        """Update cone tracks and the route-anchored avoidance intention.

        A material intention change forces exactly one early FollowPath refresh.  Stable
        avoidance keeps the normal 0.35 s / translation-gated refresh behavior, so the
        reference does not wag at lidar rate.
        """
        if not self.args.avoidance_enabled:
            return
        if not self.state.odom_seen or self.state.last_wall_time is None:
            return

        now = self.now_sec()
        pose = self.extrapolated_pose()
        self.avoidance.update_scan(msg, pose, now)
        changed = self.avoidance.update_decision(self.route_index, pose, now)

        status = self.avoidance.status(self.route_index, pose)
        status_msg = String()
        status_msg.data = status
        self.avoid_status_pub.publish(status_msg)

        # Avoidance speed limiting is orthogonal to steering: MPPI still owns steering,
        # but a gentler reference curve is executed at <=0.80 m/s (or slower for a late
        # emergency detection). WP14 braking is arbitrated independently and always wins.
        if self.avoidance.active and self.avoidance.recommended_speed_limit > 0.0:
            self.set_avoid_speed_limit(self.avoidance.recommended_speed_limit)
        else:
            self.clear_avoid_speed_limit()

        if changed:
            # Do not interfere with the direct WP1 reverse or final stop.  Otherwise a
            # newly confirmed obstacle may update the local Path immediately instead of
            # waiting for the normal FollowPath refresh period.
            if (
                self.state.backup_until is None
                and not self.state.finished
                and not self.waiting_for_qr_route
            ):
                self.force_follow_refresh()
            if now - self.last_avoid_log_s >= 0.10:
                self.get_logger().info("[AVOID_V24_3] " + status)
                self.last_avoid_log_s = now

    def boundary_scan_callback(self, msg: LaserScan) -> None:
        """Update finite boundary observations and re-score an active cone event.

        V25.1 does NOT rewrite FollowPath at lidar rate. A fresh boundary scan only asks
        the existing cone planner to re-score its candidates; FollowPath is forced early
        only when that produces a material side/offset/geometry change. This connects
        boundary cost to cruise avoidance without reintroducing steering hunting.
        """
        if not self.args.soft_boundary_enabled:
            return
        if not self.state.odom_seen or self.state.last_wall_time is None:
            return
        now = self.now_sec()
        pose = self.extrapolated_pose()
        self.soft_boundary.update_scan(msg, pose, now)

        if not self.args.avoidance_enabled or not self.avoidance.tracks:
            return
        changed = self.avoidance.update_decision(self.route_index, pose, now)
        if self.avoidance.active and self.avoidance.recommended_speed_limit > 0.0:
            self.set_avoid_speed_limit(self.avoidance.recommended_speed_limit)
        else:
            self.clear_avoid_speed_limit()
        if changed:
            if (
                self.state.backup_until is None
                and not self.state.finished
                and not self.waiting_for_qr_route
            ):
                self.force_follow_refresh()
            status = self.avoidance.status(self.route_index, pose)
            if now - self.last_avoid_log_s >= 0.10:
                self.get_logger().info("[AVOID_V25_1_BOUNDARY] " + status)
                self.last_avoid_log_s = now

    def _confirmed_cone_guards(self, now: float) -> List[Tuple[float, float, float]]:
        """Return confirmed cone centres with the same centre-clearance used by V24.3."""
        guards: List[Tuple[float, float, float]] = []
        cfg = self.avoidance.cfg
        for track in self.avoidance.tracks:
            if track.hits < cfg.confirm_scans:
                continue
            if now - track.last_seen_s > cfg.track_timeout:
                continue
            radius = clamp(
                0.5 * track.span + cfg.cone_radius_padding,
                cfg.cone_radius_min,
                cfg.cone_radius_max,
            )
            required = cfg.vehicle_half_width + radius + cfg.safety_margin
            guards.append((track.x, track.y, required))
        return guards

    def extrapolated_pose(self) -> Tuple[float, float, float]:
        if not self.args.pose_extrapolation or self.state.last_wall_time is None:
            return self.state.x, self.state.y, self.state.yaw
        dt = clamp(self.now_sec() - self.state.last_wall_time, 0.0, self.args.max_extrapolation_dt)
        yaw = normalize_angle(self.state.yaw + self.state.vyaw * dt)
        mid_yaw = normalize_angle(self.state.yaw + 0.5 * self.state.vyaw * dt)
        x = self.state.x + self.state.vx * math.cos(mid_yaw) * dt
        y = self.state.y + self.state.vx * math.sin(mid_yaw) * dt
        return x, y, yaw

    @staticmethod
    def _cubic_bezier(
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        p3: Tuple[float, float],
        t: float,
    ) -> Tuple[float, float]:
        u = 1.0 - t
        b0 = u * u * u
        b1 = 3.0 * u * u * t
        b2 = 3.0 * u * t * t
        b3 = t * t * t
        return (
            b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
            b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
        )

    def build_post_backup_join_route(self) -> None:
        """Build a temporary current-pose -> WP2 merge path after the mandatory reverse.

        WP3 is used only to choose the desired tangent *at* WP2; WP3 itself is not placed
        in this temporary route. Therefore soft confirmed-progress logic cannot skip WP2
        and begin pursuing WP3 when the reverse maneuver finishes off its ideal pose.
        """
        if len(self.anchors) < 3:
            self.get_logger().error("POST_BACKUP_JOIN cannot start: WP2/WP3 route is unavailable")
            self.route = []
            self.anchor_route_index = {}
            self.avoidance.set_route([])
            return

        start = (self.state.x, self.state.y)
        wp2 = self.anchors[1]
        wp3 = self.anchors[2]
        goal = (wp2.x, wp2.y)
        distance = max(0.05, dist(start, goal))
        direct_heading = math.atan2(goal[1] - start[1], goal[0] - start[0])

        # Preserve the measured post-backup heading, but prevent a badly displaced reverse
        # pose from making the rejoin Bezier initially curl away from WP2.
        start_error = normalize_angle(self.state.yaw - direct_heading)
        max_start_error = math.radians(self.args.post_backup_join_max_heading_error_deg)
        start_heading = normalize_angle(
            direct_heading + clamp(start_error, -max_start_error, max_start_error)
        )
        # The temporary join is intentionally a smooth *direct* merge toward WP2.
        # WP3 is withheld from pursuit until the physical WP2 gate is satisfied; once
        # the fixed main route is installed, MPPI naturally turns from WP2 toward WP3.
        end_heading = direct_heading

        lead_start = clamp(
            distance * self.args.post_backup_join_start_tangent_scale,
            self.args.post_backup_join_min_tangent,
            self.args.post_backup_join_max_tangent,
        )
        lead_end = clamp(
            distance * self.args.post_backup_join_end_tangent_scale,
            self.args.post_backup_join_min_tangent,
            self.args.post_backup_join_max_tangent,
        )
        p0 = start
        p1 = (
            start[0] + lead_start * math.cos(start_heading),
            start[1] + lead_start * math.sin(start_heading),
        )
        p3 = goal
        p2 = (
            goal[0] - lead_end * math.cos(end_heading),
            goal[1] - lead_end * math.sin(end_heading),
        )

        # Sample by estimated control-polygon length so the temporary MPPI reference is
        # dense enough even when the reverse pose is far from its expected location.
        polygon_length = dist(p0, p1) + dist(p1, p2) + dist(p2, p3)
        samples = max(
            6,
            int(math.ceil(polygon_length / max(0.04, self.args.post_backup_join_path_step))),
        )
        dense_xy: List[Tuple[float, float]] = [p0]
        for i in range(1, samples + 1):
            xy = self._cubic_bezier(p0, p1, p2, p3, i / samples)
            if dist(dense_xy[-1], xy) >= 0.025 or i == samples:
                dense_xy.append(xy)
        if dist(dense_xy[-1], goal) > 1.0e-6:
            dense_xy.append(goal)

        self.route_start = start
        self.route = [
            RoutePoint(x, y, pass_radius=self.args.route_pass_radius)
            for x, y in dense_xy
        ]
        self.attach_yaw()
        if self.route:
            self.route[-1].yaw = end_heading
            self.route[-1].anchor_index = 1
            self.route[-1].pass_radius = min(
                self.route[-1].pass_radius,
                self.args.post_backup_join_radius,
            )
        self.anchor_route_index = {1: max(0, len(self.route) - 1)}
        self.annotate_route()
        self.route_index = 0
        self.pursuit_index = 0
        self.last_path_entry_index = 0
        self.last_nearest_distance = 0.0
        self.last_pursuit_distance = 0.0
        self.last_progress_confirmed = True
        self.last_stage = "post_backup_join"
        self.post_backup_join_active = True
        self.post_backup_join_started_s = self.now_sec()
        self.join_speed_limit_request = max(0.0, float(self.args.post_backup_join_speed_limit)) or None
        self._refresh_nav_speed_limit()
        self.avoidance.set_route([(p.x, p.y, p.yaw) for p in self.route])
        self.get_logger().warn(
            "POST_BACKUP_JOIN built: actual=(%.2f,%.2f,%.1fdeg) -> WP2=(%.2f,%.2f), "
            "poses=%d, join_radius=%.2fm gate_half_width=%.2fm; WP3 is NOT in this temporary route"
            % (
                start[0], start[1], math.degrees(self.state.yaw),
                wp2.x, wp2.y, len(self.route),
                self.args.post_backup_join_radius,
                self.args.post_backup_join_gate_half_width,
            )
        )

    def _wp2_join_gate_satisfied(self, pose_x: float, pose_y: float) -> Tuple[bool, str, float, float]:
        """Return a physical WP2 merge decision independent of route_index soft progress."""
        wp2 = self.anchors[1]
        wp3 = self.anchors[2]
        dx = pose_x - wp2.x
        dy = pose_y - wp2.y
        radial = math.hypot(dx, dy)
        if radial <= self.args.post_backup_join_radius:
            return True, "radius", radial, 0.0

        vx = wp3.x - wp2.x
        vy = wp3.y - wp2.y
        length = max(math.hypot(vx, vy), 1.0e-6)
        tx = vx / length
        ty = vy / length
        along = dx * tx + dy * ty
        lateral = -ty * dx + tx * dy
        crossed_gate = (
            along >= 0.0
            and along <= self.args.post_backup_join_gate_forward
            and abs(lateral) <= self.args.post_backup_join_gate_half_width
        )
        return crossed_gate, "cross_section" if crossed_gate else "not_joined", radial, lateral

    def build_fixed_main_route(self) -> None:
        """Build the official WP2->WP14 dense route independent of the reverse endpoint."""
        if len(self.anchors) < 3:
            self.route = []
            self.anchor_route_index = {}
            self.avoidance.set_route([])
            return

        anchors = self.anchors[1:]
        control_points = [(anchor.x, anchor.y) for anchor in anchors]
        dense_xy = sample_catmull(control_points, self.args.dense_step)
        self.route_start = (self.anchors[1].x, self.anchors[1].y)
        self.route = [
            RoutePoint(x, y, pass_radius=self.args.route_pass_radius)
            for x, y in dense_xy
        ]
        self.attach_yaw()
        self.anchor_route_index = {}
        for local_index, anchor in enumerate(anchors):
            global_index = 1 + local_index
            nearest = min(
                range(len(self.route)),
                key=lambda i: dist((self.route[i].x, self.route[i].y), (anchor.x, anchor.y)),
            )
            self.route[nearest].anchor_index = global_index
            self.route[nearest].pass_radius = anchor.arrive_radius
            self.anchor_route_index[global_index] = nearest
        self.annotate_route()
        self.route_index = 0
        self.pursuit_index = 0
        self.last_path_entry_index = 0
        self.last_nearest_distance = 0.0
        self.last_pursuit_distance = 0.0
        self.last_progress_confirmed = True
        self.last_stage = "main_cruise_fixed_wp2_wp14"
        self.post_backup_join_active = False
        self.join_speed_limit_request = None
        self._refresh_nav_speed_limit()
        self.avoidance.set_route([(p.x, p.y, p.yaw) for p in self.route])
        self.get_logger().info(
            "FIXED MAIN ROUTE built: WP2->WP14, points=%d; reverse endpoint no longer changes race-route geometry"
            % len(self.route)
        )

    def build_route_from_pose(self, next_anchor_index: int, stage: str) -> None:
        start = (self.state.x, self.state.y)
        self.route_start = start
        if next_anchor_index >= len(self.anchors):
            self.route = []
            self.anchor_route_index = {}
            self.avoidance.set_route([])
            return

        if stage == "to_wp1":
            anchors = self.anchors[:1]
            global_offset = 0
        else:
            # After QR selection, WP2..WP14 are one continuous race route.
            # WP7/VLM never splits, truncates, or rebuilds this route.
            anchors = self.anchors[next_anchor_index:]
            global_offset = next_anchor_index

        control_points = [start] + [(anchor.x, anchor.y) for anchor in anchors]
        dense_xy = sample_catmull(control_points, self.args.dense_step)
        self.route = [
            RoutePoint(x, y, pass_radius=self.args.route_pass_radius)
            for x, y in dense_xy
        ]
        self.attach_yaw()
        self.avoidance.set_route([(p.x, p.y, p.yaw) for p in self.route])
        self.anchor_route_index = {}
        for local_index, anchor in enumerate(anchors):
            global_index = global_offset + local_index
            nearest = min(
                range(len(self.route)),
                key=lambda i: dist((self.route[i].x, self.route[i].y), (anchor.x, anchor.y)),
            )
            self.route[nearest].anchor_index = global_index
            self.route[nearest].pass_radius = anchor.arrive_radius
            self.anchor_route_index[global_index] = nearest
        self.annotate_route()
        self.route_index = 0
        self.pursuit_index = 0
        self.last_path_entry_index = 0
        self.last_nearest_distance = 0.0
        self.last_pursuit_distance = 0.0
        self.last_progress_confirmed = True
        self.last_stage = stage
        self.get_logger().info(
            "dense route built: stage=%s direction=%s next=%s route_points=%d"
            % (
                stage,
                self.route_direction or "pending",
                self.anchors[next_anchor_index].name,
                len(self.route),
            )
        )

    def attach_yaw(self) -> None:
        for i, point in enumerate(self.route):
            if i < len(self.route) - 1:
                nx, ny = self.route[i + 1].x, self.route[i + 1].y
                point.yaw = math.atan2(ny - point.y, nx - point.x)
            elif i > 0:
                px, py = self.route[i - 1].x, self.route[i - 1].y
                point.yaw = math.atan2(point.y - py, point.x - px)

    def annotate_route(self) -> None:
        for i, point in enumerate(self.route):
            scan_end = min(len(self.route), i + self.args.curvature_scan_points)
            yaw_delta = 0.0
            for j in range(i + 1, scan_end):
                yaw_delta += abs(normalize_angle(self.route[j].yaw - self.route[j - 1].yaw))
            if yaw_delta >= self.args.sharp_yaw_delta:
                point.hint = "sharp"
                point.speed_gain = self.args.sharp_speed_gain
                point.angular_gain = self.args.sharp_angular_gain
                point.pass_radius = min(point.pass_radius, self.args.sharp_pass_radius)
            elif yaw_delta >= self.args.bend_yaw_delta:
                point.hint = "bend"
                point.speed_gain = self.args.bend_speed_gain
                point.angular_gain = self.args.bend_angular_gain
            if point.anchor_index is not None:
                point.pass_radius = min(point.pass_radius, self.anchors[point.anchor_index].arrive_radius)

    def heading_error_to_point(
        self,
        pose_x: float,
        pose_y: float,
        pose_yaw: float,
        target_x: float,
        target_y: float,
    ) -> float:
        desired = math.atan2(target_y - pose_y, target_x - pose_x)
        return normalize_angle(desired - pose_yaw)

















    # ------------------------------------------------------ V25.2 continuity recovery
    def _forward_projection(
        self,
        pose_x: float,
        pose_y: float,
        pose_yaw: float,
        target_x: float,
        target_y: float,
    ) -> float:
        return (
            (target_x - pose_x) * math.cos(pose_yaw)
            + (target_y - pose_y) * math.sin(pose_yaw)
        )

    def _route_frame_at(self, index: int) -> Tuple[float, float, float]:
        """Return route tangent yaw and the indexed point in mission coordinates."""
        if not self.route:
            return 0.0, 0.0, 0.0
        i = min(max(0, int(index)), len(self.route) - 1)
        point = self.route[i]
        return point.x, point.y, point.yaw

    def _route_plane_metrics(
        self,
        index: int,
        pose_x: float,
        pose_y: float,
    ) -> Tuple[float, float]:
        """Signed along/lateral position of the car in the local route tangent frame."""
        rx, ry, ryaw = self._route_frame_at(index)
        dx = pose_x - rx
        dy = pose_y - ry
        c = math.cos(ryaw)
        ss = math.sin(ryaw)
        along = dx * c + dy * ss
        lateral = abs(-dx * ss + dy * c)
        return along, lateral

    def _find_forward_rejoin_indices(
        self,
        pose_x: float,
        pose_y: float,
        pose_yaw: float,
        start_index: Optional[int] = None,
    ) -> List[int]:
        """Ordered forward route candidates within a bounded route-arc search.

        This intentionally searches by route arc length rather than a fixed number of
        dense samples. Acute corners can keep several consecutive samples behind the car;
        a race recovery must be able to look farther ahead without consuming route progress.
        """
        if not self.route:
            return []
        # Recovery search is anchored to CONFIRMED race progress only.
        # pursuit_index may temporarily be far ahead while controlling a recovery path;
        # using it as the next search origin causes rejoin ratcheting (e.g. 68->72->75).
        start = self.route_index
        if start_index is not None:
            start = max(start, int(start_index))
        start = min(start, len(self.route) - 1)
        max_arc = max(self.args.dense_step, self.args.recovery_route_search_distance)
        min_forward = max(0.02, self.args.recovery_min_forward)
        max_heading = math.radians(max(20.0, self.args.recovery_max_rejoin_heading_error_deg))

        out: List[int] = []
        arc = 0.0
        previous = self.route[start]
        for i in range(start, len(self.route)):
            point = self.route[i]
            if i > start:
                arc += math.hypot(point.x - previous.x, point.y - previous.y)
                previous = point
            if arc > max_arc + 1.0e-9:
                break
            forward = self._forward_projection(
                pose_x, pose_y, pose_yaw, point.x, point.y
            )
            if forward < min_forward:
                continue
            distance = math.hypot(point.x - pose_x, point.y - pose_y)
            if distance < self.args.recovery_min_rejoin_distance:
                continue
            heading_error = abs(normalize_angle(point.yaw - pose_yaw))
            if heading_error > max_heading:
                continue
            out.append(i)
        return out

    @staticmethod
    def _bezier_point(
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        p3: Tuple[float, float],
        t: float,
    ) -> Tuple[float, float]:
        u = 1.0 - t
        return (
            u * u * u * p0[0]
            + 3.0 * u * u * t * p1[0]
            + 3.0 * u * t * t * p2[0]
            + t * t * t * p3[0],
            u * u * u * p0[1]
            + 3.0 * u * u * t * p1[1]
            + 3.0 * u * t * t * p2[1]
            + t * t * t * p3[1],
        )

    def _path_max_steer_deg(self, points: List[Tuple[float, float, float]]) -> float:
        """Approximate Ackermann steering needed by a sampled path."""
        if len(points) < 3:
            return 0.0
        max_kappa = 0.0
        for i in range(1, len(points) - 1):
            ax, ay, _ = points[i - 1]
            bx, by, _ = points[i]
            cx, cy, _ = points[i + 1]
            ab = math.hypot(bx - ax, by - ay)
            bc = math.hypot(cx - bx, cy - by)
            ca = math.hypot(ax - cx, ay - cy)
            denom = ab * bc * ca
            if denom <= 1.0e-8:
                continue
            twice_area = abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
            kappa = 2.0 * twice_area / denom
            max_kappa = max(max_kappa, kappa)
        return math.degrees(math.atan(max(0.0, self.args.wheelbase) * max_kappa))

    def _cone_safe_points(
        self,
        points: List[Tuple[float, float, float]],
        now: float,
    ) -> bool:
        guards = self._confirmed_cone_guards(now)
        if not guards:
            return True
        extra = max(0.0, self.args.recovery_cone_extra_margin)
        for x, y, _ in points:
            for cx, cy, required in guards:
                if math.hypot(x - cx, y - cy) < required + extra:
                    return False
        return True

    def _boundary_penalty_for_points(
        self,
        points: List[Tuple[float, float, float]],
        now: float,
    ) -> float:
        if not self.args.soft_boundary_enabled or not points:
            return 0.0
        values = [self.soft_boundary.normalized_cost_at_point(x, y, now) for x, y, _ in points]
        return max(values) if values else 0.0

    def _make_forward_bezier_rejoin(
        self,
        pose_x: float,
        pose_y: float,
        pose_yaw: float,
        rejoin_index: int,
    ) -> Optional[Tuple[List[Tuple[float, float, float]], float, float]]:
        """Heading-aware forward-only cubic Bezier from the car into a future route point."""
        target = self.route[rejoin_index]
        distance = math.hypot(target.x - pose_x, target.y - pose_y)
        if distance <= 1.0e-4:
            return None

        tangent = clamp(
            distance * self.args.recovery_tangent_scale,
            self.args.recovery_min_tangent,
            self.args.recovery_max_tangent,
        )
        end_tangent = clamp(
            distance * self.args.recovery_end_tangent_scale,
            self.args.recovery_min_tangent,
            self.args.recovery_max_tangent,
        )
        p0 = (pose_x, pose_y)
        p1 = (
            pose_x + tangent * math.cos(pose_yaw),
            pose_y + tangent * math.sin(pose_yaw),
        )
        p3 = (target.x, target.y)
        p2 = (
            target.x - end_tangent * math.cos(target.yaw),
            target.y - end_tangent * math.sin(target.yaw),
        )

        step = clamp(self.args.recovery_path_step, 0.03, 0.12)
        count = max(5, int(math.ceil(distance / step)) + 1)
        xy = [self._bezier_point(p0, p1, p2, p3, k / (count - 1)) for k in range(count)]
        points: List[Tuple[float, float, float]] = []
        for i, (x, y) in enumerate(xy):
            if i == 0:
                yaw = pose_yaw
            elif i < len(xy) - 1:
                yaw = math.atan2(xy[i + 1][1] - xy[i - 1][1], xy[i + 1][0] - xy[i - 1][0])
            else:
                yaw = target.yaw
            points.append((x, y, normalize_angle(yaw)))

        # Guard against a numerically valid cubic that initially folds behind the car.
        c = math.cos(pose_yaw)
        ss = math.sin(pose_yaw)
        last_forward = -1.0e-6
        for x, y, _ in points[1:min(len(points), 7)]:
            forward = (x - pose_x) * c + (y - pose_y) * ss
            if forward + 1.0e-4 < last_forward:
                return None
            last_forward = forward
        if last_forward <= 0.0:
            return None

        max_steer = self._path_max_steer_deg(points)
        now = self.now_sec()
        if not self._cone_safe_points(points, now):
            return None
        boundary = self._boundary_penalty_for_points(points, now)
        return points, max_steer, boundary

    def _future_route_distance(self, x: float, y: float) -> Tuple[float, int]:
        if not self.route:
            return math.inf, 0
        start = min(self.route_index, len(self.route) - 1)
        end = min(len(self.route), start + max(8, int(math.ceil(self.args.recovery_route_search_distance / max(self.args.dense_step, 0.05))) + 4))
        best_d = math.inf
        best_i = start
        for i in range(start, end):
            d = math.hypot(self.route[i].x - x, self.route[i].y - y)
            if d < best_d:
                best_d = d
                best_i = i
        return best_d, best_i

    def _make_forward_escape_arc(
        self,
        pose_x: float,
        pose_y: float,
        pose_yaw: float,
    ) -> Optional[Tuple[List[Tuple[float, float, float]], float, float, int]]:
        """Last-resort short forward Ackermann arc when no route rejoin is currently safe.

        Cones are still a hard rejection. Boundary only increases score. If every sampled
        forward arc intersects a confirmed cone, return None and let downstream safety stop.
        """
        now = self.now_sec()
        length = max(0.35, self.args.recovery_escape_length)
        step = clamp(self.args.recovery_path_step, 0.03, 0.10)
        steer_limit = max(5.0, min(self.args.recovery_escape_max_steer_deg, self.args.max_steer_deg))
        steer_candidates = [
            -steer_limit, -18.0, -14.0, -10.0, -6.0, 0.0,
            6.0, 10.0, 14.0, 18.0, steer_limit,
        ]
        # Preserve order but remove duplicates after clamping.
        unique: List[float] = []
        for value in steer_candidates:
            value = clamp(value, -steer_limit, steer_limit)
            if not any(abs(value - old) < 1.0e-6 for old in unique):
                unique.append(value)

        best = None
        for steer_deg in unique:
            delta = math.radians(steer_deg)
            x, y, yaw = pose_x, pose_y, pose_yaw
            points: List[Tuple[float, float, float]] = [(x, y, yaw)]
            travelled = 0.0
            while travelled + 1.0e-9 < length:
                ds = min(step, length - travelled)
                curvature = math.tan(delta) / max(self.args.wheelbase, 1.0e-3)
                yaw_mid = yaw + 0.5 * curvature * ds
                x += ds * math.cos(yaw_mid)
                y += ds * math.sin(yaw_mid)
                yaw = normalize_angle(yaw + curvature * ds)
                travelled += ds
                points.append((x, y, yaw))
            if not self._cone_safe_points(points, now):
                continue
            boundary = self._boundary_penalty_for_points(points, now)
            route_d, route_i = self._future_route_distance(x, y)
            heading_error = abs(normalize_angle(self.route[route_i].yaw - yaw)) if self.route else 0.0
            score = (
                route_d
                + self.args.recovery_escape_boundary_weight * boundary
                + 0.12 * (heading_error / math.pi)
                + 0.08 * (abs(steer_deg) / max(steer_limit, 1.0))
                - 0.006 * max(0, route_i - self.route_index)
            )
            candidate = (score, points, abs(steer_deg), boundary, route_i)
            if best is None or candidate[0] < best[0]:
                best = candidate
        if best is None:
            return None
        _, points, steer_abs, boundary, route_i = best
        return points, steer_abs, boundary, route_i

    def _points_to_path(self, points: List[Tuple[float, float, float]]) -> Path:
        path = Path()
        path.header.frame_id = self.args.frame_id
        path.header.stamp = self.get_clock().now().to_msg()
        path.poses = [self.pose_to_stamped(x, y, yaw) for x, y, yaw in points]
        return path

    def _request_race_recovery(self, reason: str) -> None:
        now = self.now_sec()
        self.race_recovery_requested = True
        self.race_recovery_reason = str(reason)
        if not self.race_recovery_active:
            self.race_recovery_started_s = now
        self.race_recovery_active = True
        self.last_race_recovery_trigger_s = now
        self.force_follow_refresh()

    def _clear_race_recovery(self, reason: str) -> None:
        if not self.race_recovery_active and not self.race_recovery_requested:
            return
        self.race_recovery_requested = False
        self.race_recovery_active = False
        self.race_recovery_reason = str(reason)
        self.race_recovery_mode = "idle"
        self.race_recovery_rejoin_index = None
        self.race_recovery_started_s = None
        self.last_recovery_forward = math.inf
        self.last_recovery_max_steer_deg = 0.0
        self.last_recovery_boundary_penalty = 0.0
        self.clear_recovery_speed_limit()

    def _update_race_recovery_exit(self, pose_x: float, pose_y: float, pose_yaw: float) -> None:
        if not self.race_recovery_active:
            return
        index = self.race_recovery_rejoin_index
        if index is not None and 0 <= index < len(self.route):
            point = self.route[index]
            d = math.hypot(point.x - pose_x, point.y - pose_y)
            forward = self._forward_projection(pose_x, pose_y, pose_yaw, point.x, point.y)
            if d <= self.args.recovery_exit_distance or self.route_index >= index:
                self._clear_race_recovery("rejoined")
                return
            self.last_recovery_forward = forward
        # Escape mode does not latch indefinitely. After the chassis moves a short amount,
        # the next rolling refresh re-evaluates route rejoin from the new pose.
        if self.race_recovery_mode == "escape" and self.last_follow_pose is not None:
            moved = math.hypot(pose_x - self.last_follow_pose[0], pose_y - self.last_follow_pose[1])
            if moved >= self.args.recovery_escape_replan_distance:
                self.race_recovery_requested = True
                self.force_follow_refresh()

    def _update_race_stall_watchdog(self, pose_x: float, pose_y: float, pose_yaw: float) -> None:
        """Force one recovery refresh if MPPI has stalled during non-terminal race cruise."""
        now = self.now_sec()
        excluded = (
            self.state.finished
            or self.state.backup_until is not None
            or self.waiting_for_qr_route
            or self.post_backup_join_active
            or self.finish_brake_active
            # An active recovery already owns the local Path. Do not stack another
            # low-speed watchdog recovery before the current one has rejoined/cleared.
            or self.race_recovery_active
            or not self.route
        )
        active_goal = self.follow_result_future is not None and not self.follow_result_future.done()
        if excluded or not active_goal:
            self.race_stall_started_s = None
            return
        # Do not classify the brief controller startup after a fresh FollowPath update as
        # a race stall. Once translation stops, the normal refresh gate prevents further
        # updates, so this delay expires and the watchdog still fires deterministically.
        if now - self.last_follow_goal_s < self.args.race_stall_arm_delay:
            self.race_stall_started_s = None
            return
        if abs(self.state.vx) >= self.args.race_stall_speed:
            self.race_stall_started_s = None
            return
        if self.race_stall_started_s is None:
            self.race_stall_started_s = now
            return
        if now - self.race_stall_started_s < self.args.race_stall_time:
            return
        if now - self.last_race_recovery_trigger_s < self.args.race_recovery_cooldown:
            return
        self._request_race_recovery("stall_watchdog")
        self.race_stall_started_s = now
        if now - self.last_race_recovery_log_s >= 0.25:
            self.get_logger().warn(
                "[RACE_RECOVERY] stall watchdog vx=%.3f for >=%.2fs; force forward-only replan"
                % (self.state.vx, self.args.race_stall_time)
            )
            self.last_race_recovery_log_s = now

    def build_race_recovery_path(
        self,
        pose_x: float,
        pose_y: float,
        pose_yaw: float,
        reason: str,
    ) -> Path:
        """Build the best cone-safe forward recovery Path; never return a backward entry."""
        now = self.now_sec()
        candidates = self._find_forward_rejoin_indices(pose_x, pose_y, pose_yaw)
        best = None
        physical_limit = max(5.0, self.args.max_steer_deg)
        comfort_limit = max(5.0, self.args.recovery_comfort_steer_deg)
        emergency_limit = max(comfort_limit, self.args.recovery_emergency_steer_deg)
        for index in candidates:
            built = self._make_forward_bezier_rejoin(pose_x, pose_y, pose_yaw, index)
            if built is None:
                continue
            points, max_steer, boundary = built
            if max_steer > physical_limit + 1.0e-6:
                continue
            route_advance = max(0, index - self.route_index)
            curvature_cost = max_steer / max(physical_limit, 1.0)
            score = (
                0.45 * curvature_cost
                + self.args.recovery_boundary_weight * boundary
                + 0.006 * route_advance
            )
            severity = "comfort" if max_steer <= comfort_limit else (
                "emergency" if max_steer <= emergency_limit else "tight"
            )
            item = (score, index, points, max_steer, boundary, severity)
            if best is None or item[0] < best[0]:
                best = item

        if best is not None:
            _, index, points, max_steer, boundary, severity = best
            self.race_recovery_requested = False
            self.race_recovery_active = True
            self.race_recovery_reason = str(reason)
            self.race_recovery_mode = "rejoin_" + severity
            self.race_recovery_rejoin_index = index
            self.last_recovery_forward = self._forward_projection(
                pose_x, pose_y, pose_yaw, self.route[index].x, self.route[index].y
            )
            self.last_recovery_max_steer_deg = max_steer
            self.last_recovery_boundary_penalty = boundary
            if severity == "comfort":
                self.set_recovery_speed_limit(self.args.recovery_speed_limit)
            elif severity == "emergency":
                self.set_recovery_speed_limit(self.args.recovery_emergency_speed_limit)
            else:
                self.set_recovery_speed_limit(self.args.recovery_tight_speed_limit)
            # Recovery rejoin is temporary control state only. Do NOT permanently
            # advance normal pursuit_index to the recovery target; normal pursuit will
            # refresh again after recovery clears.
            path = self._points_to_path(points)
            path = self.apply_soft_boundary(path, (pose_x, pose_y, pose_yaw))
            if now - self.last_race_recovery_log_s >= 0.15:
                self.get_logger().warn(
                    "[RACE_RECOVERY] %s mode=%s rejoin=%d/%d forward=%.2fm steer<=%.1fdeg boundary=%.2f"
                    % (
                        reason, self.race_recovery_mode, index, len(self.route),
                        self.last_recovery_forward, max_steer, boundary,
                    )
                )
                self.last_race_recovery_log_s = now
            return path

        escape = self._make_forward_escape_arc(pose_x, pose_y, pose_yaw)
        if escape is not None:
            points, steer_abs, boundary, route_i = escape
            self.race_recovery_requested = False
            self.race_recovery_active = True
            self.race_recovery_reason = str(reason)
            self.race_recovery_mode = "escape"
            self.race_recovery_rejoin_index = route_i
            self.last_recovery_forward = self._forward_projection(
                pose_x, pose_y, pose_yaw, points[-1][0], points[-1][1]
            )
            self.last_recovery_max_steer_deg = steer_abs
            self.last_recovery_boundary_penalty = boundary
            self.set_recovery_speed_limit(self.args.recovery_escape_speed_limit)
            path = self._points_to_path(points)
            path = self.apply_soft_boundary(path, (pose_x, pose_y, pose_yaw))
            if now - self.last_race_recovery_log_s >= 0.15:
                self.get_logger().warn(
                    "[RACE_RECOVERY] %s mode=escape future_route=%d forward=%.2fm steer=%.1fdeg boundary=%.2f"
                    % (reason, route_i, self.last_recovery_forward, steer_abs, boundary)
                )
                self.last_race_recovery_log_s = now
            return path

        # No cone-safe forward trajectory was found. Do not force motion through a cone;
        # the downstream Collision Monitor remains authoritative. Crucially, we also do
        # not send the old behind-the-car Path.
        self.race_recovery_requested = True
        self.race_recovery_active = True
        self.race_recovery_reason = str(reason)
        self.race_recovery_mode = "blocked_no_safe_forward"
        self.set_recovery_speed_limit(self.args.recovery_tight_speed_limit)
        self.follow_retry_after_s = now + max(0.10, self.args.race_recovery_cooldown)
        if now - self.last_race_recovery_log_s >= 0.25:
            self.get_logger().error(
                "[RACE_RECOVERY] no cone-safe forward rejoin/escape; refusing backward Path"
            )
            self.last_race_recovery_log_s = now
        return self._points_to_path([])

    def update_pursuit_index(
        self,
        pose_x: float,
        pose_y: float,
        pose_yaw: float,
    ) -> None:
        """Choose the nearby ordered route sample to chase, without confirming progress.

        This is deliberately independent of route_index.  During cone avoidance the car
        may temporarily be more than the progress-match distance from the nominal line.
        It is still allowed to pursue a later nearby sample, but that does not mark any
        waypoint as completed until the vehicle physically comes back near the route.
        """
        if not self.route:
            return

        start = min(self.route_index, len(self.route) - 1)
        end = min(
            len(self.route) - 1,
            start + max(1, self.args.pursuit_search_points),
        )
        cos_yaw = math.cos(pose_yaw)
        sin_yaw = math.sin(pose_yaw)

        best_index = None
        best_distance = math.inf
        fallback_index = start
        fallback_projection = -math.inf
        fallback_distance = math.inf

        for i in range(start, end + 1):
            point = self.route[i]
            dx = point.x - pose_x
            dy = point.y - pose_y
            d = math.hypot(dx, dy)
            forward = dx * cos_yaw + dy * sin_yaw

            # If no point is comfortably forward, retain the least-behind ordered sample.
            if (
                forward > fallback_projection + 1.0e-6
                or (abs(forward - fallback_projection) <= 1.0e-6 and d < fallback_distance)
            ):
                fallback_index = i
                fallback_projection = forward
                fallback_distance = d

            if forward >= -self.args.path_entry_back_tolerance and d < best_distance:
                best_index = i
                best_distance = d

        chosen = best_index if best_index is not None else fallback_index
        chosen_point = self.route[chosen]
        chosen_forward = self._forward_projection(
            pose_x, pose_y, pose_yaw, chosen_point.x, chosen_point.y
        )
        # V25.2: never intentionally advance pursuit to a point that is materially behind
        # the car when a later ordered forward point exists. This changes only the control
        # target; route_index remains independently confirmed and is never faked forward.
        if chosen_forward < -self.args.recovery_behind_trigger:
            forward_candidates = self._find_forward_rejoin_indices(
                pose_x, pose_y, pose_yaw, start_index=max(self.route_index, self.pursuit_index)
            )
            if forward_candidates:
                chosen = forward_candidates[0]
                # The control target may jump forward, but the connection to that point
                # must be a heading-aware recovery curve rather than the normal straight
                # entry chord. Mark recovery here so build_local_path uses the Bezier path.
                if not self.post_backup_join_active and not self.race_recovery_active:
                    self._request_race_recovery("behind_pursuit")
        # V18 race semantics: pursuit may advance to a nearer ordered sample, but it
        # never walks backward just because a later pose/yaw makes an older sample
        # marginally nearer.
        self.pursuit_index = max(self.route_index, self.pursuit_index, chosen)
        pursuit = self.route[self.pursuit_index]
        self.last_pursuit_distance = math.hypot(
            pursuit.x - pose_x, pursuit.y - pose_y
        )

    def update_route_progress(
        self,
        pose_x: float,
        pose_y: float,
        pose_yaw: float,
    ) -> None:
        """Advance *confirmed* route progress only when the car is near the route.

        V17 used nearest-point pursuit and confirmed progress through the same index.
        When the vehicle was 2-6 m away, tiny relative distance improvements could still
        advance that index at 50 Hz and falsely consume the whole course.  V17 keeps the
        pursuit behavior but requires a genuine geometric match before route_index moves.
        No region, recovery state, or waypoint gate is introduced.
        """
        if not self.route:
            return

        start = min(self.route_index, len(self.route) - 1)
        end = min(
            len(self.route),
            start + max(1, self.args.nearest_search_points) + 1,
        )
        nearest = start
        nearest_dist = math.hypot(
            self.route[start].x - pose_x,
            self.route[start].y - pose_y,
        )
        for i in range(start + 1, end):
            d = math.hypot(self.route[i].x - pose_x, self.route[i].y - pose_y)
            if d < nearest_dist:
                nearest = i
                nearest_dist = d
        self.last_nearest_distance = nearest_dist

        match_limit = max(self.args.route_pass_radius, self.args.progress_match_distance)
        matched = nearest_dist <= match_limit
        self.last_progress_confirmed = matched

        if matched:
            # V25.2: do not jump route_index straight to the nearest future sample. On a
            # folded/acute route, a geometrically nearby future point can be beside/behind
            # the car and prematurely consume the corner. Advance sequentially only after
            # either entering the point pass radius or crossing that point's route-normal
            # plane with reasonable heading alignment.
            max_advance = max(1, self.args.max_route_advance_points)
            max_index_this_cycle = min(len(self.route) - 1, start + max_advance)
            max_heading_error = math.radians(max(20.0, self.args.progress_max_heading_error_deg))
            while self.route_index < max_index_this_cycle:
                cur = self.route[self.route_index]
                nxt = self.route[self.route_index + 1]
                cur_d = math.hypot(cur.x - pose_x, cur.y - pose_y)
                nxt_d = math.hypot(nxt.x - pose_x, nxt.y - pose_y)
                close_enough = min(cur_d, nxt_d) <= match_limit
                route_along, route_lateral = self._route_plane_metrics(
                    self.route_index, pose_x, pose_y
                )
                heading_error = abs(normalize_angle(pose_yaw - cur.yaw))
                plane_passed = (
                    route_along >= self.args.behind_route_tolerance
                    and route_lateral <= match_limit
                    and heading_error <= max_heading_error
                )
                # A gentle next-point distance improvement remains useful on ordinary
                # curves, but only when heading is consistent with the local route and
                # the car is not still clearly before the current route cross-section.
                next_closer = (
                    nxt_d + self.args.path_skip_margin < cur_d
                    and heading_error <= max_heading_error
                    and route_along >= -0.03
                    and route_lateral <= match_limit
                )
                should_advance = cur_d <= cur.pass_radius or plane_passed or next_closer
                if close_enough and should_advance:
                    self.route_index += 1
                    continue
                break

        # Pursuit is always refreshed even while confirmed progress is held.
        self.update_pursuit_index(pose_x, pose_y, pose_yaw)

    def lookahead_distance(self) -> float:
        base = self.args.base_lookahead_distance + abs(self.state.vx) * self.args.lookahead_time_gain
        max_lookahead = self.args.max_lookahead_distance
        if self.route:
            point = self.route[min(self.pursuit_index, len(self.route) - 1)]
            if point.hint == "sharp":
                max_lookahead = min(max_lookahead, self.args.sharp_max_lookahead)
            elif point.hint == "bend":
                max_lookahead = min(max_lookahead, self.args.bend_max_lookahead)
        self.last_lookahead = clamp(base, self.args.min_lookahead_distance, max_lookahead)
        return self.last_lookahead

    def select_target(
        self,
        pose_x: float,
        pose_y: float,
        pose_yaw: float,
    ) -> RoutePoint:
        """Pure-pursuit-like lookahead starting from the independently chosen pursuit point."""
        if not self.route:
            return RoutePoint(self.anchors[-1].x, self.anchors[-1].y)

        start = min(self.pursuit_index, len(self.route) - 1)
        target_index = start
        distance_ahead = math.hypot(
            self.route[target_index].x - pose_x,
            self.route[target_index].y - pose_y,
        )
        lookahead = self.lookahead_distance()
        while distance_ahead < lookahead and target_index < len(self.route) - 1:
            prev = self.route[target_index]
            target_index += 1
            cur = self.route[target_index]
            distance_ahead += math.hypot(cur.x - prev.x, cur.y - prev.y)

        # If that lookahead point is behind because the car temporarily cut around a
        # cone, continue only a few ordered samples forward until one is in front.
        # No synthetic region, no recovery arc, no waypoint gate.
        search_end = min(
            len(self.route) - 1,
            target_index + max(0, self.args.target_forward_search_points),
        )
        chosen = target_index
        best_projection = -math.inf
        for i in range(target_index, search_end + 1):
            point = self.route[i]
            dx = point.x - pose_x
            dy = point.y - pose_y
            forward = dx * math.cos(pose_yaw) + dy * math.sin(pose_yaw)
            if forward > best_projection:
                best_projection = forward
                chosen = i
            if forward >= self.args.target_min_forward:
                chosen = i
                break

        target = self.route[chosen]
        target_forward = self._forward_projection(
            pose_x, pose_y, pose_yaw, target.x, target.y
        )
        if target_forward < -self.args.recovery_behind_trigger:
            forward_candidates = self._find_forward_rejoin_indices(
                pose_x, pose_y, pose_yaw, start_index=chosen
            )
            if forward_candidates:
                chosen = forward_candidates[0]
                target = self.route[chosen]
                target_forward = self._forward_projection(
                    pose_x, pose_y, pose_yaw, target.x, target.y
                )
        self.last_target_index = chosen
        self.last_target = (target.x, target.y)
        self.last_target_forward = target_forward
        return target

    def current_speed_gain(self) -> float:
        if not self.route:
            return 1.0
        start = min(self.pursuit_index, len(self.route) - 1)
        end = min(len(self.route), start + self.args.speed_preview_points)
        return min(self.route[i].speed_gain for i in range(start, end))

    def maybe_pass_anchor(self, pose_x: float, pose_y: float) -> bool:
        """Competition gates: WP1 backup and WP14 finish.

        WP2..WP13 remain route-shaping/reference points.  Passing WP7 merely
        launches VLM once in the background; it is not a navigation gate.
        """
        if self.state.next_anchor_index >= len(self.anchors):
            return False

        anchor_index = self.state.next_anchor_index
        anchor = self.anchors[anchor_index]
        anchor_dist = math.hypot(anchor.x - pose_x, anchor.y - pose_y)

        # WP1 is common to both directions. QR has already been running since node
        # startup, so the mandatory reverse can proceed while decoding finishes.
        if anchor_index == 0 and not self.state.backup_done:
            if anchor_dist > anchor.arrive_radius:
                return False
            self.get_logger().info(
                "reached WP1: pose=(%.2f,%.2f) dist=%.3f; QR=%s; start mandatory backup"
                % (pose_x, pose_y, anchor_dist, self.route_direction or "pending")
            )
            self.state.backup_until = self.now_sec() + self.args.backup_seconds
            self.last_backup_log_s = -math.inf
            self._clear_race_recovery("wp1_backup")
            self.cancel_follow_goal()
            self.publish_cmd(0.0, 0.0)
            self.publish_backup_cmd(0.0, 0.0)
            self.get_logger().info(
                "start WP1 DIRECT backup: %.1f s, speed=%.2f, steer=%.1f deg, topic=%s"
                % (
                    self.args.backup_seconds,
                    self.args.backup_speed,
                    self.args.backup_steer_deg,
                    self.args.backup_cmd_topic,
                )
            )
            return True

        # V24.5: WP2 is a temporary physical merge gate only immediately after WP1
        # reverse. The temporary route contains no WP3 samples, so route_index/pursuit
        # cannot skip ahead regardless of the normal 0.70 m soft progress tolerance.
        if self.post_backup_join_active and anchor_index == 1:
            joined, join_reason, radial, lateral = self._wp2_join_gate_satisfied(pose_x, pose_y)
            if not joined:
                return False
            self.get_logger().warn(
                "POST_BACKUP_JOIN complete by %s: pose=(%.2f,%.2f) WP2_dist=%.3fm lateral=%.3fm; "
                "switch to fixed WP2->WP14 race route"
                % (join_reason, pose_x, pose_y, radial, lateral)
            )
            self.post_backup_join_active = False
            self.state.next_anchor_index = 2  # WP2 join is explicitly completed; WP3 is next.
            self.build_fixed_main_route()
            self.force_follow_refresh()
            return True

        # WP14 distance-based terminal state machine.
        # Normal cruise outside finish_slow_radius; cap MPPI to finish_slow_speed inside
        # the braking zone; within finish_radius cancel FollowPath and latch zero speed.
        if anchor_index == len(self.anchors) - 1:
            now = self.now_sec()
            if self.finish_stage_started_s is None:
                self.finish_stage_started_s = now
                self.get_logger().info(
                    "FINAL APPROACH started: WP14=(%.2f, %.2f), soft_brake<=%.2fm at %.2fm/s, stop<=%.2fm, timeout=%.2fs"
                    % (
                        anchor.x, anchor.y,
                        self.args.finish_slow_radius,
                        self.args.finish_slow_speed,
                        self.args.finish_radius,
                        self.args.finish_timeout,
                    )
                )

            # Stop is checked before the slow-zone branch so the mission never keeps
            # following the path after physically entering the requested stop radius.
            if anchor_dist <= self.args.finish_radius:
                self.get_logger().info(
                    "FINISH STOP: target=(%.2f, %.2f), pose=(%.2f, %.2f), dist=%.3f <= %.3fm"
                    % (
                        anchor.x, anchor.y, pose_x, pose_y,
                        anchor_dist, self.args.finish_radius,
                    )
                )
                self.finish(reason="wp14_stop_radius")
                return True

            if anchor_dist <= self.args.finish_slow_radius:
                if not self.finish_brake_active:
                    self.finish_brake_active = True
                    self.set_finish_speed_limit(self.args.finish_slow_speed)
                    self.get_logger().info(
                        "WP14 SOFT BRAKE entered: dist=%.3fm <= %.3fm; Nav2 vmax=%.2fm/s"
                        % (
                            anchor_dist,
                            self.args.finish_slow_radius,
                            self.args.finish_slow_speed,
                        )
                    )
                elif now - self.last_finish_brake_log_s >= 0.75:
                    self.get_logger().info(
                        "WP14 SOFT BRAKE active: dist=%.3fm, vmax=%.2fm/s, stop_at=%.2fm"
                        % (anchor_dist, self.args.finish_slow_speed, self.args.finish_radius)
                    )
                    self.last_finish_brake_log_s = now
            elif self.finish_brake_active:
                # Defensive hysteresis behavior: if localization temporarily moves back
                # outside the braking circle before the stop gate is reached, restore
                # normal MPPI speed. This does not rebuild or alter the route.
                self.finish_brake_active = False
                self.clear_finish_speed_limit()
                self.get_logger().warn(
                    "WP14 SOFT BRAKE released: dist=%.3fm > %.3fm"
                    % (anchor_dist, self.args.finish_slow_radius)
                )

            # Compatibility-only timeout fallback. The supplied launch sets 0.0, so it
            # is disabled and cannot force-stop the vehicle based on elapsed time.
            elapsed = now - self.finish_stage_started_s
            if self.args.finish_timeout > 0.0 and elapsed >= self.args.finish_timeout:
                self.get_logger().warn(
                    "FINISH optional timeout: elapsed=%.2fs >= %.2fs, remaining=%.3fm"
                    % (elapsed, self.args.finish_timeout, anchor_dist)
                )
                self.finish(reason="optional_timeout")
                return True
            return False

        # Normal reference waypoints.  They never stop the car.  WP7 has exactly
        # one side effect: launch VLM once *after* its ordered route sample is passed.
        changed = False
        while self.state.next_anchor_index < len(self.anchors) - 1:
            idx = self.state.next_anchor_index
            route_idx = self.anchor_route_index.get(idx)
            if route_idx is None or self.route_index < route_idx:
                break
            passed = self.anchors[idx]
            self.get_logger().info(
                "route-passed %s %d/%d: route=%d >= anchor_route=%d (reference only, no gate)"
                % (passed.name, idx + 1, len(self.anchors), self.route_index, route_idx)
            )
            if idx == VLM_WP_INDEX and not self.vlm_started:
                self.get_logger().info(
                    "WP7 passed: start VLM side task now; latest frame will keep updating toward WP8"
                )
                self.start_vlm_process()
            elif idx == VLM_TRIGGER_WP_INDEX:
                if self.vlm_started:
                    self.get_logger().info(
                        "WP8 passed: trigger latest-frame VLM capture in background; cruise continues immediately"
                    )
                    self.publish_vlm_capture_trigger("wp8")
                else:
                    self.get_logger().warn(
                        "WP8 passed but VLM was not started; skip capture trigger and keep racing"
                    )
            self.state.next_anchor_index += 1
            changed = True
        return changed

    def handle_backup(self) -> bool:
        if self.state.backup_until is None:
            return False

        now = self.now_sec()
        if now < self.state.backup_until:
            steer = math.radians(self.args.backup_steer_deg)
            self.publish_backup_cmd(self.args.backup_speed, steer)
            if now - self.last_backup_log_s >= 0.50:
                wz = self.cmd_angular_z(self.args.backup_speed, steer)
                self.get_logger().info(
                    "WP1 backup ACTIVE direct: v=%.2f steer=%.1fdeg wz=%.2f remaining=%.2fs"
                    % (
                        self.args.backup_speed,
                        self.args.backup_steer_deg,
                        wz,
                        max(0.0, self.state.backup_until - now),
                    )
                )
                self.last_backup_log_s = now
            return True

        self.state.backup_until = None
        self.state.backup_done = True
        self.state.next_anchor_index = 1
        # Release direct backup control cleanly before returning control to MPPI.
        self.publish_backup_cmd(0.0, 0.0)
        self.publish_cmd(0.0, 0.0)
        self.waiting_for_qr_route = True
        self.get_logger().info(
            "WP1 DIRECT backup finished at pose=(%.2f, %.2f, %.1fdeg); QR route=%s"
            % (
                self.state.x, self.state.y, math.degrees(self.state.yaw),
                self.route_direction or "pending",
            )
        )
        # If QR is already decoded this activates immediately; otherwise control_loop
        # holds zero at WP1 until a valid integer arrives.
        self.maybe_activate_qr_route()
        return True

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

    def pose_to_stamped(self, x: float, y: float, yaw: float) -> PoseStamped:
        pose = PoseStamped()
        pose.header.frame_id = self.args.frame_id
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        qx, qy, qz, qw = quaternion_from_yaw(yaw)
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        return pose



    def apply_local_avoidance(self, path: Path) -> Path:
        """Deform only the FollowPath reference; idle mode returns the same Path."""
        if not self.args.avoidance_enabled or not self.avoidance.active or len(path.poses) < 2:
            return path

        points = []
        for stamped in path.poses:
            q = stamped.pose.orientation
            yaw = math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z),
            )
            points.append((stamped.pose.position.x, stamped.pose.position.y, yaw))

        modified = self.avoidance.deform_local_path(points, self.route_index)
        if len(modified) < 2:
            return path

        out = Path()
        out.header = path.header
        out.poses = [self.pose_to_stamped(x, y, yaw) for x, y, yaw in modified]
        return out

    def apply_soft_boundary(self, path: Path, mission_pose: Tuple[float, float, float]) -> Path:
        """Apply V24.8 finite boundary penalty after cone avoidance, before TF adaptation."""
        if not self.args.soft_boundary_enabled or len(path.poses) < 2:
            return path

        points: List[Tuple[float, float, float]] = []
        for stamped in path.poses:
            q = stamped.pose.orientation
            yaw = math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z),
            )
            points.append((stamped.pose.position.x, stamped.pose.position.y, yaw))

        now = self.now_sec()
        modified = self.soft_boundary.deform_path(
            points,
            mission_pose,
            now,
            self._confirmed_cone_guards(now),
        )

        status = self.soft_boundary.status(now)
        msg = String()
        msg.data = status
        self.soft_boundary_status_pub.publish(msg)

        # Preserve the exact proven Path object when the boundary is merely observed but
        # outside the active 0.30 m influence band. Only an actual non-zero soft shift
        # changes point count / geometry.
        if self.soft_boundary.last_active_points <= 0 or len(modified) < 2:
            return path

        out = Path()
        out.header = path.header
        out.poses = [self.pose_to_stamped(x, y, yaw) for x, y, yaw in modified]

        if now - self.last_soft_boundary_log_s >= self.args.soft_boundary_log_period:
            self.get_logger().info("[SOFT_BOUNDARY_V24_8] " + status)
            self.last_soft_boundary_log_s = now
        return out

    def build_local_path(self, pose_x: float, pose_y: float) -> Path:
        """Build a short path toward pursuit_index without any metres-long first chord.

        If the chosen route sample is already nearby, connect to it and append the fixed
        dense trajectory.  If it is farther away after a cone detour, publish only a
        short interpolated approach segment toward that pursuit point.  The next refresh
        recomputes the nearby point again.  This preserves the user's pursuit behavior
        without inventing a region/rejoin state and without sending MPPI a 4-6 m chord.
        """
        path = Path()
        path.header.frame_id = self.args.frame_id
        path.header.stamp = self.get_clock().now().to_msg()
        if not self.route:
            self.last_local_path_length = 0.0
            self.last_local_path_poses = 0
            self.last_path_first_segment = 0.0
            return path

        pose_yaw = self.extrapolated_pose()[2]
        entry = min(max(self.route_index, self.pursuit_index), len(self.route) - 1)
        self.last_path_entry_index = entry
        target = self.route[entry]
        entry_dx = target.x - pose_x
        entry_dy = target.y - pose_y
        entry_dist = math.hypot(entry_dx, entry_dy)
        self.last_entry_forward = self._forward_projection(
            pose_x, pose_y, pose_yaw, target.x, target.y
        )

        # V25.2 hard guard: a forward-only MPPI must never receive a local Path whose
        # selected route entry is materially behind the car. Trigger a forward rejoin
        # instead. A stall watchdog can request the same recovery even if the entry is
        # nominally ahead but the active path has become dynamically unusable.
        if (
            not self.post_backup_join_active
            and (
                self.race_recovery_requested
                or self.race_recovery_active
                or self.last_entry_forward < -self.args.recovery_behind_trigger
            )
        ):
            reason = self.race_recovery_reason
            if self.last_entry_forward < -self.args.recovery_behind_trigger:
                reason = "behind_entry"
                if not self.race_recovery_active:
                    self._request_race_recovery(reason)
            recovery_path = self.build_race_recovery_path(
                pose_x, pose_y, pose_yaw, reason
            )
            if len(recovery_path.poses) >= 2:
                self.last_path_entry_index = (
                    self.race_recovery_rejoin_index
                    if self.race_recovery_rejoin_index is not None
                    else entry
                )
                modified_length = 0.0
                for i in range(1, len(recovery_path.poses)):
                    a = recovery_path.poses[i - 1].pose.position
                    b = recovery_path.poses[i].pose.position
                    modified_length += math.hypot(b.x - a.x, b.y - a.y)
                self.last_local_path_length = modified_length
                self.last_local_path_poses = len(recovery_path.poses)
                self.last_path_first_segment = (
                    math.hypot(
                        recovery_path.poses[1].pose.position.x - pose_x,
                        recovery_path.poses[1].pose.position.y - pose_y,
                    )
                    if len(recovery_path.poses) >= 2 else 0.0
                )
            return recovery_path

        path.poses.append(self.pose_to_stamped(pose_x, pose_y, pose_yaw))
        accumulated = 0.0
        previous_xy = (pose_x, pose_y)

        # Far from the route: move toward the pursuit point in several short segments.
        # Never force the full distant route point into a 2-pose local Path.
        if entry_dist > self.args.max_path_entry_chord:
            bridge_len = min(
                self.args.approach_bridge_distance,
                entry_dist,
                self.args.local_path_length,
            )
            n_bridge = max(2, self.args.approach_bridge_points)
            desired_heading = math.atan2(entry_dy, entry_dx)
            for k in range(1, n_bridge + 1):
                travelled = bridge_len * k / n_bridge
                x = pose_x + travelled * math.cos(desired_heading)
                y = pose_y + travelled * math.sin(desired_heading)
                path.poses.append(self.pose_to_stamped(x, y, desired_heading))
            accumulated = bridge_len
            previous_xy = (
                path.poses[-1].pose.position.x,
                path.poses[-1].pose.position.y,
            )

            remaining = dist(previous_xy, (target.x, target.y))
            if (
                remaining <= self.args.max_path_entry_chord
                and accumulated + remaining <= self.args.local_path_length
            ):
                path.poses.append(self.pose_to_stamped(target.x, target.y, target.yaw))
                accumulated += remaining
                previous_xy = (target.x, target.y)
                next_index = entry + 1
            else:
                next_index = len(self.route)
        else:
            # Normal tracking: direct chord is short enough to be a valid local entry.
            if entry_dist > 1.0e-4:
                path.poses.append(self.pose_to_stamped(target.x, target.y, target.yaw))
                accumulated += entry_dist
                previous_xy = (target.x, target.y)
            next_index = entry + 1

        for index in range(next_index, len(self.route)):
            point = self.route[index]
            point_xy = (point.x, point.y)
            segment = dist(previous_xy, point_xy)
            if accumulated + segment > self.args.local_path_length:
                break
            path.poses.append(self.pose_to_stamped(point.x, point.y, point.yaw))
            accumulated += segment
            previous_xy = point_xy

        # V24.3: cone avoidance remains the hard-priority geometric modifier.
        path = self.apply_local_avoidance(path)

        # V24.8: apply the finite/non-lethal boundary penalty AFTER cone avoidance. A
        # cone-guard line search backs this soft shift off whenever it would reduce a
        # confirmed cone below V24.3's required centre clearance.
        path = self.apply_soft_boundary(path, (pose_x, pose_y, pose_yaw))

        self.last_path_first_segment = (
            dist((pose_x, pose_y), (path.poses[1].pose.position.x, path.poses[1].pose.position.y))
            if len(path.poses) >= 2 else 0.0
        )
        modified_length = 0.0
        for i in range(1, len(path.poses)):
            a = path.poses[i - 1].pose.position
            b = path.poses[i].pose.position
            modified_length += math.hypot(b.x - a.x, b.y - a.y)
        self.last_local_path_length = modified_length
        self.last_local_path_poses = len(path.poses)
        return path

    def adapt_local_path_to_nav_frame(
        self,
        mission_path: Path,
        mission_pose: Tuple[float, float, float],
    ) -> Optional[Path]:
        """Rigidly re-anchor a mission-frame local Path into Nav2's current TF frame.

        The mission pose/waypoints continue to use vx-integrated competition coordinates.
        Nav2's absolute odom x/y are *not* trusted for race progress.  They are used only
        as the current placement/orientation anchor required by Controller Server.  Every
        path point keeps exactly the same forward/lateral displacement from the car.
        """
        if not self.args.path_frame_adapter_enabled:
            return mission_path
        if self.tf_buffer is None:
            return None

        now = self.now_sec()
        try:
            tf = self.tf_buffer.lookup_transform(
                self.args.frame_id,
                self.args.nav_base_frame,
                Time(),
            )
        except Exception as error:
            if now - self.last_frame_adapter_warn_s >= 1.0:
                self.get_logger().warn(
                    "PATH_FRAME_ADAPTER waiting for TF %s -> %s: %s; holding command instead of sending a misframed path"
                    % (self.args.frame_id, self.args.nav_base_frame, error)
                )
                self.last_frame_adapter_warn_s = now
            return None

        nav_x = float(tf.transform.translation.x)
        nav_y = float(tf.transform.translation.y)
        q = tf.transform.rotation
        nav_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

        mission_x, mission_y, mission_yaw = mission_pose
        cm = math.cos(mission_yaw)
        sm = math.sin(mission_yaw)
        cn = math.cos(nav_yaw)
        sn = math.sin(nav_yaw)
        yaw_delta = normalize_angle(nav_yaw - mission_yaw)

        out = Path()
        out.header.frame_id = self.args.frame_id
        out.header.stamp = self.get_clock().now().to_msg()

        for stamped in mission_path.poses:
            px = float(stamped.pose.position.x)
            py = float(stamped.pose.position.y)
            dx = px - mission_x
            dy = py - mission_y

            # Mission world -> vehicle-relative coordinates.
            forward = cm * dx + sm * dy
            left = -sm * dx + cm * dy

            # Same vehicle-relative point -> Nav2's current TF world coordinates.
            nav_px = nav_x + cn * forward - sn * left
            nav_py = nav_y + sn * forward + cn * left

            pq = stamped.pose.orientation
            path_yaw = math.atan2(
                2.0 * (pq.w * pq.z + pq.x * pq.y),
                1.0 - 2.0 * (pq.y * pq.y + pq.z * pq.z),
            )
            nav_path_yaw = normalize_angle(path_yaw + yaw_delta)
            out.poses.append(self.pose_to_stamped(nav_px, nav_py, nav_path_yaw))

        self.last_nav_tf_pose = (nav_x, nav_y, nav_yaw)
        self.last_frame_adapter_translation = math.hypot(nav_x - mission_x, nav_y - mission_y)
        self.last_frame_adapter_yaw_delta = yaw_delta
        if out.poses:
            goal = out.poses[-1].pose.position
            self.last_adapted_goal_distance = math.hypot(goal.x - nav_x, goal.y - nav_y)
        else:
            self.last_adapted_goal_distance = 0.0

        if now - self.last_frame_adapter_log_s >= self.args.path_frame_adapter_log_period:
            mission_goal_distance = 0.0
            if mission_path.poses:
                mg = mission_path.poses[-1].pose.position
                mission_goal_distance = math.hypot(mg.x - mission_x, mg.y - mission_y)
            self.get_logger().info(
                "PATH_FRAME_ADAPTER mission=(%.2f,%.2f,%.1fdeg) navTF=(%.2f,%.2f,%.1fdeg) frame_shift=%.2fm dYaw=%.1fdeg goal_d mission/nav=%.3f/%.3fm"
                % (
                    mission_x,
                    mission_y,
                    math.degrees(mission_yaw),
                    nav_x,
                    nav_y,
                    math.degrees(nav_yaw),
                    self.last_frame_adapter_translation,
                    math.degrees(yaw_delta),
                    mission_goal_distance,
                    self.last_adapted_goal_distance,
                )
            )
            self.last_frame_adapter_log_s = now
        return out

    def maybe_send_follow_goal(self, pose_x: float, pose_y: float) -> None:
        if self.follow_request_future is not None and not self.follow_request_future.done():
            return
        active_goal = (
            self.follow_result_future is not None
            and not self.follow_result_future.done()
        )
        now = self.now_sec()
        if now < getattr(self, "follow_retry_after_s", -math.inf):
            return
        if not self.force_next_follow_goal and now - self.last_follow_goal_s < self.args.follow_goal_period:
            return

        # The period above is only a minimum update interval.  While an MPPI goal is
        # already active, do not rebuild the path merely because the timer expired.
        # Require real chassis translation as well.  Yaw-only motion intentionally does
        # not trigger a refresh: MPPI keeps controlling the same stable path at 20 Hz.
        if (
            not self.force_next_follow_goal
            and active_goal
            and self.last_follow_pose is not None
        ):
            moved_since_follow = math.hypot(
                pose_x - self.last_follow_pose[0],
                pose_y - self.last_follow_pose[1],
            )
            if moved_since_follow < self.args.follow_refresh_distance:
                return

        if not self.follow_client.server_is_ready():
            if now - self.last_follow_goal_s >= self.args.follow_goal_period:
                self.get_logger().warn("waiting for /follow_path action server")
                self.last_follow_goal_s = now
            self.publish_cmd(0.0, 0.0)
            return

        mission_path = self.build_local_path(pose_x, pose_y)
        if len(mission_path.poses) < 2:
            self.publish_cmd(0.0, 0.0)
            return

        # V24.7: keep all route/progress/avoidance math in the vx-integrated mission
        # frame, then re-anchor only the outgoing rolling Path to Nav2's current TF pose.
        # Never fall back to sending mission absolute coordinates as odom_combined.
        mission_pose = (pose_x, pose_y, self.extrapolated_pose()[2])
        path = self.adapt_local_path_to_nav_frame(mission_path, mission_pose)
        if path is None or len(path.poses) < 2:
            self.publish_cmd(0.0, 0.0)
            return
        self.path_pub.publish(path)

        goal = FollowPath.Goal()
        goal.path = path
        goal.controller_id = self.args.controller_id
        goal.goal_checker_id = self.args.goal_checker_id
        updating_active_goal = active_goal
        self.follow_goal_generation += 1
        generation = self.follow_goal_generation
        future = self.follow_client.send_goal_async(goal)
        self.follow_request_future = future
        future.add_done_callback(
            lambda completed, current_generation=generation: self.follow_goal_response(
                completed, current_generation
            )
        )
        self.last_follow_goal_s = now
        self.last_follow_pose = (pose_x, pose_y)
        self.follow_retry_after_s = -math.inf
        self.force_next_follow_goal = False
        if not updating_active_goal or now - self.last_follow_log_s >= 1.0:
            operation = "updated" if updating_active_goal else "sent"
            self.get_logger().info(
                "FollowPath %s: poses=%d local_len=%.2f m route=%d/%d controller=%s"
                % (
                    operation,
                    len(path.poses),
                    self.last_local_path_length,
                    self.route_index,
                    len(self.route),
                    self.args.controller_id,
                )
            )
            self.last_follow_log_s = now

    def follow_goal_response(self, future, generation: int) -> None:
        try:
            handle = future.result()
        except Exception as error:
            if generation != self.follow_goal_generation:
                return
            self.follow_request_future = None
            self.follow_goal_handle = None
            self.follow_result_future = None
            self.last_follow_result = "request_error"
            self.force_next_follow_goal = True
            self.follow_retry_after_s = self.now_sec() + self.args.follow_goal_period
            self.get_logger().error(f"FollowPath request failed: {error}")
            return
        if generation != self.follow_goal_generation:
            if handle is not None and handle.accepted:
                try:
                    handle.cancel_goal_async()
                except Exception as error:
                    self.get_logger().error(f"Stale FollowPath cancel failed: {error}")
            return
        newer_refresh_pending = self.force_next_follow_goal
        self.follow_request_future = None
        if handle is None or not handle.accepted:
            active_goal_remains = (
                self.follow_result_future is not None
                and not self.follow_result_future.done()
            )
            self.last_follow_result = (
                "update_rejected" if active_goal_remains else "rejected"
            )
            self.force_next_follow_goal = True
            if newer_refresh_pending:
                self.follow_retry_after_s = -math.inf
            else:
                self.follow_retry_after_s = self.now_sec() + self.args.follow_goal_period
            if not active_goal_remains:
                self.follow_goal_handle = None
                self.follow_result_future = None
            self.get_logger().error("FollowPath goal rejected")
            return
        self.follow_goal_handle = handle
        self.follow_result_future = handle.get_result_async()
        self.follow_result_generation = generation
        if not newer_refresh_pending:
            self.follow_retry_after_s = -math.inf
        self.force_next_follow_goal = newer_refresh_pending
        self.last_follow_result = "active"

    def update_follow_state(self) -> None:
        if self.follow_result_future is None or not self.follow_result_future.done():
            return
        if self.follow_result_generation != self.follow_goal_generation:
            self.follow_goal_handle = None
            self.follow_result_future = None
            return
        try:
            result = self.follow_result_future.result()
        except Exception as error:
            self.follow_goal_handle = None
            self.follow_result_future = None
            self.last_follow_result = "result_error"
            self.force_next_follow_goal = True
            self.follow_retry_after_s = self.now_sec() + self.args.follow_goal_period
            self.get_logger().error(f"FollowPath result failed: {error}")
            return
        status = getattr(result, "status", None)
        self.last_follow_result = f"status_{status}"
        self.follow_goal_handle = None
        self.follow_result_future = None
        # Recompute a rolling path after completion, but never allow a GoalChecker
        # success to create a 50 Hz success/re-send storm. This does not change normal
        # active-goal refresh behavior; it only rate-limits completion-triggered retries.
        self.force_follow_refresh()
        self.follow_retry_after_s = self.now_sec() + max(0.10, self.args.follow_goal_period)
        self.get_logger().info(
            "FollowPath finished: %s; retry_after=%.2fs adapted_goal_d=%.3fm"
            % (self.last_follow_result, max(0.10, self.args.follow_goal_period), self.last_adapted_goal_distance)
        )

    def cancel_follow_goal(self) -> None:
        self.follow_goal_generation += 1
        self.follow_request_future = None
        if self.follow_goal_handle is not None:
            try:
                self.follow_goal_handle.cancel_goal_async()
            except Exception as error:
                self.get_logger().warn(f"FollowPath cancel failed: {error}")
        self.follow_goal_handle = None
        self.follow_result_future = None
        self.force_follow_refresh()

    def publish_backup_cmd(self, linear_x: float, steer_angle: float) -> None:
        """Publish the WP1 reverse maneuver directly to the final chassis cmd topic.

        This deliberately reproduces the no_lidar command convention:
        Twist.linear.x is vehicle speed and Twist.angular.z is yaw rate computed
        from the Ackermann bicycle model. It avoids the MPPI converter trying to
        reinterpret the special reverse maneuver.
        """
        angular_z = self.cmd_angular_z(linear_x, steer_angle)
        msg = Twist()
        msg.linear.x = float(linear_x)
        msg.angular.z = float(angular_z)
        self.backup_pub.publish(msg)

    def publish_cmd(self, linear_x: float, steer_angle: float) -> None:
        angular_z = self.cmd_angular_z(linear_x, steer_angle)
        self.last_cmd_v = linear_x
        self.last_cmd_wz = angular_z
        msg = Twist()
        msg.linear.x = float(linear_x)
        msg.angular.z = float(angular_z)
        self.cmd_pub.publish(msg)

    def cmd_angular_z(self, linear_x: float, steer_angle: float) -> float:
        if self.args.cmd_angular_mode == "steer_angle":
            return steer_angle
        if abs(linear_x) <= 1e-4:
            return 0.0
        yaw_rate = linear_x * math.tan(steer_angle) / max(self.args.wheelbase, 1e-3)
        return clamp(yaw_rate, -self.args.max_cmd_yaw_rate, self.args.max_cmd_yaw_rate)

    def _refresh_nav_speed_limit(self) -> None:
        """Publish the most restrictive active absolute speed request."""
        requested = [
            value for value in (
                self.finish_speed_limit_request,
                self.avoid_speed_limit_request,
                self.join_speed_limit_request,
                self.recovery_speed_limit_request,
            )
            if value is not None and value > 0.0
        ]
        effective = min(requested) if requested else 0.0
        current = self.active_nav_speed_limit or 0.0
        if abs(current - effective) <= 1.0e-6:
            return
        msg = SpeedLimit()
        msg.percentage = False
        msg.speed_limit = float(effective)
        self.speed_limit_pub.publish(msg)
        self.active_nav_speed_limit = effective if effective > 0.0 else None

    def set_finish_speed_limit(self, speed_mps: float) -> None:
        self.finish_speed_limit_request = max(0.0, float(speed_mps)) or None
        self._refresh_nav_speed_limit()

    def clear_finish_speed_limit(self) -> None:
        self.finish_speed_limit_request = None
        self._refresh_nav_speed_limit()

    def set_avoid_speed_limit(self, speed_mps: float) -> None:
        self.avoid_speed_limit_request = max(0.0, float(speed_mps)) or None
        self._refresh_nav_speed_limit()

    def clear_avoid_speed_limit(self) -> None:
        self.avoid_speed_limit_request = None
        self._refresh_nav_speed_limit()

    def set_recovery_speed_limit(self, speed_mps: float) -> None:
        self.recovery_speed_limit_request = max(0.0, float(speed_mps)) or None
        self._refresh_nav_speed_limit()

    def clear_recovery_speed_limit(self) -> None:
        self.recovery_speed_limit_request = None
        self._refresh_nav_speed_limit()

    def clear_all_nav_speed_limits(self) -> None:
        self.finish_speed_limit_request = None
        self.avoid_speed_limit_request = None
        self.join_speed_limit_request = None
        self.recovery_speed_limit_request = None
        self._refresh_nav_speed_limit()

    def stop_child_launches(self) -> None:
        for label, proc in (("QR", self.qr_process), ("VLM", self.vlm_process)):
            if proc is None or proc.poll() is not None:
                continue
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except Exception as error:
                self.get_logger().warn(f"failed to stop {label} child launch: {error}")

    def finish(self, reason: str = "complete") -> None:
        self.state.finished = True
        self.cancel_follow_goal()
        # Publish several zeros immediately; control_loop keeps publishing zero after
        # this as well, so the smoother / collision-monitor / converter chain receives
        # an unambiguous terminal stop command.
        for _ in range(5):
            self.publish_cmd(0.0, 0.0)
        # FollowPath is already canceled and the mission is latched at zero, so clear
        # the temporary 0.20 m/s controller cap for the next mission in the same graph.
        self.clear_all_nav_speed_limits()
        self.finish_brake_active = False
        self.get_logger().info(
            "dense cruise finished reason=%s at pose=(%.2f, %.2f, %.1f deg)"
            % (reason, self.state.x, self.state.y, math.degrees(self.state.yaw))
        )
        if self.args.shutdown_on_finish:
            rclpy.shutdown()

    def log_status(self) -> None:
        if not self.state.odom_seen:
            self.get_logger().info("waiting for odom...")
            return
        if self.state.finished:
            return
        pose_x, pose_y, pose_yaw = self.extrapolated_pose()
        if self.state.next_anchor_index < len(self.anchors):
            anchor = self.anchors[self.state.next_anchor_index]
            anchor_dist = math.hypot(anchor.x - pose_x, anchor.y - pose_y)
            hint = self.route[min(self.route_index, len(self.route) - 1)].hint if self.route else "none"
            self.get_logger().info(
                "pose=(%.2f, %.2f, %.1f deg), vx=%.2f, vyaw=%.3f, next=%s %d/%d dist=%.2f, route=%d/%d confirm_d=%.2f progress=%s pursuit=%d d=%.2f entry=%d fwd=%.2f target=%d:(%.2f,%.2f) tfwd=%.2f, lookahead=%.2f, hint=%s, local_path=%.2fm/%d first=%.2f, recovery=%s/%s rj=%s steer=%.1f, stage=%s, mode=PURSUIT_V20_%s, follow=%s"
                % (
                    pose_x, pose_y, math.degrees(pose_yaw),
                    self.state.vx, self.state.vyaw,
                    anchor.name, self.state.next_anchor_index + 1, len(self.anchors), anchor_dist,
                    self.route_index, len(self.route), self.last_nearest_distance,
                    "CONFIRM" if self.last_progress_confirmed else "HOLD",
                    self.pursuit_index, self.last_pursuit_distance,
                    self.last_path_entry_index, self.last_entry_forward, self.last_target_index,
                    self.last_target[0], self.last_target[1], self.last_target_forward,
                    self.last_lookahead, hint,
                    self.last_local_path_length, self.last_local_path_poses,
                    self.last_path_first_segment,
                    "ON" if self.race_recovery_active else "OFF", self.race_recovery_mode,
                    str(self.race_recovery_rejoin_index) if self.race_recovery_rejoin_index is not None else "-",
                    self.last_recovery_max_steer_deg,
                    self.last_stage,
                    (self.route_direction or "QR_PENDING").upper(),
                    self.last_follow_result,
                )
            )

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
