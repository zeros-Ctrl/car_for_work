#!/usr/bin/env python3
"""Cone/board scan callbacks and FollowPath local avoidance / soft-boundary shaping."""

import math
from typing import List, Tuple
from nav_msgs.msg import Path
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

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


class AvoidanceIntegrationMixin:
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

