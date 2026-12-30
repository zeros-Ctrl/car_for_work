#!/usr/bin/env python3
"""Local Path construction, TF frame adapter, Nav2 FollowPath Action client, and speed limits."""

import math
from typing import List, Optional, Tuple
import rclpy
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import FollowPath
from nav2_msgs.msg import SpeedLimit
from nav_msgs.msg import Path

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


class FollowPathBridgeMixin:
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

