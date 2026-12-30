#!/usr/bin/env python3
"""Waypoint arrival transitions, WP1 mandatory backup stage, finish, and status logging."""

import math
import rclpy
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


class WaypointStageMixin:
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

