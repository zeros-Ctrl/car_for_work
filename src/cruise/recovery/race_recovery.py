#!/usr/bin/env python3
"""Race continuity recovery: stall watchdog, forward Bezier rejoin, and Ackermann escape arc."""

import math
from typing import List, Optional, Tuple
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


class RaceRecoveryMixin:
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

