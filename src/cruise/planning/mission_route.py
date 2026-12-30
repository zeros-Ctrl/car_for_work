#!/usr/bin/env python3
"""Route generation, join trajectories, progress tracking, and lookahead selection."""

import math
from typing import List, Optional, Tuple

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


class MissionRouteMixin:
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

