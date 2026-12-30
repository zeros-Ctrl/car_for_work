#!/usr/bin/env python3
"""Route-anchored minimum-offset avoidance for Nav2 FollowPath + MPPI.

The planner never publishes cmd_vel. It tracks compact cone clusters from a cone-only
LaserScan, projects confirmed cones onto the nominal dense race route, chooses the
smallest safe lateral corridor with side lock / hysteresis, and deforms only the local
Path that is handed to Nav2 FollowPath.

Key design rule: when avoidance is inactive, the nominal Path is returned unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, List, Optional, Sequence, Tuple


Point3 = Tuple[float, float, float]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def smoothstep01(value: float) -> float:
    """Quintic smoothstep: zero slope *and* zero curvature at both ends.

    The previous cubic 3t^2-2t^3 has non-zero second derivative at t=0/1,
    which creates an abrupt curvature request exactly when avoidance starts/ends.
    """
    t = clamp(value, 0.0, 1.0)
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def normalize_angle(value: float) -> float:
    return (value + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class TrackedCone:
    track_id: int
    x: float
    y: float
    span: float
    points: int
    hits: int
    last_seen_s: float


@dataclass
class RouteProjection:
    s: float
    lateral: float
    distance: float
    segment_index: int


@dataclass
class AvoidanceConfig:
    enabled: bool = True

    # Lidar pose in base_footprint. The competition lidar is almost aligned to the car.
    lidar_x: float = -0.03
    lidar_y: float = 0.01
    lidar_yaw: float = 0.0

    # Cone clustering / temporal confirmation.
    cluster_gap: float = 0.14
    min_cluster_points: int = 2
    max_cluster_span: float = 0.40
    secondary_split_gap: float = 0.075
    track_match_distance: float = 0.24
    confirm_scans: int = 2
    track_timeout: float = 0.45
    position_smoothing: float = 0.45

    # Only the next short section of the race route participates in local avoidance.
    front_min: float = 0.08
    horizon: float = 2.40
    lateral_limit: float = 0.72
    projection_search_back: int = 3
    projection_search_ahead: int = 18

    # Collision envelope for selecting a path corridor.
    vehicle_half_width: float = 0.11
    cone_radius_min: float = 0.055
    cone_radius_max: float = 0.11
    cone_radius_padding: float = 0.025
    safety_margin: float = 0.055
    trigger_extra: float = 0.020

    # Smallest safe offset wins. 30 cm is a last resort, not a default maneuver.
    candidate_offsets: Tuple[float, ...] = (
        0.06, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30,
    )
    max_offset: float = 0.30

    # Route-anchored lateral profile. V24.3 sizes the ramp from Ackermann curvature
    # instead of allowing a fixed 0.18 m minimum ramp. 16 deg is a *comfort* limit
    # for avoidance reference geometry only; the vehicle / MPPI still retain 30 deg
    # authority for genuine race corners.
    wheelbase: float = 0.143
    comfort_steer_deg: float = 16.0
    emergency_steer_deg: float = 22.0
    minimum_ramp_distance: float = 0.60
    minimum_emergency_ramp_distance: float = 0.42
    pre_cone_hold: float = 0.30
    comfort_ramp_scale: float = 1.45
    use_available_fraction: float = 0.85
    hold_after_last_cone: float = 0.30
    minimum_return_distance: float = 0.72
    return_distance_scale: float = 1.10
    plan_extension_margin: float = 0.18

    # While avoidance is active, locally densify only the FollowPath reference.
    # The nominal dense race route remains at its proven 0.18 m spacing.
    path_sample_step: float = 0.06

    # Recommended Nav2 speed caps. These are consumed by the mission node; this
    # planner itself still never publishes cmd_vel.
    avoid_speed_limit: float = 0.80
    emergency_speed_limit: float = 0.65
    critical_speed_limit: float = 0.55

    # Decision hysteresis.
    offset_change_threshold: float = 0.035
    side_switch_margin_bonus: float = 0.015

    # V25.1: finite boundary cost participates directly in left/right/offset selection.
    # Cone clearance is still a hard feasibility check. Boundary cost is only added to the
    # candidate score, so a boundary-side corridor remains selectable when it is the only
    # cone-safe route. Units of boundary_penalty_weight are metres of equivalent offset.
    boundary_penalty_weight: float = 0.32
    boundary_sample_step: float = 0.12
    boundary_side_switch_bonus: float = 0.06
    boundary_switch_min_ahead: float = 0.55


class LocalAvoidancePlanner:
    """Stateful cone corridor selector that modifies a nominal local Path."""

    def __init__(self, cfg: AvoidanceConfig):
        self.cfg = cfg
        self.route: List[Point3] = []
        self.route_s: List[float] = []

        self.tracks: List[TrackedCone] = []
        self._next_track_id = 1
        self.last_scan_time = -math.inf

        self.active = False
        self.side = 0  # +1 left, -1 right
        self.target_offset = 0.0
        self.plan_start_s = 0.0
        self.ramp_end_s = 0.0
        self.hold_end_s = 0.0
        self.plan_end_s = 0.0
        self.blocking_count = 0
        self.last_reason = "idle"
        self.last_min_margin = math.inf
        self.profile_mode = "idle"
        self.recommended_speed_limit = 0.0
        self.last_ramp_length = 0.0
        self.last_return_length = 0.0
        # V25 early-avoidance diagnostics. These distinguish "sensor saw it late" from
        # "planner saw it early but delayed the lateral transition" in field logs.
        self.last_first_blocker_ahead = math.inf
        self.last_available_ramp = 0.0
        self.last_comfort_ramp_need = 0.0
        self.last_plan_start_ahead = math.inf

        # V25.1 boundary-aware candidate scoring. The evaluator is supplied by the mission
        # node after SoftBoundaryPathShaper is constructed, avoiding any module dependency.
        # Signature: evaluator(x, y, now_s) -> finite normalized cost in [0, 1].
        self._boundary_cost_evaluator: Optional[Callable[[float, float, float], float]] = None
        self.last_left_boundary_penalty = 0.0
        self.last_right_boundary_penalty = 0.0
        self.last_left_candidate_score = math.inf
        self.last_right_candidate_score = math.inf
        self.last_selected_boundary_penalty = 0.0
        self.last_selected_candidate_score = math.inf

    # ------------------------------------------------------------------ route
    def set_route(self, route: Sequence[Point3]) -> None:
        self.route = list(route)
        self.route_s = []
        total = 0.0
        for i, point in enumerate(self.route):
            if i > 0:
                prev = self.route[i - 1]
                total += math.hypot(point[0] - prev[0], point[1] - prev[1])
            self.route_s.append(total)
        # A route rebuild (WP1 -> QR-selected lap) invalidates the previous route-s event.
        self.reset_plan()
        self.tracks = []

    def reset_plan(self) -> None:
        self.active = False
        self.side = 0
        self.target_offset = 0.0
        self.plan_start_s = 0.0
        self.ramp_end_s = 0.0
        self.hold_end_s = 0.0
        self.plan_end_s = 0.0
        self.blocking_count = 0
        self.last_reason = "idle"
        self.last_min_margin = math.inf
        self.profile_mode = "idle"
        self.recommended_speed_limit = 0.0
        self.last_ramp_length = 0.0
        self.last_return_length = 0.0
        self.last_first_blocker_ahead = math.inf
        self.last_available_ramp = 0.0
        self.last_comfort_ramp_need = 0.0
        self.last_plan_start_ahead = math.inf
        self.last_left_boundary_penalty = 0.0
        self.last_right_boundary_penalty = 0.0
        self.last_left_candidate_score = math.inf
        self.last_right_candidate_score = math.inf
        self.last_selected_boundary_penalty = 0.0
        self.last_selected_candidate_score = math.inf

    # ------------------------------------------------------------- scan / track
    def _split_wide_cluster(self, points: Sequence[Tuple[float, float]]) -> List[List[Tuple[float, float]]]:
        """Second-stage split for dense cone rows.

        The cone/board front-end already separates obvious boards, but several nearby
        cones can still form one coarse <=cluster_gap group. A true board has dense,
        continuous returns and normally remains one group at this stricter gap; separate
        cone faces tend to split. Never accept a still-wide subgroup as one giant cone.
        """
        if not points:
            return []
        gap = clamp(self.cfg.secondary_split_gap, 0.03, self.cfg.cluster_gap)
        groups: List[List[Tuple[float, float]]] = []
        active: List[Tuple[float, float]] = [points[0]]
        for point in points[1:]:
            if math.hypot(point[0] - active[-1][0], point[1] - active[-1][1]) <= gap:
                active.append(point)
            else:
                groups.append(active)
                active = [point]
        groups.append(active)
        return groups

    def update_scan(self, scan, pose: Tuple[float, float, float], now_s: float) -> None:
        if not self.cfg.enabled:
            return

        px, py, pyaw = pose
        cy = math.cos(self.cfg.lidar_yaw)
        sy = math.sin(self.cfg.lidar_yaw)
        cw = math.cos(pyaw)
        sw = math.sin(pyaw)

        raw_clusters: List[List[Tuple[float, float]]] = []
        current: List[Tuple[float, float]] = []
        previous: Optional[Tuple[float, float]] = None
        angle = float(scan.angle_min)
        max_range = min(float(scan.range_max), self.cfg.horizon + 0.75)

        for raw_range in scan.ranges:
            if math.isfinite(raw_range) and 0.04 <= float(raw_range) <= max_range:
                lx = float(raw_range) * math.cos(angle)
                ly = float(raw_range) * math.sin(angle)
                bx = self.cfg.lidar_x + cy * lx - sy * ly
                by = self.cfg.lidar_y + sy * lx + cy * ly
                point = (bx, by)
                if previous is None or math.hypot(bx - previous[0], by - previous[1]) <= self.cfg.cluster_gap:
                    current.append(point)
                else:
                    if current:
                        raw_clusters.append(current)
                    current = [point]
                previous = point
            else:
                if current:
                    raw_clusters.append(current)
                    current = []
                previous = None
            angle += float(scan.angle_increment)
        if current:
            raw_clusters.append(current)

        detections: List[Tuple[float, float, float, int]] = []
        for coarse_points in raw_clusters:
            if len(coarse_points) < self.cfg.min_cluster_points:
                continue
            cmin_x = min(p[0] for p in coarse_points)
            cmax_x = max(p[0] for p in coarse_points)
            cmin_y = min(p[1] for p in coarse_points)
            cmax_y = max(p[1] for p in coarse_points)
            coarse_span = math.hypot(cmax_x - cmin_x, cmax_y - cmin_y)
            strict_groups = self._split_wide_cluster(coarse_points)
            valid_strict = []
            for subgroup in strict_groups:
                if len(subgroup) < self.cfg.min_cluster_points:
                    continue
                sx0 = min(p[0] for p in subgroup)
                sx1 = max(p[0] for p in subgroup)
                sy0 = min(p[1] for p in subgroup)
                sy1 = max(p[1] for p in subgroup)
                if math.hypot(sx1 - sx0, sy1 - sy0) <= self.cfg.max_cluster_span:
                    valid_strict.append(subgroup)
            candidates = valid_strict if len(valid_strict) >= 2 else [coarse_points]
            for points in candidates:
                if len(points) < self.cfg.min_cluster_points:
                    continue
                min_x = min(p[0] for p in points)
                max_x = max(p[0] for p in points)
                min_y = min(p[1] for p in points)
                max_y = max(p[1] for p in points)
                span = math.hypot(max_x - min_x, max_y - min_y)
                if span > self.cfg.max_cluster_span:
                    continue
                bx = sum(p[0] for p in points) / len(points)
                by = sum(p[1] for p in points) / len(points)
                if bx < -0.25 or bx > self.cfg.horizon + 0.60 or abs(by) > self.cfg.lateral_limit + 0.55:
                    continue
                wx = px + cw * bx - sw * by
                wy = py + sw * bx + cw * by
                detections.append((wx, wy, span, len(points)))

        # Keep short-lived unmatched tracks so a single missed scan does not erase a cone.
        alive_old = [track for track in self.tracks if now_s - track.last_seen_s <= self.cfg.track_timeout]
        used_old: set[int] = set()
        updated: List[TrackedCone] = []

        for wx, wy, span, points in detections:
            best_index = None
            best_distance = self.cfg.track_match_distance
            for i, old in enumerate(alive_old):
                if i in used_old:
                    continue
                d = math.hypot(wx - old.x, wy - old.y)
                if d <= best_distance:
                    best_distance = d
                    best_index = i

            if best_index is None:
                updated.append(
                    TrackedCone(
                        track_id=self._next_track_id,
                        x=wx,
                        y=wy,
                        span=span,
                        points=points,
                        hits=1,
                        last_seen_s=now_s,
                    )
                )
                self._next_track_id += 1
                continue

            old = alive_old[best_index]
            used_old.add(best_index)
            alpha = clamp(self.cfg.position_smoothing, 0.0, 1.0)
            updated.append(
                TrackedCone(
                    track_id=old.track_id,
                    x=(1.0 - alpha) * old.x + alpha * wx,
                    y=(1.0 - alpha) * old.y + alpha * wy,
                    span=(1.0 - alpha) * old.span + alpha * span,
                    points=points,
                    hits=old.hits + 1,
                    last_seen_s=now_s,
                )
            )

        # Preserve unmatched tracks until timeout, but do not increase hits.
        for i, old in enumerate(alive_old):
            if i not in used_old:
                updated.append(old)

        self.tracks = updated
        self.last_scan_time = now_s

    # --------------------------------------------------------------- projection
    def _project_to_route(self, x: float, y: float, around_index: int) -> Optional[RouteProjection]:
        if len(self.route) < 2:
            return None
        start = max(0, around_index - self.cfg.projection_search_back)
        end = min(len(self.route) - 2, around_index + self.cfg.projection_search_ahead)
        best: Optional[RouteProjection] = None

        for i in range(start, end + 1):
            ax, ay, _ = self.route[i]
            bx, by, _ = self.route[i + 1]
            vx = bx - ax
            vy = by - ay
            length2 = vx * vx + vy * vy
            if length2 <= 1.0e-12:
                continue
            t = clamp(((x - ax) * vx + (y - ay) * vy) / length2, 0.0, 1.0)
            qx = ax + t * vx
            qy = ay + t * vy
            dx = x - qx
            dy = y - qy
            distance = math.hypot(dx, dy)
            segment_length = math.sqrt(length2)
            lateral = (-vy * dx + vx * dy) / segment_length  # +left
            s = self.route_s[i] + t * segment_length
            candidate = RouteProjection(s=s, lateral=lateral, distance=distance, segment_index=i)
            if best is None or candidate.distance < best.distance:
                best = candidate
        return best

    def _car_s(self, route_index: int, pose: Tuple[float, float, float]) -> float:
        if not self.route_s:
            return 0.0
        projection = self._project_to_route(pose[0], pose[1], route_index)
        if projection is not None:
            return max(self.route_s[min(route_index, len(self.route_s) - 1)], projection.s)
        return self.route_s[min(route_index, len(self.route_s) - 1)]

    def _required_clearance(self, track: TrackedCone) -> float:
        radius = clamp(
            0.5 * track.span + self.cfg.cone_radius_padding,
            self.cfg.cone_radius_min,
            self.cfg.cone_radius_max,
        )
        return self.cfg.vehicle_half_width + radius + self.cfg.safety_margin

    def _relevant_cones(
        self,
        route_index: int,
        pose: Tuple[float, float, float],
        now_s: float,
    ) -> Tuple[float, List[Tuple[TrackedCone, RouteProjection, float]]]:
        car_s = self._car_s(route_index, pose)
        relevant: List[Tuple[TrackedCone, RouteProjection, float]] = []
        for track in self.tracks:
            if track.hits < self.cfg.confirm_scans:
                continue
            if now_s - track.last_seen_s > self.cfg.track_timeout:
                continue
            projection = self._project_to_route(track.x, track.y, route_index)
            if projection is None:
                continue
            along = projection.s - car_s
            if not (self.cfg.front_min <= along <= self.cfg.horizon):
                continue
            if abs(projection.lateral) > self.cfg.lateral_limit:
                continue
            required = self._required_clearance(track)
            relevant.append((track, projection, required))
        return car_s, relevant

    # ------------------------------------------------------------ side / offset
    def _candidate_margin(
        self,
        offset: float,
        relevant: Sequence[Tuple[TrackedCone, RouteProjection, float]],
    ) -> float:
        if not relevant:
            return math.inf
        return min(abs(offset - projection.lateral) - required for _, projection, required in relevant)

    def set_boundary_cost_evaluator(
        self, evaluator: Optional[Callable[[float, float, float], float]]
    ) -> None:
        """Attach a soft boundary evaluator without making boundary a hard obstacle."""
        self._boundary_cost_evaluator = evaluator

    def _route_pose_at_s(self, query_s: float) -> Optional[Point3]:
        if not self.route or not self.route_s:
            return None
        if len(self.route) == 1:
            return self.route[0]
        q = clamp(float(query_s), self.route_s[0], self.route_s[-1])
        for i in range(len(self.route) - 1):
            s0 = self.route_s[i]
            s1 = self.route_s[i + 1]
            if q > s1 and i < len(self.route) - 2:
                continue
            x0, y0, yaw0 = self.route[i]
            x1, y1, yaw1 = self.route[i + 1]
            ds = max(1.0e-9, s1 - s0)
            t = clamp((q - s0) / ds, 0.0, 1.0)
            x = x0 + (x1 - x0) * t
            y = y0 + (y1 - y0) * t
            if math.hypot(x1 - x0, y1 - y0) > 1.0e-6:
                yaw = math.atan2(y1 - y0, x1 - x0)
            else:
                yaw = normalize_angle(yaw0 + normalize_angle(yaw1 - yaw0) * t)
            return (x, y, yaw)
        return self.route[-1]

    def _candidate_boundary_penalty(
        self,
        offset: float,
        car_s: float,
        event_end_s: float,
        now_s: float,
    ) -> float:
        """Evaluate finite boundary cost along a candidate lateral corridor.

        The score blends peak and mean cost so one dangerously close section matters, while
        a long mildly-close section is also discouraged. No value can make a candidate
        infeasible; cone clearance remains the only hard geometric constraint here.
        """
        if self._boundary_cost_evaluator is None or self.cfg.boundary_penalty_weight <= 0.0:
            return 0.0
        if not self.route_s:
            return 0.0
        start_s = clamp(car_s + 0.05, self.route_s[0], self.route_s[-1])
        end_s = clamp(max(start_s, event_end_s), self.route_s[0], self.route_s[-1])
        step = max(0.06, float(self.cfg.boundary_sample_step))
        values: List[float] = []
        q = start_s
        while q < end_s - 1.0e-6:
            route_pose = self._route_pose_at_s(q)
            if route_pose is not None:
                x, y, yaw = route_pose
                cx = x - math.sin(yaw) * offset
                cy = y + math.cos(yaw) * offset
                try:
                    value = float(self._boundary_cost_evaluator(cx, cy, now_s))
                except Exception:
                    value = 0.0
                values.append(clamp(value, 0.0, 1.0))
            q += step
        route_pose = self._route_pose_at_s(end_s)
        if route_pose is not None:
            x, y, yaw = route_pose
            cx = x - math.sin(yaw) * offset
            cy = y + math.cos(yaw) * offset
            try:
                value = float(self._boundary_cost_evaluator(cx, cy, now_s))
            except Exception:
                value = 0.0
            values.append(clamp(value, 0.0, 1.0))
        if not values:
            return 0.0
        peak = max(values)
        mean = sum(values) / len(values)
        return clamp(0.75 * peak + 0.25 * mean, 0.0, 1.0)

    def _best_on_side(
        self,
        side: int,
        relevant: Sequence[Tuple[TrackedCone, RouteProjection, float]],
        car_s: float,
        event_end_s: float,
        now_s: float,
    ) -> Tuple[Optional[float], float, float, float]:
        """Return the lowest-score cone-safe offset on one side.

        score = |offset| + boundary_penalty_weight * boundary_penalty.
        Thus a slightly wider open-side manoeuvre can beat a smaller but boundary-hugging
        manoeuvre, while boundary never converts an otherwise valid corridor to invalid.
        """
        best_bad_margin = -math.inf
        best_choice: Optional[float] = None
        best_choice_margin = -math.inf
        best_boundary_penalty = 0.0
        best_score = math.inf
        for magnitude in self.cfg.candidate_offsets:
            if magnitude > self.cfg.max_offset + 1.0e-9:
                continue
            offset = side * magnitude
            margin = self._candidate_margin(offset, relevant)
            best_bad_margin = max(best_bad_margin, margin)
            if margin < 0.0:
                continue
            boundary_penalty = self._candidate_boundary_penalty(
                offset, car_s, event_end_s, now_s
            )
            score = magnitude + self.cfg.boundary_penalty_weight * boundary_penalty
            if (
                best_choice is None
                or score < best_score - 1.0e-6
                or (abs(score - best_score) <= 1.0e-6 and margin > best_choice_margin)
            ):
                best_choice = offset
                best_choice_margin = margin
                best_boundary_penalty = boundary_penalty
                best_score = score
        if best_choice is None:
            return None, best_bad_margin, 0.0, math.inf
        return best_choice, best_choice_margin, best_boundary_penalty, best_score

    def _transition_length_for_offset(self, offset: float, steer_deg: float) -> float:
        """Approximate minimum quintic-lateral ramp length for an Ackermann steer cap.

        For d=D*q(s/L), quintic smoothstep q has peak |q''| ~= 5.7735.
        With moderate lateral slopes, curvature is approximately d'', so requiring
        kappa <= tan(delta)/wheelbase gives L >= sqrt(5.7735*D/kappa_max).
        """
        magnitude = abs(float(offset))
        if magnitude <= 1.0e-6:
            return 0.0
        steer = math.radians(max(1.0, abs(float(steer_deg))))
        kappa_max = math.tan(steer) / max(self.cfg.wheelbase, 1.0e-3)
        return math.sqrt(5.7735026919 * magnitude / max(kappa_max, 1.0e-6))

    def _make_plan_geometry(
        self,
        car_s: float,
        blocker_projections: Sequence[RouteProjection],
        offset: float,
    ) -> Tuple[float, float, float, float, str, float, float, float]:
        first_s = min(p.s for p in blocker_projections)
        last_s = max(p.s for p in blocker_projections)

        # Reach the requested lateral offset slightly before the first blocking cone.
        full_offset_s = max(car_s + 0.05, first_s - self.cfg.pre_cone_hold)
        available = max(0.05, full_offset_s - car_s)

        comfort_need = max(
            self.cfg.minimum_ramp_distance,
            self._transition_length_for_offset(offset, self.cfg.comfort_steer_deg),
        )
        emergency_need = max(
            self.cfg.minimum_emergency_ramp_distance,
            self._transition_length_for_offset(offset, self.cfg.emergency_steer_deg),
        )

        if available + 1.0e-6 >= comfort_need:
            # V25 EARLY AVOIDANCE: do not wait until the mathematically shortest comfort
            # ramp. Use most of the preview that is already available. This starts the
            # steering gently much earlier and reduces the large late steering correction.
            desired_long_ramp = max(
                comfort_need * max(1.0, self.cfg.comfort_ramp_scale),
                available * clamp(self.cfg.use_available_fraction, 0.0, 1.0),
            )
            ramp_length = min(available, desired_long_ramp)
            mode = "comfort"
            speed_limit = self.cfg.avoid_speed_limit
        elif available + 1.0e-6 >= emergency_need:
            # Use every metre available. This keeps requested curvature between the
            # comfort and emergency caps instead of forcing the old short ramp.
            ramp_length = available
            mode = "emergency"
            speed_limit = self.cfg.emergency_speed_limit
        else:
            # Late detection / very tight geometry: still use all available distance and
            # slow down strongly. MPPI retains full physical steering authority for safety.
            ramp_length = available
            mode = "critical"
            speed_limit = self.cfg.critical_speed_limit

        start_s = max(car_s, full_offset_s - ramp_length)
        ramp_end_s = full_offset_s
        actual_ramp = max(0.05, ramp_end_s - start_s)
        self.last_first_blocker_ahead = max(0.0, first_s - car_s)
        self.last_available_ramp = available
        self.last_comfort_ramp_need = comfort_need
        self.last_plan_start_ahead = max(0.0, start_s - car_s)

        # Returning to the nominal race line is deliberately gentler than going out.
        # This suppresses the large opposite steering input that used to excite cruise
        # oscillation immediately after a cone was passed.
        return_need = max(
            self.cfg.minimum_return_distance,
            self.cfg.return_distance_scale * comfort_need,
        )
        hold_end_s = last_s + self.cfg.hold_after_last_cone
        plan_end_s = hold_end_s + return_need
        return (
            start_s, ramp_end_s, hold_end_s, plan_end_s,
            mode, actual_ramp, return_need, speed_limit,
        )

    def update_decision(
        self,
        route_index: int,
        pose: Tuple[float, float, float],
        now_s: float,
    ) -> bool:
        """Update the route-anchored avoidance intention. Return True on material change.

        V25.1 keeps cone clearance as a hard candidate filter and folds finite boundary cost
        into candidate scoring before a left/right side is chosen. This prevents the old
        sequence "pick the smaller boundary-side offset first, then try to push it inward".
        """
        if not self.cfg.enabled or len(self.route) < 2:
            if self.active:
                self.reset_plan()
                return True
            return False

        previous = (
            self.active,
            self.side,
            self.target_offset,
            self.plan_start_s,
            self.ramp_end_s,
            self.hold_end_s,
            self.plan_end_s,
        )

        car_s, relevant = self._relevant_cones(route_index, pose, now_s)

        # A finished event is released by route progress, not by one missing scan.
        if self.active and car_s >= self.plan_end_s + 0.08:
            self.reset_plan()
            return True

        blockers = [
            item for item in relevant
            if abs(item[1].lateral) < item[2] + self.cfg.trigger_extra
        ]
        self.blocking_count = len(blockers)

        if not blockers:
            # Keep the existing fixed route-s profile until it naturally returns to zero.
            if self.active:
                self.last_reason = "active_profile_clear_ahead"
            return self._material_change(previous)

        blocker_projections = [item[1] for item in blockers]
        first_blocker_s = min(p.s for p in blocker_projections)
        event_end_s = max(p.s for p in blocker_projections) + self.cfg.hold_after_last_cone
        first_ahead = max(0.0, first_blocker_s - car_s)

        # Evaluate cone-safe candidates against ALL nearby cones, then add the finite
        # boundary preference. Boundary never makes a candidate infeasible.
        left_choice, left_margin, left_boundary, left_score = self._best_on_side(
            +1, relevant, car_s, event_end_s, now_s
        )
        right_choice, right_margin, right_boundary, right_score = self._best_on_side(
            -1, relevant, car_s, event_end_s, now_s
        )
        self.last_left_boundary_penalty = left_boundary
        self.last_right_boundary_penalty = right_boundary
        self.last_left_candidate_score = left_score
        self.last_right_candidate_score = right_score

        if self.active and self.side in (-1, 1):
            same = self.side
            other = -same
            if same > 0:
                same_choice, same_margin, same_boundary, same_score = (
                    left_choice, left_margin, left_boundary, left_score
                )
                other_choice, other_margin, other_boundary, other_score = (
                    right_choice, right_margin, right_boundary, right_score
                )
            else:
                same_choice, same_margin, same_boundary, same_score = (
                    right_choice, right_margin, right_boundary, right_score
                )
                other_choice, other_margin, other_boundary, other_score = (
                    left_choice, left_margin, left_boundary, left_score
                )

            if same_choice is not None:
                # Preserve V24/V25 no-shrink hysteresis when the current offset remains
                # cone-safe. Evaluate the *actual held offset* for boundary switching.
                held_offset = self.target_offset
                held_margin = self._candidate_margin(held_offset, relevant)
                if held_margin < 0.0:
                    # Geometry changed enough that the held offset is no longer cone-safe.
                    # Retarget immediately to the newly computed safe same-side corridor.
                    self.target_offset = same_choice
                    held_offset = same_choice
                    held_margin = same_margin
                    self.last_reason = "locked_side_retarget_safe"
                elif abs(same_choice) > abs(self.target_offset):
                    self.target_offset = same_choice
                    held_offset = same_choice
                    held_margin = same_margin
                    self.last_reason = "locked_side_grow"
                else:
                    self.last_reason = "locked_side"

                held_boundary = self._candidate_boundary_penalty(
                    held_offset, car_s, event_end_s, now_s
                )
                held_score = abs(held_offset) + self.cfg.boundary_penalty_weight * held_boundary

                # A new boundary observation may change the preferred side. Switch only
                # while there is still useful preview and only for a meaningful score win,
                # preventing boundary scan jitter from causing left/right steering hunting.
                if (
                    other_choice is not None
                    and first_ahead >= self.cfg.boundary_switch_min_ahead
                    and other_score + self.cfg.boundary_side_switch_bonus < held_score
                ):
                    self.side = other
                    self.target_offset = other_choice
                    self.last_min_margin = other_margin
                    self.last_selected_boundary_penalty = other_boundary
                    self.last_selected_candidate_score = other_score
                    self.last_reason = "boundary_cost_switch"
                else:
                    self.last_min_margin = held_margin
                    self.last_selected_boundary_penalty = held_boundary
                    self.last_selected_candidate_score = held_score
                    if held_boundary > 1.0e-3 and self.last_reason == "locked_side":
                        self.last_reason = "locked_side_boundary_hold"
            else:
                if other_choice is not None:
                    self.side = other
                    self.target_offset = other_choice
                    self.last_min_margin = other_margin
                    self.last_selected_boundary_penalty = other_boundary
                    self.last_selected_candidate_score = other_score
                    self.last_reason = "locked_side_unsafe_switch"
                else:
                    # No clean sampled corridor. Cone margin remains primary; boundary cost
                    # only breaks/softens close calls. The selected side may still cross a
                    # boundary because boundary is intentionally not a hard veto.
                    left_max = +self.cfg.max_offset
                    right_max = -self.cfg.max_offset
                    left_b = self._candidate_boundary_penalty(
                        left_max, car_s, event_end_s, now_s
                    )
                    right_b = self._candidate_boundary_penalty(
                        right_max, car_s, event_end_s, now_s
                    )
                    left_quality = left_margin - self.cfg.boundary_penalty_weight * left_b
                    right_quality = right_margin - self.cfg.boundary_penalty_weight * right_b
                    if left_quality >= right_quality:
                        self.side = +1
                        self.last_min_margin = left_margin
                        self.last_selected_boundary_penalty = left_b
                    else:
                        self.side = -1
                        self.last_min_margin = right_margin
                        self.last_selected_boundary_penalty = right_b
                    self.target_offset = self.side * self.cfg.max_offset
                    self.last_selected_candidate_score = (
                        abs(self.target_offset)
                        + self.cfg.boundary_penalty_weight * self.last_selected_boundary_penalty
                    )
                    self.last_reason = "no_clean_candidate_boundary_aware"

            # Extend the same route-anchored event when new cones appear farther ahead.
            (
                new_start, new_ramp, new_hold_end, new_plan_end,
                new_mode, new_ramp_len, new_return_len, new_speed_limit,
            ) = self._make_plan_geometry(car_s, blocker_projections, self.target_offset)

            if car_s < self.ramp_end_s and new_start < self.plan_start_s:
                self.plan_start_s = new_start
            self.ramp_end_s = max(self.ramp_end_s, new_ramp)
            self.last_ramp_length = max(self.last_ramp_length, new_ramp_len)
            self.last_return_length = max(self.last_return_length, new_return_len)

            severity = {"comfort": 0, "emergency": 1, "critical": 2}
            if severity.get(new_mode, 0) > severity.get(self.profile_mode, 0):
                self.profile_mode = new_mode
            self.recommended_speed_limit = min(
                x for x in (self.recommended_speed_limit, new_speed_limit) if x > 0.0
            ) if self.recommended_speed_limit > 0.0 else new_speed_limit

            if new_hold_end > self.hold_end_s + self.cfg.plan_extension_margin:
                self.hold_end_s = new_hold_end
                self.plan_end_s = max(self.plan_end_s, new_plan_end)
                self.last_reason += "_extend"
            else:
                self.plan_end_s = max(self.plan_end_s, self.hold_end_s + self.last_return_length)
            return self._material_change(previous)

        choices = []
        if left_choice is not None:
            choices.append((left_score, -left_margin, +1, left_choice, left_margin, left_boundary))
        if right_choice is not None:
            choices.append((right_score, -right_margin, -1, right_choice, right_margin, right_boundary))

        if choices:
            # Primary key is now total finite score, not merely |offset|. If boundary cost is
            # zero/stale, score collapses to |offset| and reproduces V25 behavior.
            mean_lateral = sum(item[1].lateral for item in blockers) / len(blockers)
            preferred_side = -1 if mean_lateral >= 0.0 else +1
            choices.sort(key=lambda item: (
                item[0], item[1], 0 if item[2] == preferred_side else 1
            ))
            score, _, side, offset, margin, boundary_penalty = choices[0]
            self.side = side
            self.target_offset = offset
            self.last_min_margin = margin
            self.last_selected_boundary_penalty = boundary_penalty
            self.last_selected_candidate_score = score
            self.last_reason = (
                "new_group_boundary_aware"
                if boundary_penalty > 1.0e-3 or left_boundary > 1.0e-3 or right_boundary > 1.0e-3
                else "new_group_minimum_offset"
            )
        else:
            # No cone-clean sampled corridor. Keep the softer boundary preference secondary
            # to cone margin instead of vetoing the boundary side.
            left_b = self._candidate_boundary_penalty(
                +self.cfg.max_offset, car_s, event_end_s, now_s
            )
            right_b = self._candidate_boundary_penalty(
                -self.cfg.max_offset, car_s, event_end_s, now_s
            )
            left_quality = left_margin - self.cfg.boundary_penalty_weight * left_b
            right_quality = right_margin - self.cfg.boundary_penalty_weight * right_b
            if left_quality >= right_quality:
                self.side = +1
                self.target_offset = +self.cfg.max_offset
                self.last_min_margin = left_margin
                self.last_selected_boundary_penalty = left_b
            else:
                self.side = -1
                self.target_offset = -self.cfg.max_offset
                self.last_min_margin = right_margin
                self.last_selected_boundary_penalty = right_b
            self.last_selected_candidate_score = (
                abs(self.target_offset)
                + self.cfg.boundary_penalty_weight * self.last_selected_boundary_penalty
            )
            self.last_reason = "new_group_no_clean_candidate_boundary_aware"

        self.active = True
        (
            self.plan_start_s,
            self.ramp_end_s,
            self.hold_end_s,
            self.plan_end_s,
            self.profile_mode,
            self.last_ramp_length,
            self.last_return_length,
            self.recommended_speed_limit,
        ) = self._make_plan_geometry(car_s, blocker_projections, self.target_offset)
        self.last_reason += "_" + self.profile_mode
        return True

    def _material_change(self, previous) -> bool:
        (
            old_active,
            old_side,
            old_offset,
            old_start,
            old_ramp,
            old_hold,
            old_end,
        ) = previous
        return (
            old_active != self.active
            or old_side != self.side
            or abs(old_offset - self.target_offset) >= self.cfg.offset_change_threshold
            or abs(old_start - self.plan_start_s) >= 0.08
            or abs(old_ramp - self.ramp_end_s) >= 0.08
            or abs(old_hold - self.hold_end_s) >= self.cfg.plan_extension_margin
            or abs(old_end - self.plan_end_s) >= self.cfg.plan_extension_margin
        )

    # --------------------------------------------------------------- path warp
    def _profile_offset(self, s: float) -> float:
        if not self.active:
            return 0.0
        if s <= self.plan_start_s or s >= self.plan_end_s:
            return 0.0
        if s < self.ramp_end_s:
            denom = max(self.ramp_end_s - self.plan_start_s, 1.0e-3)
            return self.target_offset * smoothstep01((s - self.plan_start_s) / denom)
        if s <= self.hold_end_s:
            return self.target_offset
        denom = max(self.plan_end_s - self.hold_end_s, 1.0e-3)
        return self.target_offset * (1.0 - smoothstep01((s - self.hold_end_s) / denom))

    def _densify_path(self, nominal: Sequence[Point3]) -> List[Point3]:
        """Resample only an active avoidance local Path at a short spatial step."""
        if len(nominal) < 2 or self.cfg.path_sample_step <= 1.0e-4:
            return list(nominal)
        out: List[Point3] = [nominal[0]]
        step = max(0.03, self.cfg.path_sample_step)
        for i in range(1, len(nominal)):
            x0, y0, yaw0 = nominal[i - 1]
            x1, y1, yaw1 = nominal[i]
            length = math.hypot(x1 - x0, y1 - y0)
            if length <= 1.0e-6:
                continue
            pieces = max(1, int(math.ceil(length / step)))
            dyaw = normalize_angle(yaw1 - yaw0)
            for j in range(1, pieces + 1):
                t = j / pieces
                out.append((
                    x0 + t * (x1 - x0),
                    y0 + t * (y1 - y0),
                    normalize_angle(yaw0 + t * dyaw),
                ))
        return out

    def deform_local_path(
        self,
        nominal: Sequence[Point3],
        route_index: int,
    ) -> List[Point3]:
        """Return the nominal points unchanged when idle, otherwise apply route-s offsets."""
        if not self.active or len(nominal) < 2 or len(self.route) < 2:
            return list(nominal)

        # Normal cruise spacing is untouched. Only an active avoidance Path is densified
        # so MPPI sees a smooth curve rather than 0.18 m-spaced lateral chords.
        working = self._densify_path(nominal)

        shifted: List[Point3] = []
        for i, point in enumerate(working):
            # The first pose is the current physical vehicle pose. Never move it sideways.
            if i == 0:
                shifted.append(point)
                continue
            projection = self._project_to_route(point[0], point[1], route_index)
            if projection is None:
                shifted.append(point)
                continue
            d = self._profile_offset(projection.s)
            if abs(d) < 1.0e-5:
                shifted.append(point)
                continue
            route_yaw = self.route[projection.segment_index][2]
            x = point[0] - math.sin(route_yaw) * d
            y = point[1] + math.cos(route_yaw) * d
            shifted.append((x, y, point[2]))

        # Recompute tangent yaw after the deformation. Keep current-pose yaw untouched.
        output: List[Point3] = []
        for i, point in enumerate(shifted):
            if i == 0:
                yaw = point[2]
            elif i < len(shifted) - 1:
                yaw = math.atan2(
                    shifted[i + 1][1] - shifted[i - 1][1],
                    shifted[i + 1][0] - shifted[i - 1][0],
                )
            else:
                yaw = math.atan2(
                    point[1] - shifted[i - 1][1],
                    point[0] - shifted[i - 1][0],
                )
            output.append((point[0], point[1], normalize_angle(yaw)))
        return output

    def status(self, route_index: int, pose: Tuple[float, float, float]) -> str:
        confirmed = sum(1 for t in self.tracks if t.hits >= self.cfg.confirm_scans)
        if not self.active:
            return f"IDLE tracks={len(self.tracks)} confirmed={confirmed}"
        car_s = self._car_s(route_index, pose)
        side = "L" if self.side > 0 else "R"
        first = "inf" if not math.isfinite(self.last_first_blocker_ahead) else f"{self.last_first_blocker_ahead:.2f}m"
        start_in = "inf" if not math.isfinite(self.last_plan_start_ahead) else f"{self.last_plan_start_ahead:.2f}m"
        left_score = "inf" if not math.isfinite(self.last_left_candidate_score) else f"{self.last_left_candidate_score:.2f}"
        right_score = "inf" if not math.isfinite(self.last_right_candidate_score) else f"{self.last_right_candidate_score:.2f}"
        selected_score = "inf" if not math.isfinite(self.last_selected_candidate_score) else f"{self.last_selected_candidate_score:.2f}"
        return (
            f"ACTIVE side={side} offset={self.target_offset:+.2f}m blockers={self.blocking_count} "
            f"first={first} start_in={start_in} available={self.last_available_ramp:.2f}m "
            f"comfort_need={self.last_comfort_ramp_need:.2f}m mode={self.profile_mode} "
            f"bL={self.last_left_boundary_penalty:.2f}/sL={left_score} "
            f"bR={self.last_right_boundary_penalty:.2f}/sR={right_score} "
            f"bSel={self.last_selected_boundary_penalty:.2f}/score={selected_score} "
            f"vmax={self.recommended_speed_limit:.2f} ramp={self.last_ramp_length:.2f}m "
            f"return={self.last_return_length:.2f}m s={car_s:.2f}/{self.plan_start_s:.2f}->"
            f"{self.ramp_end_s:.2f}->{self.hold_end_s:.2f}->{self.plan_end_s:.2f} "
            f"reason={self.last_reason}"
        )
