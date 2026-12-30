#!/usr/bin/env python3
"""Finite soft-boundary penalty for the rolling FollowPath reference.

This module intentionally does NOT publish cmd_vel and does NOT mark a Nav2 costmap
cell lethal. The board/boundary scan is converted into mission-frame points and used
as a finite repulsive cost when shaping the short local Path. Therefore boundaries are
expensive to approach/cross, but remain traversable when no better line exists.

Cone safety remains higher priority. The caller may provide confirmed cone centres and
required clearances; any boundary-induced shift that would reduce cone clearance below
the required value is backed off automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, List, Optional, Sequence, Tuple


Point2 = Tuple[float, float]
Point3 = Tuple[float, float, float]
ConeGuard = Tuple[float, float, float]  # x, y, required centre clearance


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_angle(value: float) -> float:
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def smootherstep01(value: float) -> float:
    """Quintic 0..1 smootherstep with zero first/second derivative at both ends."""
    t = clamp(value, 0.0, 1.0)
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


@dataclass
class SoftBoundaryConfig:
    enabled: bool = True

    # Same lidar extrinsics as the cone scan path.
    lidar_x: float = -0.03
    lidar_y: float = 0.01
    lidar_yaw: float = 0.0

    # Observation handling.
    max_range: float = 2.60
    observation_timeout: float = 0.40
    point_spacing: float = 0.035

    # Finite "cost" profile. Cost never becomes lethal.
    influence_distance: float = 0.30
    core_distance: float = 0.06
    peak_cost: float = 180.0  # conceptual 0..252 scale; intentionally below lethal

    # Convert the finite penalty into a bounded reference-path inward bias.
    max_shift: float = 0.15
    start_ramp_distance: float = 0.24
    max_point_step: float = 0.05

    # Cone-priority line search: boundary shaping may not make a cone clearance unsafe.
    cone_guard_margin: float = 0.0


class SoftBoundaryPathShaper:
    def __init__(self, cfg: SoftBoundaryConfig):
        self.cfg = cfg
        self.points: List[Point2] = []
        self.last_scan_s = -math.inf
        self.last_min_path_distance = math.inf
        self.last_peak_cost_seen = 0.0
        self.last_max_shift_applied = 0.0
        self.last_active_points = 0

    def clear(self) -> None:
        self.points = []
        self.last_scan_s = -math.inf
        self.last_min_path_distance = math.inf
        self.last_peak_cost_seen = 0.0
        self.last_max_shift_applied = 0.0
        self.last_active_points = 0

    def update_scan(self, scan, mission_pose: Tuple[float, float, float], now_s: float) -> None:
        """Transform filtered board returns into vx-integrated mission coordinates."""
        if not self.cfg.enabled:
            return

        px, py, pyaw = mission_pose
        cy = math.cos(self.cfg.lidar_yaw)
        sy = math.sin(self.cfg.lidar_yaw)
        cw = math.cos(pyaw)
        sw = math.sin(pyaw)

        ranges = scan.ranges
        n = len(ranges)
        trig_key = (n, float(scan.angle_min), float(scan.angle_increment))
        if getattr(self, "_scan_trig_key", None) != trig_key:
            a0 = trig_key[1]
            da = trig_key[2]
            cos_fn = math.cos
            sin_fn = math.sin
            self._scan_cos = [cos_fn(a0 + i * da) for i in range(n)]
            self._scan_sin = [sin_fn(a0 + i * da) for i in range(n)]
            self._scan_trig_key = trig_key
        cos_tbl = self._scan_cos
        sin_tbl = self._scan_sin

        kept: List[Point2] = []
        prev_x = 0.0
        prev_y = 0.0
        has_prev = False
        max_range = min(float(scan.range_max), max(0.10, self.cfg.max_range))
        spacing_sq = self.cfg.point_spacing * self.cfg.point_spacing
        lx0 = self.cfg.lidar_x
        ly0 = self.cfg.lidar_y

        for i in range(n):
            value = ranges[i]
            if 0.04 <= value <= max_range:  # skips inf/NaN without trig calls
                lx = value * cos_tbl[i]
                ly = value * sin_tbl[i]
                bx = lx0 + cy * lx - sy * ly
                by = ly0 + sy * lx + cy * ly
                wx = px + cw * bx - sw * by
                wy = py + sw * bx + cw * by
                if not has_prev:
                    kept.append((wx, wy))
                    prev_x = wx
                    prev_y = wy
                    has_prev = True
                else:
                    dx = wx - prev_x
                    dy = wy - prev_y
                    if dx * dx + dy * dy >= spacing_sq:
                        kept.append((wx, wy))
                        prev_x = wx
                        prev_y = wy

        self.points = kept
        self.last_scan_s = now_s

    def is_fresh(self, now_s: float) -> bool:
        return bool(self.points) and now_s - self.last_scan_s <= self.cfg.observation_timeout

    def _nearest_boundary(self, x: float, y: float) -> Tuple[float, Optional[Point2]]:
        best_d2 = math.inf
        best = None
        for bx, by in self.points:
            dx = x - bx
            dy = y - by
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best = (bx, by)
        if best is None:
            return math.inf, None
        return math.sqrt(best_d2), best

    def cost_at_distance(self, distance: float) -> float:
        """Finite boundary penalty on a conceptual Nav2-like 0..252 scale."""
        influence = max(self.cfg.core_distance + 1.0e-3, self.cfg.influence_distance)
        core = clamp(self.cfg.core_distance, 0.0, influence - 1.0e-3)
        if distance >= influence:
            return 0.0
        if distance <= core:
            return clamp(self.cfg.peak_cost, 0.0, 252.0)
        u = (influence - distance) / (influence - core)
        return clamp(self.cfg.peak_cost, 0.0, 252.0) * smootherstep01(u)

    def normalized_cost_at_point(self, x: float, y: float, now_s: float) -> float:
        """Return the current finite boundary cost normalized to the 0..252 scale.

        V25.1 uses this in the cone-corridor *decision* layer. Returning zero when the
        observation is stale means the original V25 cone-only side selection is recovered
        exactly when no trustworthy boundary observation exists. The boundary remains soft:
        this function never reports collision / infeasibility, only a finite preference cost.
        """
        if not self.cfg.enabled or not self.is_fresh(now_s):
            return 0.0
        distance, nearest = self._nearest_boundary(float(x), float(y))
        if nearest is None or not math.isfinite(distance):
            return 0.0
        return clamp(self.cost_at_distance(distance) / 252.0, 0.0, 1.0)

    @staticmethod
    def _cone_safe(x: float, y: float, cone_guards: Sequence[ConeGuard], extra: float) -> bool:
        for cx, cy, required in cone_guards:
            if math.hypot(x - cx, y - cy) < max(0.0, required + extra):
                return False
        return True

    @staticmethod
    def _densify(points: Sequence[Point3], max_step: float) -> List[Point3]:
        if len(points) < 2 or max_step <= 0.0:
            return list(points)
        out: List[Point3] = [points[0]]
        for index in range(1, len(points)):
            ax, ay, ayaw = out[-1]
            bx, by, byaw = points[index]
            segment = math.hypot(bx - ax, by - ay)
            if segment <= max_step + 1.0e-9:
                out.append((bx, by, byaw))
                continue
            pieces = max(2, int(math.ceil(segment / max_step)))
            yaw_delta = normalize_angle(byaw - ayaw)
            for k in range(1, pieces + 1):
                t = k / pieces
                out.append((
                    ax + (bx - ax) * t,
                    ay + (by - ay) * t,
                    normalize_angle(ayaw + yaw_delta * t),
                ))
        return out

    def deform_path(
        self,
        nominal: Sequence[Point3],
        mission_pose: Tuple[float, float, float],
        now_s: float,
        cone_guards: Sequence[ConeGuard] = (),
    ) -> List[Point3]:
        """Apply a bounded inward bias proportional to finite boundary cost.

        The first pose is never moved. The inward direction for each nearest boundary
        point is defined toward the current vehicle position, which prevents a path point
        that has already crossed a line from being pushed farther outside.
        """
        self.last_min_path_distance = math.inf
        self.last_peak_cost_seen = 0.0
        self.last_max_shift_applied = 0.0
        self.last_active_points = 0

        if not self.cfg.enabled or len(nominal) < 2 or not self.is_fresh(now_s):
            return list(nominal)

        working = self._densify(nominal, max(0.03, self.cfg.max_point_step))
        car_x, car_y, _ = mission_pose

        shifted: List[Point3] = []
        accumulated = 0.0
        previous = (working[0][0], working[0][1])

        for i, point in enumerate(working):
            x, y, yaw = point
            if i == 0:
                shifted.append(point)
                continue

            accumulated += math.hypot(x - previous[0], y - previous[1])
            previous = (x, y)

            boundary_distance, nearest = self._nearest_boundary(x, y)
            self.last_min_path_distance = min(self.last_min_path_distance, boundary_distance)
            if nearest is None:
                shifted.append(point)
                continue

            cost = self.cost_at_distance(boundary_distance)
            self.last_peak_cost_seen = max(self.last_peak_cost_seen, cost)
            if cost <= 1.0e-6:
                shifted.append(point)
                continue

            # No discontinuous first chord: smoothly phase the boundary effect in.
            ramp = smootherstep01(
                accumulated / max(0.05, self.cfg.start_ramp_distance)
            )
            normalized_cost = cost / max(1.0, self.cfg.peak_cost)
            requested_shift = self.cfg.max_shift * normalized_cost * ramp
            if requested_shift <= 1.0e-5:
                shifted.append(point)
                continue

            bx, by = nearest
            inward_x = car_x - bx
            inward_y = car_y - by
            norm = math.hypot(inward_x, inward_y)
            if norm <= 1.0e-4:
                # Degenerate case: fall back to the opposite of point->boundary vector.
                inward_x = x - bx
                inward_y = y - by
                norm = math.hypot(inward_x, inward_y)
            if norm <= 1.0e-4:
                shifted.append(point)
                continue
            inward_x /= norm
            inward_y /= norm

            # Bias only laterally to the current reference tangent. This avoids changing
            # along-track spacing / goal distance just because a boundary was observed.
            # Choose the left/right normal whose dot product points toward the vehicle-
            # interior side inferred from the nearest boundary return.
            shift_x = -math.sin(yaw)
            shift_y = math.cos(yaw)
            if shift_x * inward_x + shift_y * inward_y < 0.0:
                shift_x = -shift_x
                shift_y = -shift_y

            # Cone safety has higher priority. Back off the soft-boundary shift until the
            # proposal is cone-safe. Because alpha=0 is the original cone-safe path, this
            # never converts a valid cone-avoidance reference into a collision reference.
            chosen_alpha = 0.0
            for alpha in (1.0, 0.75, 0.50, 0.25):
                sx = x + shift_x * requested_shift * alpha
                sy = y + shift_y * requested_shift * alpha
                if self._cone_safe(sx, sy, cone_guards, self.cfg.cone_guard_margin):
                    chosen_alpha = alpha
                    break

            applied = requested_shift * chosen_alpha
            if applied <= 1.0e-6:
                shifted.append(point)
                continue

            self.last_active_points += 1
            self.last_max_shift_applied = max(self.last_max_shift_applied, applied)
            shifted.append((x + shift_x * applied, y + shift_y * applied, yaw))

        # Preserve the proven cruise reference bit-for-bit when the boundary observation
        # is present but outside the active influence band. Densification is only visible
        # to MPPI when a non-zero soft shift was actually applied.
        if self.last_active_points == 0:
            return list(nominal)

        # Recompute tangent yaw after deformation. Keep current physical yaw on pose[0].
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

    def status(self, now_s: float) -> str:
        if not self.cfg.enabled:
            return "DISABLED"
        age = now_s - self.last_scan_s
        if not self.is_fresh(now_s):
            return f"IDLE points={len(self.points)} age={age:.2f}s"
        min_d = self.last_min_path_distance
        min_text = "inf" if not math.isfinite(min_d) else f"{min_d:.2f}m"
        mode = "ACTIVE" if self.last_active_points > 0 else "OBSERVED"
        return (
            f"{mode} scan_pts={len(self.points)} path_pts={self.last_active_points} "
            f"min_d={min_text} peak_cost={self.last_peak_cost_seen:.0f}/{self.cfg.peak_cost:.0f} "
            f"max_shift={self.last_max_shift_applied:.3f}m"
        )
