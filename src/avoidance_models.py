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
