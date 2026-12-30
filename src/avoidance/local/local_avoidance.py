#!/usr/bin/env python3
"""Route-anchored minimum-offset avoidance facade for Nav2 FollowPath + MPPI.

Composed from:
  - avoidance_models.py (data models, config, math helpers)
  - cone_tracker.py (secondary cluster split & multi-scan cone tracking)
  - corridor_planner.py (corridor selection, hysteresis, path deformation)
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple

from avoidance.local.avoidance_models import (
    AvoidanceConfig,
    Point3,
    RouteProjection,
    TrackedCone,
    clamp,
    normalize_angle,
    smoothstep01,
)
from avoidance.local.cone_tracker import ConeTrackerMixin
from avoidance.local.corridor_planner import CorridorPlannerMixin


class LocalAvoidancePlanner(ConeTrackerMixin, CorridorPlannerMixin):
    """Minimum-offset, side-locked avoidance planner over dense route coordinates."""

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

