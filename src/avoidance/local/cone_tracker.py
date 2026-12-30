#!/usr/bin/env python3
"""Cone cluster splitting and multi-scan tracking mixin for LocalAvoidancePlanner."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from avoidance.local.avoidance_models import Point3, TrackedCone, clamp, normalize_angle


class ConeTrackerMixin:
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

        raw_clusters: List[List[Tuple[float, float]]] = []
        current: List[Tuple[float, float]] = []
        prev_x = 0.0
        prev_y = 0.0
        has_prev = False
        max_range = min(float(scan.range_max), self.cfg.horizon + 0.75)
        gap_sq = self.cfg.cluster_gap * self.cfg.cluster_gap
        lx0 = self.cfg.lidar_x
        ly0 = self.cfg.lidar_y

        for i in range(n):
            raw_range = ranges[i]
            if 0.04 <= raw_range <= max_range:  # skips inf/NaN without trig calls
                lx = raw_range * cos_tbl[i]
                ly = raw_range * sin_tbl[i]
                bx = lx0 + cy * lx - sy * ly
                by = ly0 + sy * lx + cy * ly
                point = (bx, by)
                if not has_prev:
                    current.append(point)
                    prev_x = bx
                    prev_y = by
                    has_prev = True
                else:
                    dx = bx - prev_x
                    dy = by - prev_y
                    if dx * dx + dy * dy <= gap_sq:
                        current.append(point)
                    else:
                        if current:
                            raw_clusters.append(current)
                        current = [point]
                    prev_x = bx
                    prev_y = by
            elif has_prev:
                if current:
                    raw_clusters.append(current)
                    current = []
                has_prev = False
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

