#!/usr/bin/env python3
"""Split raw LaserScan returns into cone obstacles and soft boundary returns."""

from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

# Compact tuple representation: (scan_index, x, y) avoids 4500 dataclass allocs/scan.
ScanPoint = Tuple[int, float, float]


def point_distance(a: ScanPoint, b: ScanPoint) -> float:
    return math.hypot(a[1] - b[1], a[2] - b[2])


def cluster_span(points: Iterable[ScanPoint]) -> float:
    it = iter(points)
    first = next(it, None)
    if first is None:
        return 0.0
    min_x = max_x = first[1]
    min_y = max_y = first[2]
    for _, x, y in it:
        if x < min_x:
            min_x = x
        elif x > max_x:
            max_x = x
        if y < min_y:
            min_y = y
        elif y > max_y:
            max_y = y
    return math.hypot(max_x - min_x, max_y - min_y)


def cluster_linearity_metrics(points: Sequence[ScanPoint]) -> Tuple[float, float]:
    """Compute (rms_perp_m, minor_to_major_ratio) via 2D PCA covariance eigenvalues.

    Rotation-invariant and resistant to single-point endpoint noise:
      - Straight board segments: small rms_perp_m and small minor_to_major_ratio.
      - Curved cone arcs: noticeably larger rms_perp_m and minor_to_major_ratio.
    """
    count = len(points)
    if count < 3:
        return math.inf, 1.0

    inv_n = 1.0 / count
    mean_x = sum(p[1] for p in points) * inv_n
    mean_y = sum(p[2] for p in points) * inv_n

    cxx = 0.0
    cxy = 0.0
    cyy = 0.0
    for _, x, y in points:
        dx = x - mean_x
        dy = y - mean_y
        cxx += dx * dx
        cxy += dx * dy
        cyy += dy * dy
    cxx *= inv_n
    cxy *= inv_n
    cyy *= inv_n

    trace = cxx + cyy
    diff = cxx - cyy
    disc = math.hypot(diff, 2.0 * cxy)
    lam_max = 0.5 * (trace + disc)
    lam_min = max(0.0, 0.5 * (trace - disc))
    if lam_max <= 1.0e-12:
        return 0.0, 1.0

    rms_perp_m = math.sqrt(lam_min)
    minor_to_major_ratio = math.sqrt(lam_min / lam_max)
    return rms_perp_m, minor_to_major_ratio


class ConeBoardScanFilter(Node):
    def __init__(self) -> None:
        super().__init__("cone_board_scan_filter")
        self.declare_parameter("input_topic", "/scan")
        self.declare_parameter("cone_scan_topic", "/scan_cones_costmap")
        self.declare_parameter("soft_boundary_scan_topic", "/scan_soft_boundary_observed")
        self.declare_parameter("debug_topic", "/cone_board_scan_filter/debug")
        self.declare_parameter("min_range", 0.05)
        self.declare_parameter("max_range", 3.6)
        self.declare_parameter("cluster_gap_m", 0.14)
        self.declare_parameter("cone_min_points", 2)
        self.declare_parameter("cone_max_points", 32)
        self.declare_parameter("cone_min_span_m", 0.03)
        self.declare_parameter("cone_max_span_m", 0.38)
        self.declare_parameter("board_min_span_m", 0.40)
        self.declare_parameter("cone_split_gap_m", 0.075)
        # Geometric linearity filter: reclassify short, dense, straight board fragments
        # that happen to fall within cone_max_span_m instead of treating them as hard cones.
        self.declare_parameter("linearity_filter_enabled", True)
        self.declare_parameter("linearity_min_points", 10)
        self.declare_parameter("linearity_min_span_m", 0.20)
        self.declare_parameter("linearity_max_rms_m", 0.015)
        self.declare_parameter("linearity_max_ratio", 0.10)
        self.declare_parameter("publish_hz_log", 1.0)

        self.min_range = float(self.get_parameter("min_range").value)
        self.max_range = float(self.get_parameter("max_range").value)
        self.cluster_gap_m = float(self.get_parameter("cluster_gap_m").value)
        self.cone_min_points = int(self.get_parameter("cone_min_points").value)
        self.cone_max_points = int(self.get_parameter("cone_max_points").value)
        self.cone_min_span_m = float(self.get_parameter("cone_min_span_m").value)
        self.cone_max_span_m = float(self.get_parameter("cone_max_span_m").value)
        self.board_min_span_m = float(self.get_parameter("board_min_span_m").value)
        self.cone_split_gap_m = float(self.get_parameter("cone_split_gap_m").value)
        self.linearity_filter_enabled = bool(self.get_parameter("linearity_filter_enabled").value)
        self.linearity_min_points = int(self.get_parameter("linearity_min_points").value)
        self.linearity_min_span_m = float(self.get_parameter("linearity_min_span_m").value)
        self.linearity_max_rms_m = float(self.get_parameter("linearity_max_rms_m").value)
        self.linearity_max_ratio = float(self.get_parameter("linearity_max_ratio").value)
        self.log_period = 1.0 / max(0.1, float(self.get_parameter("publish_hz_log").value))
        self.last_log_s = -math.inf

        # Cached trig lookup table keyed by (num_beams, angle_min, angle_increment).
        self._trig_key: tuple[int, float, float] | None = None
        self._cos_table: list[float] = []
        self._sin_table: list[float] = []

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.cone_pub = self.create_publisher(
            LaserScan, str(self.get_parameter("cone_scan_topic").value), qos
        )
        self.soft_pub = self.create_publisher(
            LaserScan, str(self.get_parameter("soft_boundary_scan_topic").value), qos
        )
        self.debug_pub = self.create_publisher(
            String, str(self.get_parameter("debug_topic").value), 10
        )
        self.create_subscription(
            LaserScan, str(self.get_parameter("input_topic").value), self.scan_callback, qos
        )
        self.get_logger().info(
            "V25+linearity cone/board filter ready: linearity=%s min_pts=%d min_span=%.2fm max_rms=%.3fm max_ratio=%.2f"
            % (
                "ON" if self.linearity_filter_enabled else "OFF",
                self.linearity_min_points,
                self.linearity_min_span_m,
                self.linearity_max_rms_m,
                self.linearity_max_ratio,
            )
        )

    def _get_trig_tables(self, n: int, angle_min: float, angle_inc: float) -> tuple[list[float], list[float]]:
        key = (n, angle_min, angle_inc)
        if self._trig_key != key:
            cos_fn = math.cos
            sin_fn = math.sin
            angles = [angle_min + i * angle_inc for i in range(n)]
            self._cos_table = [cos_fn(a) for a in angles]
            self._sin_table = [sin_fn(a) for a in angles]
            self._trig_key = key
        return self._cos_table, self._sin_table

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds / 1.0e9

    def is_straight_board_segment(self, cluster: Sequence[ScanPoint], span: float) -> bool:
        """Return True when a cluster is dense, wide enough, and geometrically straight."""
        if not self.linearity_filter_enabled:
            return False
        if len(cluster) < self.linearity_min_points or span < self.linearity_min_span_m:
            return False
        rms_perp_m, ratio = cluster_linearity_metrics(cluster)
        return rms_perp_m <= self.linearity_max_rms_m and ratio <= self.linearity_max_ratio

    def scan_callback(self, message: LaserScan) -> None:
        ranges = message.ranges
        n = len(ranges)
        cos_tbl, sin_tbl = self._get_trig_tables(
            n, float(message.angle_min), float(message.angle_increment)
        )
        min_r = self.min_range
        max_r = min(float(message.range_max), self.max_range)

        points: list[ScanPoint] = []
        append_pt = points.append
        for index in range(n):
            value = ranges[index]
            if min_r <= value <= max_r:  # also rejects NaN and +inf in C
                append_pt((index, value * cos_tbl[index], value * sin_tbl[index]))

        clusters = self.cluster_points(points)
        cone_indices: set[int] = set()
        soft_indices: set[int] = set()
        cone_count = 0
        board_count = 0
        split_cone_groups = 0
        linearity_reclassified = 0

        for cluster in clusters:
            span = cluster_span(cluster)

            # V25: try the stricter split FIRST, even when the total span still happens
            # to fit inside one legacy cone envelope. This avoids treating 2-3 adjacent
            # cone faces as one undersized obstacle.
            subclusters = self.cluster_points_with_gap(cluster, self.cone_split_gap_m)
            cone_subclusters = [
                sub for sub in subclusters
                if self.is_cone_cluster(sub, cluster_span(sub))
            ]
            if len(cone_subclusters) >= 2:
                split_cone_groups += 1
                cone_count += len(cone_subclusters)
                for sub in cone_subclusters:
                    cone_indices.update(point[0] for point in sub)
                continue

            if self.is_straight_board_segment(cluster, span):
                linearity_reclassified += 1
                board_count += 1
                soft_indices.update(point[0] for point in cluster)
                continue

            if self.is_cone_cluster(cluster, span):
                cone_count += 1
                cone_indices.update(point[0] for point in cluster)
                continue

            if self.is_board_cluster(cluster, span):
                board_count += 1
                soft_indices.update(point[0] for point in cluster)

        self.cone_pub.publish(self.masked_scan(message, cone_indices))
        self.soft_pub.publish(self.masked_scan(message, soft_indices))
        self.publish_debug(
            cone_count, board_count, len(points), len(clusters),
            split_cone_groups, linearity_reclassified,
        )

    def cluster_points(self, points: Sequence[ScanPoint]) -> list[list[ScanPoint]]:
        return self.cluster_points_with_gap(points, self.cluster_gap_m)

    @staticmethod
    def cluster_points_with_gap(points: Sequence[ScanPoint], gap_m: float) -> list[list[ScanPoint]]:
        clusters: list[list[ScanPoint]] = []
        active: list[ScanPoint] = []
        gap_sq = gap_m * gap_m
        prev_x = 0.0
        prev_y = 0.0
        has_prev = False
        for point in points:
            _, x, y = point
            if not has_prev:
                active.append(point)
                prev_x = x
                prev_y = y
                has_prev = True
            else:
                dx = x - prev_x
                dy = y - prev_y
                if dx * dx + dy * dy <= gap_sq:
                    active.append(point)
                else:
                    clusters.append(active)
                    active = [point]
                prev_x = x
                prev_y = y
        if active:
            clusters.append(active)
        return clusters

    def is_cone_cluster(self, cluster: Sequence[ScanPoint], span: float) -> bool:
        # V25: no hard upper point-count gate. A close cone can legitimately produce
        # >32 returns; geometry/span + linearity check is the safer discriminator.
        if (
            self.cone_min_points <= len(cluster)
            and self.cone_min_span_m <= span <= self.cone_max_span_m
        ):
            return not self.is_straight_board_segment(cluster, span)
        return False

    def is_board_cluster(self, cluster: Sequence[ScanPoint], span: float) -> bool:
        return (
            len(cluster) > self.cone_max_points
            or span >= self.board_min_span_m
            or self.is_straight_board_segment(cluster, span)
        )

    @staticmethod
    def masked_scan(source: LaserScan, keep_indices: set[int]) -> LaserScan:
        output = LaserScan()
        output.header = source.header
        output.angle_min = source.angle_min
        output.angle_max = source.angle_max
        output.angle_increment = source.angle_increment
        output.time_increment = source.time_increment
        output.scan_time = source.scan_time
        output.range_min = source.range_min
        output.range_max = source.range_max
        src_ranges = source.ranges
        out_ranges = [math.inf] * len(src_ranges)
        for index in keep_indices:
            out_ranges[index] = float(src_ranges[index])
        output.ranges = out_ranges
        output.intensities = list(source.intensities)
        return output

    def publish_debug(
        self, cone_count: int, board_count: int, finite_points: int, cluster_count: int,
        split_cone_groups: int, linearity_reclassified: int,
    ) -> None:
        now = self.now_s()
        if now - self.last_log_s < self.log_period:
            return
        self.last_log_s = now
        message = String()
        message.data = (
            f"cones={cone_count} soft_boundaries={board_count} "
            f"finite_points={finite_points} clusters={cluster_count} "
            f"dense_cone_groups={split_cone_groups} "
            f"linearity_reclassified={linearity_reclassified}"
        )
        self.debug_pub.publish(message)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ConeBoardScanFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
