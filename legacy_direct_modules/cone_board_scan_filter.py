#!/usr/bin/env python3
"""Split raw LaserScan returns into cone obstacles and soft boundary returns."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String


@dataclass(frozen=True)
class ScanPoint:
    index: int
    angle: float
    range_m: float
    x: float
    y: float


def point_distance(a: ScanPoint, b: ScanPoint) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def cluster_span(points: Iterable[ScanPoint]) -> float:
    items = list(points)
    if not items:
        return 0.0
    min_x = min(point.x for point in items)
    max_x = max(point.x for point in items)
    min_y = min(point.y for point in items)
    max_y = max(point.y for point in items)
    return math.hypot(max_x - min_x, max_y - min_y)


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
        self.log_period = 1.0 / max(0.1, float(self.get_parameter("publish_hz_log").value))
        self.last_log_s = -math.inf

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
            "V25 cone/board filter ready: 2-point far cones + dense-cone secondary split -> hard cones; continuous boards -> soft boundary"
        )

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds / 1.0e9

    def scan_callback(self, message: LaserScan) -> None:
        points: list[ScanPoint] = []
        angle = float(message.angle_min)
        for index, value in enumerate(message.ranges):
            if math.isfinite(value) and self.min_range <= value <= min(message.range_max, self.max_range):
                points.append(
                    ScanPoint(
                        index=index,
                        angle=angle,
                        range_m=float(value),
                        x=float(value) * math.cos(angle),
                        y=float(value) * math.sin(angle),
                    )
                )
            angle += float(message.angle_increment)

        clusters = self.cluster_points(points)
        cone_indices: set[int] = set()
        soft_indices: set[int] = set()
        cone_count = 0
        board_count = 0

        split_cone_groups = 0
        for cluster in clusters:
            span = cluster_span(cluster)

            # V25: try the stricter split FIRST, even when the total span still happens
            # to fit inside one legacy cone envelope. This avoids treating 2-3 adjacent
            # cone faces as one undersized obstacle. A real single cone normally stays one
            # continuous subgroup at 0.075 m, while a dense cone row produces 2+ conelets.
            subclusters = self.cluster_points_with_gap(cluster, self.cone_split_gap_m)
            cone_subclusters = [
                sub for sub in subclusters
                if self.is_cone_cluster(sub, cluster_span(sub))
            ]
            if len(cone_subclusters) >= 2:
                split_cone_groups += 1
                cone_count += len(cone_subclusters)
                for sub in cone_subclusters:
                    cone_indices.update(point.index for point in sub)
                continue

            if self.is_cone_cluster(cluster, span):
                cone_count += 1
                cone_indices.update(point.index for point in cluster)
                continue

            if self.is_board_cluster(cluster, span):
                board_count += 1
                soft_indices.update(point.index for point in cluster)

        self.cone_pub.publish(self.masked_scan(message, cone_indices))
        self.soft_pub.publish(self.masked_scan(message, soft_indices))
        self.publish_debug(cone_count, board_count, len(points), len(clusters), split_cone_groups)

    def cluster_points(self, points: list[ScanPoint]) -> list[list[ScanPoint]]:
        return self.cluster_points_with_gap(points, self.cluster_gap_m)

    @staticmethod
    def cluster_points_with_gap(points: list[ScanPoint], gap_m: float) -> list[list[ScanPoint]]:
        clusters: list[list[ScanPoint]] = []
        active: list[ScanPoint] = []
        previous: ScanPoint | None = None
        for point in points:
            if previous is None or point_distance(previous, point) <= gap_m:
                active.append(point)
            else:
                if active:
                    clusters.append(active)
                active = [point]
            previous = point
        if active:
            clusters.append(active)
        return clusters

    def is_cone_cluster(self, cluster: list[ScanPoint], span: float) -> bool:
        # V25: no hard upper point-count gate. A close cone can legitimately produce
        # >32 returns; geometry/span is the safer discriminator. Point count remains a
        # minimum confidence gate only.
        return (
            self.cone_min_points <= len(cluster)
            and self.cone_min_span_m <= span <= self.cone_max_span_m
        )

    def is_board_cluster(self, cluster: list[ScanPoint], span: float) -> bool:
        return len(cluster) > self.cone_max_points or span >= self.board_min_span_m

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
        output.ranges = [
            float(value) if index in keep_indices else math.inf
            for index, value in enumerate(source.ranges)
        ]
        output.intensities = list(source.intensities)
        return output

    def publish_debug(
        self, cone_count: int, board_count: int, finite_points: int, cluster_count: int,
        split_cone_groups: int,
    ) -> None:
        now = self.now_s()
        if now - self.last_log_s < self.log_period:
            return
        self.last_log_s = now
        message = String()
        message.data = (
            f"cones={cone_count} soft_boundaries={board_count} "
            f"finite_points={finite_points} clusters={cluster_count} "
            f"dense_cone_groups={split_cone_groups}"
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
