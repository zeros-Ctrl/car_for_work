#!/usr/bin/env python3
"""Shared route data models, waypoint constants, and geometry helpers."""

import argparse
from dataclasses import dataclass
import math
from typing import List, Optional, Tuple
from nav_msgs.msg import Odometry
from rclpy.node import Node

def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def argparse_bool(value) -> bool:
    """Parse launch-friendly true/false strings without relying on flag-only argparse actions."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "enable", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disable", "disabled"}:
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {value!r}")


def yaw_from_odom(msg: Odometry) -> float:
    q = msg.pose.pose.orientation
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def quaternion_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    half = 0.5 * yaw
    return 0.0, 0.0, math.sin(half), math.cos(half)


def stamp_to_sec(msg: Odometry, node: Node) -> float:
    stamp = msg.header.stamp
    if stamp.sec == 0 and stamp.nanosec == 0:
        return node.get_clock().now().nanoseconds * 1.0e-9
    return float(stamp.sec) + float(stamp.nanosec) * 1.0e-9


@dataclass(frozen=True)
class Anchor:
    name: str
    x: float
    y: float
    arrive_radius: float = 0.25


@dataclass
class RoutePoint:
    x: float
    y: float
    yaw: float = 0.0
    anchor_index: Optional[int] = None
    hint: str = "straight"
    pass_radius: float = 0.40
    speed_gain: float = 1.0
    angular_gain: float = 1.0


@dataclass
class CruiseState:
    x: float
    y: float
    yaw: float
    vx: float = 0.0
    vyaw: float = 0.0
    odom_seen: bool = False
    last_odom_time: Optional[float] = None
    last_wall_time: Optional[float] = None
    yaw_offset: Optional[float] = None
    next_anchor_index: int = 0
    backup_until: Optional[float] = None
    backup_done: bool = False
    finished: bool = False


WP1 = Anchor("wp1", 4.50, 1.30)

# Even QR value -> counterclockwise.  This is the route used by V19, with the
# competition finish updated to WP14=(0.30, 0.20).
COUNTERCLOCKWISE_TAIL: List[Anchor] = [
    Anchor("wp2", 2.60, 1.70),
    Anchor("wp3", 2.30, 2.10),
    Anchor("wp4", 2.70, 3.00),
    Anchor("wp5", 3.20, 3.20),
    Anchor("wp6", 4.30, 3.50, arrive_radius=0.22),
    Anchor("wp7", 4.00, 4.30, arrive_radius=0.22),
    Anchor("wp8", 1.20, 4.30),
    Anchor("wp9", 0.70, 3.40),
    Anchor("wp10", 1.00, 3.30),
    Anchor("wp11", 2.30, 2.80),
    Anchor("wp12", 2.50, 2.00),
    Anchor("wp13", 1.00, 1.00),
    Anchor("finish", 0.50, 0.20, arrive_radius=0.20),
]

# Odd QR value -> clockwise.  WP2..WP14 are exactly the competition points
# supplied for the clockwise lap.
CLOCKWISE_TAIL: List[Anchor] = [
    Anchor("wp2", 2.60, 1.70),
    Anchor("wp3", 2.50, 2.10),
    Anchor("wp4", 2.30, 2.80),
    Anchor("wp5", 1.00, 3.30),
    Anchor("wp6", 0.70, 3.40),
    Anchor("wp7", 1.20, 4.30),
    Anchor("wp8", 4.00, 4.30),
    Anchor("wp9", 4.30, 3.50),
    Anchor("wp10", 3.20, 3.20),
    Anchor("wp11", 2.70, 3.00),
    Anchor("wp12", 2.50, 2.30),
    Anchor("wp13", 1.00, 1.00),
    Anchor("finish", 0.30, 0.20, arrive_radius=0.20),
]

VLM_WP_INDEX = 6   # zero-based global index: WP7; start camera/VLM side task
VLM_TRIGGER_WP_INDEX = 7  # zero-based global index: WP8; capture latest frame once


def dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def crossed_waypoint_plane(
    pose: Tuple[float, float],
    previous: Tuple[float, float],
    anchor: Tuple[float, float],
    lateral_limit_m: float,
) -> bool:
    segment_x = anchor[0] - previous[0]
    segment_y = anchor[1] - previous[1]
    segment_length = math.hypot(segment_x, segment_y)
    if segment_length <= 1.0e-6:
        return False
    relative_x = pose[0] - anchor[0]
    relative_y = pose[1] - anchor[1]
    along_track = (
        relative_x * segment_x + relative_y * segment_y
    ) / segment_length
    lateral = abs(
        relative_x * segment_y - relative_y * segment_x
    ) / segment_length
    return along_track >= 0.0 and lateral <= lateral_limit_m


def point_to_segment_distance(
    point: Tuple[float, float],
    start: Tuple[float, float],
    end: Tuple[float, float],
) -> float:
    segment_x = end[0] - start[0]
    segment_y = end[1] - start[1]
    length_squared = segment_x * segment_x + segment_y * segment_y
    if length_squared <= 1.0e-12:
        return dist(point, start)
    projection = clamp(
        (
            (point[0] - start[0]) * segment_x
            + (point[1] - start[1]) * segment_y
        )
        / length_squared,
        0.0,
        1.0,
    )
    closest = (
        start[0] + projection * segment_x,
        start[1] + projection * segment_y,
    )
    return dist(point, closest)


def distance_to_route(point: Tuple[float, float], route: List[RoutePoint]) -> float:
    if not route:
        return math.inf
    if len(route) == 1:
        return dist(point, (route[0].x, route[0].y))
    return min(
        point_to_segment_distance(
            point,
            (route[index].x, route[index].y),
            (route[index + 1].x, route[index + 1].y),
        )
        for index in range(len(route) - 1)
    )


def catmull_rom(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    t: float,
) -> Tuple[float, float]:
    t2 = t * t
    t3 = t2 * t
    return (
        0.5
        * (
            2.0 * p1[0]
            + (-p0[0] + p2[0]) * t
            + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
            + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
        ),
        0.5
        * (
            2.0 * p1[1]
            + (-p0[1] + p2[1]) * t
            + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
            + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
        ),
    )


def clamp_to_segment_bounds(
    xy: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    margin_m: float,
) -> Tuple[float, float]:
    min_x = min(p1[0], p2[0]) - margin_m
    max_x = max(p1[0], p2[0]) + margin_m
    min_y = min(p1[1], p2[1]) - margin_m
    max_y = max(p1[1], p2[1]) + margin_m
    return clamp(xy[0], min_x, max_x), clamp(xy[1], min_y, max_y)


def sample_catmull(
    points: List[Tuple[float, float]],
    step_m: float,
    overshoot_guard_m: float = 0.02,
) -> List[Tuple[float, float]]:
    if len(points) <= 1:
        return points[:]
    dense = [points[0]]
    for i in range(len(points) - 1):
        p0 = points[max(i - 1, 0)]
        p1 = points[i]
        p2 = points[i + 1]
        p3 = points[min(i + 2, len(points) - 1)]
        samples = max(2, int(math.ceil(dist(p1, p2) / step_m)))
        for j in range(1, samples + 1):
            xy = clamp_to_segment_bounds(
                catmull_rom(p0, p1, p2, p3, j / samples),
                p1,
                p2,
                overshoot_guard_m,
            )
            if dist(dense[-1], xy) >= 0.04:
                dense.append(xy)
    return dense
