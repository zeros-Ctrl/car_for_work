#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lightweight 2D web monitor for nav2_inertial_mppi_avoid.

Features:
  - Zero external pip dependencies (Python stdlib + ROS2 rclpy when live).
  - Server-Sent Events (/api/stream) at configurable Hz (~8 Hz default).
  - Auto-loads waypoints from src/cruise/common/mission_common.py when available.
  - Parses real LocalAvoidancePlanner.status() format (IDLE / ACTIVE ...).
  - Tracks live pose, speed-colored trail, live cones, timestamped cone map
    (supports recent-N-seconds sliding window & min-hits filter in UI),
    soft boundary returns, speed/steering, avoidance events, and filter debug.
  - Built-in --demo mode to preview/test on any PC without ROS2 or the robot.
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import math
import mimetypes
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
STATIC_DIR = SCRIPT_DIR / "static"

# Fallback competition route coordinates (auto-overridden from mission_common.py if present)
DEFAULT_START = (0.50, 0.20)
DEFAULT_WP1 = {"name": "wp1", "x": 4.50, "y": 1.30, "tag": "QR / BACKUP"}
DEFAULT_CCW_TAIL = [
    {"name": "wp2", "x": 2.60, "y": 1.70},
    {"name": "wp3", "x": 2.50, "y": 2.10},
    {"name": "wp4", "x": 2.70, "y": 3.00},
    {"name": "wp5", "x": 3.20, "y": 3.20},
    {"name": "wp6", "x": 4.30, "y": 3.50},
    {"name": "wp7", "x": 4.00, "y": 4.30, "tag": "VLM START"},
    {"name": "wp8", "x": 1.20, "y": 4.30, "tag": "VLM TRIG"},
    {"name": "wp9", "x": 0.70, "y": 3.40},
    {"name": "wp10", "x": 1.00, "y": 3.30},
    {"name": "wp11", "x": 2.30, "y": 2.80},
    {"name": "wp12", "x": 2.50, "y": 2.00},
    {"name": "wp13", "x": 1.00, "y": 1.00},
    {"name": "finish", "x": 0.30, "y": 0.20, "tag": "FINISH"},
]
DEFAULT_CW_TAIL = [
    {"name": "wp2", "x": 2.60, "y": 1.70},
    {"name": "wp3", "x": 2.50, "y": 2.10},
    {"name": "wp4", "x": 2.30, "y": 2.80},
    {"name": "wp5", "x": 1.00, "y": 3.30},
    {"name": "wp6", "x": 0.70, "y": 3.40},
    {"name": "wp7", "x": 1.20, "y": 4.30, "tag": "VLM START"},
    {"name": "wp8", "x": 4.00, "y": 4.30, "tag": "VLM TRIG"},
    {"name": "wp9", "x": 4.30, "y": 3.50},
    {"name": "wp10", "x": 3.20, "y": 3.20},
    {"name": "wp11", "x": 2.70, "y": 3.00},
    {"name": "wp12", "x": 2.50, "y": 2.30},
    {"name": "wp13", "x": 1.00, "y": 1.00},
    {"name": "finish", "x": 0.30, "y": 0.20, "tag": "FINISH"},
]


def _tag_anchor(name: str, idx: int, vlm_idx: Optional[int], vlm_trig_idx: Optional[int]) -> Optional[str]:
    if name == "wp1":
        return "QR / BACKUP"
    if name == "finish":
        return "FINISH"
    if vlm_idx is not None and idx == vlm_idx:
        return "VLM START"
    if vlm_trig_idx is not None and idx == vlm_trig_idx:
        return "VLM TRIG"
    return None


def load_routes_from_mission_common() -> Tuple[Dict[str, Any], str]:
    """Safely parse Anchor constants from src/cruise/common/mission_common.py via AST."""
    candidates = [
        SCRIPT_DIR.parent.parent / "src" / "cruise" / "common" / "mission_common.py",
        Path("/root/competition/nav2_inertial_mppi_avoid/src/cruise/common/mission_common.py"),
    ]
    target = next((p for p in candidates if p.is_file()), None)
    if target is None:
        start = {"name": "start", "x": DEFAULT_START[0], "y": DEFAULT_START[1], "tag": "START"}
        return {
            "start": start,
            "wp1": DEFAULT_WP1,
            "ccw": [start, DEFAULT_WP1] + DEFAULT_CCW_TAIL,
            "cw": [start, DEFAULT_WP1] + DEFAULT_CW_TAIL,
        }, "builtin"

    try:
        tree = ast.parse(target.read_text(encoding="utf-8"), str(target))
        consts: Dict[str, Any] = {}

        def eval_anchor(call: ast.Call) -> Optional[Dict[str, Any]]:
            if not (isinstance(call.func, ast.Name) and call.func.id == "Anchor" and len(call.args) >= 3):
                return None
            name = ast.literal_eval(call.args[0])
            x = float(ast.literal_eval(call.args[1]))
            y = float(ast.literal_eval(call.args[2]))
            return {"name": str(name), "x": x, "y": y}

        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                k = node.targets[0].id
                if k == "WP1" and isinstance(node.value, ast.Call):
                    a = eval_anchor(node.value)
                    if a:
                        consts[k] = a
                elif k in ("VLM_WP_INDEX", "VLM_TRIGGER_WP_INDEX"):
                    consts[k] = int(ast.literal_eval(node.value))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and isinstance(node.value, ast.List):
                k = node.target.id
                if k in ("COUNTERCLOCKWISE_TAIL", "CLOCKWISE_TAIL"):
                    items = []
                    for elt in node.value.elts:
                        if isinstance(elt, ast.Call):
                            a = eval_anchor(elt)
                            if a:
                                items.append(a)
                    consts[k] = items

        wp1 = consts.get("WP1")
        ccw_tail = consts.get("COUNTERCLOCKWISE_TAIL")
        cw_tail = consts.get("CLOCKWISE_TAIL")
        if not (wp1 and ccw_tail and cw_tail):
            raise ValueError("Missing WP1 or route tails")

        vlm_idx = consts.get("VLM_WP_INDEX", 6)
        vlm_trig_idx = consts.get("VLM_TRIGGER_WP_INDEX", 7)
        start = {"name": "start", "x": DEFAULT_START[0], "y": DEFAULT_START[1], "tag": "START"}
        wp1_tagged = dict(wp1, tag="QR / BACKUP")

        def decorate(tail: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            out = [start, wp1_tagged]
            for j, pt in enumerate(tail):
                item = dict(pt)
                tag = _tag_anchor(item["name"], j + 1, vlm_idx, vlm_trig_idx)
                if tag:
                    item["tag"] = tag
                out.append(item)
            return out

        return {
            "start": start,
            "wp1": wp1_tagged,
            "ccw": decorate(ccw_tail),
            "cw": decorate(cw_tail),
        }, str(target)
    except Exception as exc:
        print(f"[WEB_MONITOR] Failed to parse {target}: {exc}; using built-in defaults.")
        start = {"name": "start", "x": DEFAULT_START[0], "y": DEFAULT_START[1], "tag": "START"}
        return {
            "start": start,
            "wp1": DEFAULT_WP1,
            "ccw": [start, DEFAULT_WP1] + DEFAULT_CCW_TAIL,
            "cw": [start, DEFAULT_WP1] + DEFAULT_CW_TAIL,
        }, "builtin"


def parse_avoidance_status(text: str) -> Dict[str, Any]:
    """Parse real LocalAvoidancePlanner.status() strings and legacy key=value formats.

    Real formats from src/avoidance/local/corridor_planner.py:
      IDLE tracks=3 confirmed=1
      ACTIVE side=L offset=+0.18m blockers=1 first=1.10m start_in=0.25m ... mode=comfort ... vmax=0.65 ... reason=...
    """
    s = text.strip()
    upper = s.upper()
    info: Dict[str, Any] = {
        "active": False,
        "mode": "idle",
        "side": None,
        "offset": None,
        "blockers": None,
        "first": None,
        "vmax": None,
        "tracks": None,
        "confirmed": None,
        "reason": None,
    }
    if not s:
        return info

    m_tr = re.search(r"tracks=(\d+)", s)
    if m_tr:
        info["tracks"] = int(m_tr.group(1))
    m_cf = re.search(r"confirmed=(\d+)", s)
    if m_cf:
        info["confirmed"] = int(m_cf.group(1))

    if upper.startswith("IDLE") or "active=false" in s.lower() or "state=idle" in s.lower():
        return info

    m_mode = re.search(r"mode=([a-zA-Z_]+)", s)
    m_side = re.search(r"side=([A-Za-z]+)", s)
    m_off = re.search(r"offset=([+-]?\d+(?:\.\d+)?)m?", s)
    m_blk = re.search(r"blockers=(\d+)", s)
    m_first = re.search(r"first=([0-9.]+m|inf)", s)
    m_vmax = re.search(r"vmax=(\d+(?:\.\d+)?)", s)
    m_reason = re.search(r"reason=([a-zA-Z0-9_]+)", s)

    if upper.startswith("ACTIVE") or "active=true" in s.lower() or "active=1" in s.lower() or (
        m_mode and m_mode.group(1).lower() in ("comfort", "emergency", "critical")
    ):
        info["active"] = True
        info["mode"] = m_mode.group(1).lower() if m_mode else "active"
    if m_side:
        info["side"] = m_side.group(1)
    if m_off:
        info["offset"] = float(m_off.group(1))
    if m_blk:
        info["blockers"] = int(m_blk.group(1))
    if m_first:
        info["first"] = m_first.group(1)
    if m_vmax:
        info["vmax"] = float(m_vmax.group(1))
    if m_reason:
        info["reason"] = m_reason.group(1)
    return info


def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def yaw_from_quat(qx: float, qy: float, qz: float, qw: float) -> float:
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)


class MonitorState:
    """Thread-safe shared telemetry buffer and spatial cone/boundary cache."""

    def __init__(self, args: argparse.Namespace, mode: str, routes: Dict[str, Any], routes_source: str) -> None:
        self.lock = threading.Lock()
        self.args = args
        self.mode = mode
        self.routes = routes
        self.routes_source = routes_source
        self.start_wall = time.monotonic()

        self.align_ready = mode == "demo"
        self.raw_origin_x = 0.0
        self.raw_origin_y = 0.0
        self.raw_origin_yaw = 0.0
        self.anchor_x = args.start_x
        self.anchor_y = args.start_y
        self.anchor_yaw = math.radians(args.start_yaw_deg)

        self.last_raw_x = 0.0
        self.last_raw_y = 0.0
        self.last_raw_yaw = 0.0
        self.odom_seen = False

        self.x = args.start_x
        self.y = args.start_y
        self.yaw = math.radians(args.start_yaw_deg)
        self.vx = 0.0
        self.wz = 0.0
        self.cmd_v = 0.0
        self.cmd_wz = 0.0
        self.steer_deg = 0.0
        self.odom_ts = 0.0
        self.cmd_ts = 0.0
        self.scan_cone_ts = 0.0
        self.scan_board_ts = 0.0

        self.trail: List[List[float]] = []  # [x, y, speed, t]
        self.trail_distance = 0.0
        self.speed_history: collections.deque = collections.deque(maxlen=240)
        self.events: List[Dict[str, Any]] = []

        self.live_cones: List[List[float]] = []
        self.cone_map_cells: Dict[Tuple[int, int], List[float]] = {}  # [x, y, hits, last_t]
        self.live_boundaries: List[List[float]] = []
        self.boundary_map_cells: Dict[Tuple[int, int], List[float]] = {}

        self.avoidance_status = ""
        self.avoid_info: Dict[str, Any] = parse_avoidance_status("")
        self.last_avoid_active = False
        self.last_avoid_mode = "idle"
        self.last_avoid_side: Optional[str] = None
        self.scan_filter_debug = ""
        self.filter_counts: Dict[str, int] = {}

        self._trig_key: Optional[Tuple[int, float, float]] = None
        self._cos_tbl: List[float] = []
        self._sin_tbl: List[float] = []

        self.wheelbase = args.wheelbase
        self.lidar_x = args.lidar_x
        self.lidar_y = args.lidar_y
        self.lidar_yaw = math.radians(args.lidar_yaw_deg)
        self.max_scan_range = args.max_scan_range
        self.min_trail_step = args.trail_step
        self.max_trail_points = args.max_trail_points
        self.max_cone_cells = args.max_cone_cells
        self.max_boundary_cells = args.max_boundary_cells
        self.cell_size = 0.07
        self.boundary_cell_size = 0.08

        self.cone_map_dirty_ver = 0
        self.boundary_map_dirty_ver = 0
        self.reset_ver = 0

    def _elapsed(self) -> float:
        return round(time.monotonic() - self.start_wall, 2)

    def _transform_raw_pose(self, rx: float, ry: float, ryaw: float) -> Tuple[float, float, float]:
        if not self.align_ready or not self.args.align_to_start:
            return rx, ry, ryaw
        dx = rx - self.raw_origin_x
        dy = ry - self.raw_origin_y
        dyaw = normalize_angle(self.anchor_yaw - self.raw_origin_yaw)
        c = math.cos(dyaw)
        s = math.sin(dyaw)
        return (
            self.anchor_x + c * dx - s * dy,
            self.anchor_y + s * dx + c * dy,
            normalize_angle(ryaw + dyaw),
        )

    def align_now(self) -> None:
        with self.lock:
            if not self.odom_seen:
                return
            self.raw_origin_x = self.last_raw_x
            self.raw_origin_y = self.last_raw_y
            self.raw_origin_yaw = self.last_raw_yaw
            self.align_ready = True
            self.x = self.anchor_x
            self.y = self.anchor_y
            self.yaw = self.anchor_yaw
            self._clear_locked(reset_clock=False)

    def clear_history(self) -> None:
        with self.lock:
            self._clear_locked(reset_clock=True)

    def _clear_locked(self, reset_clock: bool) -> None:
        self.trail.clear()
        self.trail_distance = 0.0
        self.speed_history.clear()
        self.events.clear()
        self.live_cones.clear()
        self.cone_map_cells.clear()
        self.live_boundaries.clear()
        self.boundary_map_cells.clear()
        self.last_avoid_active = False
        self.last_avoid_mode = "idle"
        self.last_avoid_side = None
        self.cone_map_dirty_ver += 1
        self.boundary_map_dirty_ver += 1
        self.reset_ver += 1
        if reset_clock:
            self.start_wall = time.monotonic()

    def update_odom(self, rx: float, ry: float, ryaw: float, vx: float, wz: float, is_world_pose: bool = False) -> None:
        now = time.monotonic()
        with self.lock:
            self.last_raw_x = rx
            self.last_raw_y = ry
            self.last_raw_yaw = ryaw
            self.odom_seen = True

            if is_world_pose:
                x, y, yaw = rx, ry, ryaw
            else:
                if not self.align_ready and self.args.align_to_start:
                    self.raw_origin_x = rx
                    self.raw_origin_y = ry
                    self.raw_origin_yaw = ryaw
                    self.align_ready = True
                x, y, yaw = self._transform_raw_pose(rx, ry, ryaw)

            self.x = x
            self.y = y
            self.yaw = yaw
            self.vx = vx
            self.wz = wz
            self.odom_ts = now
            t = round(now - self.start_wall, 2)

            if not self.trail:
                self.trail.append([round(x, 3), round(y, 3), round(abs(vx), 2), t])
            else:
                lx, ly = self.trail[-1][0], self.trail[-1][1]
                d = math.hypot(x - lx, y - ly)
                if d >= self.min_trail_step:
                    self.trail_distance += d
                    self.trail.append([round(x, 3), round(y, 3), round(abs(vx), 2), t])
                    if len(self.trail) > self.max_trail_points:
                        self.trail.pop(0)

            self.speed_history.append([t, round(vx, 3), round(self.cmd_v, 3)])

    def update_cmd(self, v: float, wz: float, steer_rad: Optional[float] = None) -> None:
        with self.lock:
            self.cmd_v = v
            self.cmd_wz = wz
            if steer_rad is not None:
                self.steer_deg = math.degrees(steer_rad)
            elif abs(v) > 0.03:
                self.steer_deg = math.degrees(math.atan2(self.wheelbase * wz, abs(v)))
            else:
                self.steer_deg = 0.0
            self.cmd_ts = time.monotonic()

    def _get_trig(self, n: int, angle_min: float, angle_inc: float) -> Tuple[List[float], List[float]]:
        key = (n, angle_min, angle_inc)
        if self._trig_key != key:
            cos_fn = math.cos
            sin_fn = math.sin
            self._cos_tbl = [cos_fn(angle_min + i * angle_inc) for i in range(n)]
            self._sin_tbl = [sin_fn(angle_min + i * angle_inc) for i in range(n)]
            self._trig_key = key
        return self._cos_tbl, self._sin_tbl

    def update_scan_points(self, kind: str, ranges: List[float], angle_min: float, angle_inc: float, range_max: float) -> None:
        now = time.monotonic()
        with self.lock:
            if not self.odom_seen:
                return
            n = len(ranges)
            cos_tbl, sin_tbl = self._get_trig(n, angle_min, angle_inc)
            max_r = min(float(range_max), self.max_scan_range)
            cy = math.cos(self.lidar_yaw)
            sy = math.sin(self.lidar_yaw)
            cw = math.cos(self.yaw)
            sw = math.sin(self.yaw)
            px, py = self.x, self.y
            lx0, ly0 = self.lidar_x, self.lidar_y
            t = round(now - self.start_wall, 2)

            live: List[List[float]] = []
            min_sep = 0.04 if kind == "cone" else 0.06
            min_sep_sq = min_sep * min_sep
            prev_x = prev_y = 0.0
            has_prev = False

            for i in range(n):
                r = ranges[i]
                if 0.05 <= r <= max_r:
                    lx = r * cos_tbl[i]
                    ly = r * sin_tbl[i]
                    bx = lx0 + cy * lx - sy * ly
                    by = ly0 + sy * lx + cy * ly
                    wx = px + cw * bx - sw * by
                    wy = py + sw * bx + cw * by
                    if not has_prev or (wx - prev_x) ** 2 + (wy - prev_y) ** 2 >= min_sep_sq:
                        live.append([round(wx, 3), round(wy, 3)])
                        prev_x, prev_y = wx, wy
                        has_prev = True

            if kind == "cone":
                self.live_cones = live
                self.scan_cone_ts = now
                cs = self.cell_size
                for wx, wy in live:
                    ck = (int(math.floor(wx / cs)), int(math.floor(wy / cs)))
                    existing = self.cone_map_cells.get(ck)
                    if existing is None:
                        if len(self.cone_map_cells) >= self.max_cone_cells:
                            # Evict oldest cell instead of freezing the map
                            oldest_key = min(self.cone_map_cells, key=lambda k: self.cone_map_cells[k][3])
                            del self.cone_map_cells[oldest_key]
                        self.cone_map_cells[ck] = [wx, wy, 1, t]
                        self.cone_map_dirty_ver += 1
                    else:
                        hits = existing[2] + 1
                        alpha = 1.0 / min(hits, 10)
                        existing[0] = round(existing[0] * (1.0 - alpha) + wx * alpha, 3)
                        existing[1] = round(existing[1] * (1.0 - alpha) + wy * alpha, 3)
                        existing[2] = hits
                        existing[3] = t
                        self.cone_map_dirty_ver += 1
            else:
                self.live_boundaries = live
                self.scan_board_ts = now
                cs = self.boundary_cell_size
                for wx, wy in live:
                    ck = (int(math.floor(wx / cs)), int(math.floor(wy / cs)))
                    if ck not in self.boundary_map_cells and len(self.boundary_map_cells) < self.max_boundary_cells:
                        self.boundary_map_cells[ck] = [wx, wy]
                        self.boundary_map_dirty_ver += 1

    def update_world_obstacles(self, cones_xy: List[List[float]], boundaries_xy: List[List[float]]) -> None:
        now = time.monotonic()
        t = round(now - self.start_wall, 2)
        with self.lock:
            self.live_cones = [[round(x, 3), round(y, 3)] for x, y in cones_xy]
            self.live_boundaries = [[round(x, 3), round(y, 3)] for x, y in boundaries_xy]
            self.scan_cone_ts = now
            self.scan_board_ts = now
            cs = self.cell_size
            for wx, wy in self.live_cones:
                ck = (int(math.floor(wx / cs)), int(math.floor(wy / cs)))
                existing = self.cone_map_cells.get(ck)
                if existing is None:
                    self.cone_map_cells[ck] = [round(wx, 3), round(wy, 3), 1, t]
                else:
                    existing[2] += 1
                    existing[3] = t
                self.cone_map_dirty_ver += 1
            bcs = self.boundary_cell_size
            for wx, wy in self.live_boundaries:
                ck = (int(math.floor(wx / bcs)), int(math.floor(wy / bcs)))
                if ck not in self.boundary_map_cells and len(self.boundary_map_cells) < self.max_boundary_cells:
                    self.boundary_map_cells[ck] = [round(wx, 3), round(wy, 3)]
                    self.boundary_map_dirty_ver += 1

    def update_avoidance_status(self, text: str) -> None:
        with self.lock:
            self.avoidance_status = text
            info = parse_avoidance_status(text)
            self.avoid_info = info
            active = info["active"]
            mode = info["mode"]
            side = info["side"]
            off = info["offset"]
            first = info["first"]
            vmax = info["vmax"]

            t = self._elapsed()
            detail_parts = []
            if side:
                detail_parts.append(side)
            if off is not None:
                detail_parts.append(f"{off:+.2f}m")
            if first:
                detail_parts.append(f"d={first}")
            if vmax is not None:
                detail_parts.append(f"v≤{vmax:.2f}")
            detail = " ".join(detail_parts)

            if active and not self.last_avoid_active:
                kind = mode if mode in ("emergency", "critical") else "avoid"
                label = f"避障({mode}) {detail}".strip()
                self._add_event_locked(kind, label, t)
            elif active and mode in ("emergency", "critical") and mode != self.last_avoid_mode:
                self._add_event_locked(mode, f"升级 {mode} {detail}".strip(), t)
            elif active and side and self.last_avoid_side and side != self.last_avoid_side:
                self._add_event_locked("avoid", f"换边 {self.last_avoid_side}→{side} {detail}".strip(), t)
            elif not active and self.last_avoid_active:
                self._add_event_locked("clear", "避障结束", t)

            self.last_avoid_active = active
            self.last_avoid_mode = mode
            self.last_avoid_side = side

    def update_filter_debug(self, text: str) -> None:
        with self.lock:
            self.scan_filter_debug = text
            parsed: Dict[str, int] = {}
            for k, v in re.findall(r"([a-z_]+)=(\d+)", text):
                parsed[k] = int(v)
            if parsed:
                self.filter_counts = parsed

    def _add_event_locked(self, kind: str, text: str, t: float) -> None:
        if len(self.events) >= 300:
            self.events.pop(0)
        self.events.append({
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "t": t,
            "kind": kind,
            "text": text,
        })

    def snapshot(self, client_cone_ver: int = -1, client_board_ver: int = -1, include_full_trail: bool = False) -> Dict[str, Any]:
        now = time.monotonic()
        with self.lock:
            data: Dict[str, Any] = {
                "mode": self.mode,
                "t": round(now - self.start_wall, 2),
                "reset_ver": self.reset_ver,
                "odom_ok": self.odom_seen and (now - self.odom_ts) < 1.5,
                "cmd_ok": (now - self.cmd_ts) < 1.0,
                "cone_scan_ok": (now - self.scan_cone_ts) < 1.0,
                "board_scan_ok": (now - self.scan_board_ts) < 1.0,
                "pose": {
                    "x": round(self.x, 3),
                    "y": round(self.y, 3),
                    "yaw": round(self.yaw, 4),
                    "yaw_deg": round(math.degrees(self.yaw), 1),
                },
                "vx": round(self.vx, 3),
                "wz": round(self.wz, 3),
                "cmd_v": round(self.cmd_v, 3),
                "cmd_wz": round(self.cmd_wz, 3),
                "steer_deg": round(self.steer_deg, 1),
                "trail_distance": round(self.trail_distance, 2),
                "trail_count": len(self.trail),
                "live_cones": self.live_cones,
                "live_boundaries": self.live_boundaries,
                "avoid_active": self.avoid_info["active"],
                "avoid_mode": self.avoid_info["mode"],
                "avoid_info": self.avoid_info,
                "avoidance_status": self.avoidance_status,
                "scan_filter_debug": self.scan_filter_debug,
                "filter_counts": self.filter_counts,
                "events": self.events[-80:],
                "speed_history": list(self.speed_history)[-120:],
                "cone_ver": self.cone_map_dirty_ver,
                "board_ver": self.boundary_map_dirty_ver,
                "cone_total": len(self.cone_map_cells),
                "board_total": len(self.boundary_map_cells),
            }
            if include_full_trail:
                data["trail"] = self.trail
            else:
                data["trail_tail"] = self.trail[-8:] if self.trail else []
            if client_cone_ver != self.cone_map_dirty_ver:
                data["cone_map"] = [[v[0], v[1], v[2], v[3]] for v in self.cone_map_cells.values()]
            if client_board_ver != self.boundary_map_dirty_ver:
                data["boundary_map"] = list(self.boundary_map_cells.values())
            return data

    def export_run(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "mode": self.mode,
                "routes_source": self.routes_source,
                "trail_distance_m": round(self.trail_distance, 3),
                "trail": self.trail,
                "cone_map": [[v[0], v[1], v[2], v[3]] for v in self.cone_map_cells.values()],
                "boundary_map": list(self.boundary_map_cells.values()),
                "events": self.events,
                "routes": self.routes,
            }


def start_demo_thread(state: MonitorState) -> threading.Thread:
    """Offline simulation emitting the EXACT real LocalAvoidancePlanner.status() format."""
    ccw = state.routes["ccw"]
    route = [(p["x"], p["y"]) for p in ccw]
    sim_cones = [
        (2.30, 0.72),
        (3.55, 1.05),
        (2.72, 2.55),
        (3.80, 3.35),
        (2.65, 4.18),
        (1.65, 3.12),
        (1.65, 1.65),
    ]
    sim_boards: List[Tuple[float, float]] = []
    for k in range(36):
        sim_boards.append((0.15 + 4.65 * k / 35.0, 4.70))
        sim_boards.append((0.15 + 4.65 * k / 35.0, -0.05))
    for k in range(32):
        sim_boards.append((4.85, -0.05 + 4.75 * k / 31.0))
        sim_boards.append((0.10, -0.05 + 4.75 * k / 31.0))

    dense: List[Tuple[float, float]] = []
    for i in range(len(route) - 1):
        x0, y0 = route[i]
        x1, y1 = route[i + 1]
        steps = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.05))
        for k in range(steps):
            u = k / steps
            dense.append((x0 + (x1 - x0) * u, y0 + (y1 - y0) * u))
    dense.append(route[-1])

    def _run() -> None:
        idx = 0.0
        dt = 0.05
        prev_x, prev_y = dense[0]
        while True:
            i = int(idx)
            px, py = dense[i]
            j = min(i + 3, len(dense) - 1)
            yaw = math.atan2(dense[j][1] - py, dense[j][0] - px)

            near_cone = min(math.hypot(cx - px, cy - py) for cx, cy in sim_cones)
            if near_cone < 0.85:
                offset = 0.19 * math.sin((0.85 - near_cone) / 0.85 * math.pi)
                px += -math.sin(yaw) * offset
                py += math.cos(yaw) * offset
                target_v = 0.52 if near_cone < 0.48 else 0.65
                mode = "emergency" if near_cone < 0.48 else "comfort"
                state.update_avoidance_status(
                    f"ACTIVE side=L offset=+{offset:.2f}m blockers=1 first={near_cone:.2f}m "
                    f"start_in=0.20m available=0.90m comfort_need=0.80m mode={mode} "
                    f"bL=0.00/sL={offset:.2f} bR=0.00/sR=inf bSel=0.00/score={offset:.2f} "
                    f"vmax={target_v:.2f} ramp=0.60m return=0.72m s=1.00/1.10->1.70->2.00->2.72 reason=new_event"
                )
            else:
                target_v = 0.80
                state.update_avoidance_status("IDLE tracks=2 confirmed=1")

            vx = target_v
            wz = normalize_angle(yaw - math.atan2(py - prev_y, px - prev_x)) / dt if idx > 1 else 0.0
            wz = max(-2.5, min(2.5, wz))
            prev_x, prev_y = px, py

            state.update_odom(px, py, yaw, vx, wz, is_world_pose=True)
            state.update_cmd(vx, wz)

            vis_cones = [[cx, cy] for cx, cy in sim_cones if math.hypot(cx - px, cy - py) < 2.3]
            vis_boards = [[bx, by] for bx, by in sim_boards if math.hypot(bx - px, by - py) < 2.1]
            state.update_world_obstacles(vis_cones, vis_boards)
            state.update_filter_debug(
                f"cones={len(vis_cones)} soft_boundaries={1 if vis_boards else 0} "
                f"finite_points={len(vis_cones)*7 + len(vis_boards)} clusters={len(vis_cones)+1} "
                f"dense_cone_groups=0 linearity_reclassified={1 if vis_boards else 0}"
            )

            idx += (target_v * dt) / 0.05
            if idx >= len(dense):
                idx = 0.0
                time.sleep(1.0)
                state.clear_history()
            time.sleep(dt)

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return th


def start_ros2_thread(state: MonitorState, args: argparse.Namespace) -> threading.Thread:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import String

    class WebMonitorNode(Node):
        def __init__(self) -> None:
            super().__init__("web_track_monitor")
            scan_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(Odometry, args.odom_topic, self._odom_cb, 20)
            self.create_subscription(Twist, args.cmd_topic, self._cmd_cb, 10)
            self.create_subscription(LaserScan, args.cone_scan_topic, self._cone_cb, scan_qos)
            self.create_subscription(LaserScan, args.boundary_scan_topic, self._board_cb, scan_qos)
            self.create_subscription(String, args.avoidance_status_topic, self._avoid_cb, 10)
            self.create_subscription(String, args.filter_debug_topic, self._filter_cb, 10)
            self.get_logger().info(
                f"web_track_monitor ready: odom={args.odom_topic} cones={args.cone_scan_topic} routes={state.routes_source}"
            )

        def _odom_cb(self, msg: Odometry) -> None:
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            tw = msg.twist.twist
            state.update_odom(float(p.x), float(p.y), yaw_from_quat(q.x, q.y, q.z, q.w), float(tw.linear.x), float(tw.angular.z))

        def _cmd_cb(self, msg: Twist) -> None:
            state.update_cmd(float(msg.linear.x), float(msg.angular.z))

        def _cone_cb(self, msg: LaserScan) -> None:
            state.update_scan_points("cone", msg.ranges, float(msg.angle_min), float(msg.angle_increment), float(msg.range_max))

        def _board_cb(self, msg: LaserScan) -> None:
            state.update_scan_points("board", msg.ranges, float(msg.angle_min), float(msg.angle_increment), float(msg.range_max))

        def _avoid_cb(self, msg: String) -> None:
            state.update_avoidance_status(msg.data)

        def _filter_cb(self, msg: String) -> None:
            state.update_filter_debug(msg.data)

    def _spin() -> None:
        rclpy.init()
        node = WebMonitorNode()
        try:
            rclpy.spin(node)
        except Exception:
            pass
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()

    th = threading.Thread(target=_spin, daemon=True)
    th.start()
    return th


def make_handler(state: MonitorState, stream_hz: float):
    interval = 1.0 / max(1.0, min(20.0, stream_hz))
    routes_json = json.dumps(state.routes, ensure_ascii=False).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: bytes, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                body = (STATIC_DIR / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/routes":
                self._send_json(routes_json)
                return

            if path == "/api/export":
                body = json.dumps(state.export_run(), ensure_ascii=False).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="car_run_{time.strftime("%Y%m%d_%H%M%S")}.json"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/state":
                self._send_json(json.dumps(state.snapshot(include_full_trail=True), ensure_ascii=False).encode("utf-8"))
                return

            if path == "/api/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()

                sent_cone_ver = -1
                sent_board_ver = -1
                sent_reset_ver = -1
                try:
                    while True:
                        snap = state.snapshot(
                            client_cone_ver=sent_cone_ver,
                            client_board_ver=sent_board_ver,
                            include_full_trail=(sent_reset_ver != state.reset_ver),
                        )
                        sent_cone_ver = snap["cone_ver"]
                        sent_board_ver = snap["board_ver"]
                        sent_reset_ver = snap["reset_ver"]
                        msg = f"data: {json.dumps(snap, separators=(',', ':'), ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(msg)
                        self.wfile.flush()
                        time.sleep(interval)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            safe_rel = path.lstrip("/")
            candidate = (STATIC_DIR / safe_rel).resolve()
            if str(candidate).startswith(str(STATIC_DIR.resolve())) and candidate.is_file():
                body = candidate.read_bytes()
                ctype = mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(body))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/clear":
                state.clear_history()
                self._send_json(b'{"ok":true}')
                return
            if path == "/api/align":
                state.align_now()
                self._send_json(b'{"ok":true}')
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Lightweight 2D web monitor for nav2_inertial_mppi_avoid")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--hz", type=float, default=8.0, help="SSE push frequency (Hz)")
    p.add_argument("--demo", action="store_true", help="Run built-in simulated lap (no ROS2 required)")

    p.add_argument("--odom-topic", default="/odom_combined")
    p.add_argument("--cmd-topic", default="/cmd_vel_nav")
    p.add_argument("--cone-scan-topic", default="/scan_cones_costmap")
    p.add_argument("--boundary-scan-topic", default="/scan_soft_boundary_observed")
    p.add_argument("--avoidance-status-topic", default="/inertial_rpp_mppi/avoidance_status")
    p.add_argument("--filter-debug-topic", default="/cone_board_scan_filter/debug")

    p.add_argument("--align-to-start", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--start-x", type=float, default=DEFAULT_START[0])
    p.add_argument("--start-y", type=float, default=DEFAULT_START[1])
    p.add_argument("--start-yaw-deg", type=float, default=0.0)

    p.add_argument("--wheelbase", type=float, default=0.143)
    p.add_argument("--lidar-x", type=float, default=-0.03)
    p.add_argument("--lidar-y", type=float, default=0.01)
    p.add_argument("--lidar-yaw-deg", type=float, default=0.0)
    p.add_argument("--max-scan-range", type=float, default=3.6)

    p.add_argument("--trail-step", type=float, default=0.03)
    p.add_argument("--max-trail-points", type=int, default=4000)
    p.add_argument("--max-cone-cells", type=int, default=5000)
    p.add_argument("--max-boundary-cells", type=int, default=6000)
    return p


def main() -> None:
    args = build_parser().parse_args()
    routes, routes_source = load_routes_from_mission_common()
    mode = "demo" if args.demo else "live"
    state = MonitorState(args, mode=mode, routes=routes, routes_source=routes_source)

    print(f"[WEB_MONITOR] Routes loaded from: {routes_source}")
    if args.demo:
        print("[WEB_MONITOR] Starting in DEMO simulation mode (no ROS2 required)")
        start_demo_thread(state)
    else:
        print("[WEB_MONITOR] Starting in LIVE ROS2 mode")
        start_ros2_thread(state, args)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state, args.hz))
    print(f"[WEB_MONITOR] Open http://{args.host if args.host != '0.0.0.0' else '127.0.0.1'}:{args.port} (or http://<car-ip>:{args.port})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[WEB_MONITOR] Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
