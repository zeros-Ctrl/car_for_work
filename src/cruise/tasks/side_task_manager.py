#!/usr/bin/env python3
"""QR and VLM subprocess lifecycle, result parsing, and WP8 trigger handling."""

import os
import re
import signal
import subprocess
import sys
import threading
from typing import Optional
from std_msgs.msg import String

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


class SideTaskManagerMixin:
    def _launch_process(self, label: str, launch_file: str) -> subprocess.Popen:
        path = os.path.expanduser(launch_file)
        cmd = ["ros2", "launch", path]
        self.get_logger().info("starting %s: %s" % (label, " ".join(cmd)))
        return subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )


    def start_qr_process(self) -> None:
        """Start/restart QR launch while the route value is still unknown.

        A QR launch exiting without a parsed integer is not a permanent mission
        failure.  V22 may relaunch it after qr_retry_delay until a valid odd/even
        value is captured.  If a previous QR process is still alive, do nothing.
        """
        if not self.args.qr_enabled:
            return
        if self.qr_value is not None:
            return
        with self.qr_lock:
            proc = self.qr_process
            if proc is not None and proc.poll() is None:
                return
            now = self.now_sec()
            if now - self.last_qr_start_s < max(0.0, self.args.qr_retry_delay):
                return
            self.qr_attempt += 1
            attempt = self.qr_attempt
            self.last_qr_start_s = now
            self.qr_process_done = False
            self.qr_exit_code = None
            try:
                proc = self._launch_process("QR", self.args.qr_launch_file)
            except Exception as error:
                self.get_logger().error(f"failed to start QR launch attempt={attempt}: {error}")
                self.qr_process = None
                self.qr_process_done = True
                self.qr_exit_code = -1
                return
            self.qr_process = proc
        self.get_logger().info(f"QR launch attempt={attempt} started")
        threading.Thread(
            target=self._watch_qr_process,
            args=(proc, attempt),
            name=f"qr_launch_watch_{attempt}",
            daemon=True,
        ).start()


    def maybe_retry_qr_process(self) -> None:
        """Keep QR acquisition alive until a route value is actually known."""
        if not self.args.qr_enabled:
            return
        if self.qr_value is not None:
            return
        proc = self.qr_process
        if proc is not None and proc.poll() is None:
            return
        # start_qr_process() itself applies the retry cooldown.
        self.start_qr_process()


    def _watch_qr_process(self, proc: subprocess.Popen, attempt: int) -> None:
        try:
            if proc.stdout is not None:
                for raw in proc.stdout:
                    # Preserve child launch output on the competition terminal.
                    sys.stdout.write("[QR] " + raw)
                    sys.stdout.flush()
                    value = self.parse_qr_value(raw)
                    if value is not None:
                        self.accept_qr_value(value, source=f"stdout/attempt{attempt}")
            code = proc.wait()
        except Exception as error:
            self.get_logger().error(f"QR launch watcher failed attempt={attempt}: {error}")
            code = -1
        with self.qr_lock:
            # Ignore stale watcher completion if a newer attempt is already active.
            if self.qr_process is proc:
                self.qr_exit_code = code
                self.qr_process_done = True
        if self.qr_value is None:
            self.get_logger().warn(
                f"QR launch attempt={attempt} exited code={code} without captured route value; will retry"
            )
        else:
            self.get_logger().info(
                f"QR launch attempt={attempt} exited code={code}; route value={self.qr_value} already captured"
            )


    @staticmethod
    def parse_qr_value(text: str) -> Optional[int]:
        """Extract the competition integer from real qr_bringup output.

        Important: ROS launch prefixes contain PIDs, timestamps and camera sizes, so
        never take the first arbitrary integer.  Prefer explicit result phrases from
        qr_wechat_once / voice_broadcast, then use a guarded keyword fallback.
        """
        # Strip common ANSI colour/control sequences before regex matching.
        line = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", text).strip()
        if not line:
            return None

        # Exact integer output is the cleanest possible contract.
        if re.fullmatch(r"[+-]?\d+", line):
            try:
                return int(line)
            except ValueError:
                return None

        # V22: explicit patterns observed on the competition robot, e.g.
        #   QR 解码成功 (crop+clahe): 6666
        #   qr msg: 6666
        #   speaking: 6666,逆时针
        explicit_patterns = (
            r"(?:\bQR\s*)?解码成功.*?[:：]\s*([+-]?\d+)\b",
            r"(?:\bQR\s*)?(?:解码结果|识别结果|识别到|二维码(?:结果|内容)?)"
            r".*?[:：=]\s*([+-]?\d+)\b",
            r"\bqr\s*(?:result|msg|value)\s*[:：=]\s*([+-]?\d+)\b",
            r"\bdecoded(?:\s+(?:qr|result|value))?.*?[:：=]\s*([+-]?\d+)\b",
            r"\bspeaking\s*[:：]\s*([+-]?\d+)\s*[,，]",
        )
        for pattern in explicit_patterns:
            m = re.search(pattern, line, flags=re.IGNORECASE)
            if m is not None:
                try:
                    return int(m.group(1))
                except ValueError:
                    pass

        # Guarded fallback for minor wording changes.  Only result-like lines are
        # eligible, and the final standalone integer is used so ROS prefix timestamps
        # and process IDs cannot become the route value.
        low = line.lower()
        keywords = (
            "qr result", "qr_result", "qr msg", "qr value", "qrcode", "decoded",
            "decode result", "二维码", "解码结果", "解码成功", "识别结果", "识别到",
            "结果", "内容",
        )
        if not any(k in low for k in keywords):
            return None
        nums = re.findall(r"(?<![\d.])([+-]?\d+)(?![\d.])", line)
        if not nums:
            return None
        try:
            return int(nums[-1])
        except ValueError:
            return None


    def qr_result_callback(self, msg: String) -> None:
        if not self.args.qr_enabled:
            return
        value = self.parse_qr_value(msg.data)
        if value is None:
            # Topic payloads are commonly just e.g. "3" but may contain prose.
            m = re.search(r"[+-]?\d+", msg.data)
            if m is not None:
                try:
                    value = int(m.group(0))
                except ValueError:
                    value = None
        if value is not None:
            self.accept_qr_value(value, source=self.args.qr_result_topic)


    def accept_qr_value(self, value: int, source: str) -> None:
        with self.qr_lock:
            if self.qr_value is not None:
                return
            self.qr_value = int(value)
            self.route_source = "qr_live"
            if self.qr_value % 2:
                self.route_direction = "clockwise"
                tail = CLOCKWISE_TAIL
            else:
                self.route_direction = "counterclockwise"
                tail = COUNTERCLOCKWISE_TAIL
            self.anchors = [WP1] + list(tail)
        self.get_logger().info(
            "QR ROUTE selected: value=%d (%s) -> %s, WP2=(%.2f,%.2f), WP7=(%.2f,%.2f), WP14=(%.2f,%.2f)"
            % (
                self.qr_value, source, self.route_direction.upper(),
                self.anchors[1].x, self.anchors[1].y,
                self.anchors[VLM_WP_INDEX].x, self.anchors[VLM_WP_INDEX].y,
                self.anchors[-1].x, self.anchors[-1].y,
            )
        )


    def start_vlm_process(self) -> None:
        """Launch VLM exactly once as a non-blocking side task.

        This function must never cancel FollowPath, publish a stop, wait for VLM,
        alter anchors, route_index/pursuit_index, or rebuild the route.  QR chooses
        the race direction; VLM has no navigation output.
        """
        if self.vlm_started:
            return
        self.vlm_started = True
        self.vlm_process_done = False
        try:
            self.vlm_process = self._launch_process("VLM", self.args.vlm_launch_file)
        except Exception as error:
            self.get_logger().error(f"failed to start VLM launch: {error}")
            self.vlm_process_done = True
            self.vlm_exit_code = -1
            return
        self.get_logger().info(
            "VLM started after WP7 as NON-BLOCKING side task; navigation continues unchanged"
        )
        threading.Thread(
            target=self._watch_vlm_process,
            name="vlm_launch_watch",
            daemon=True,
        ).start()


    def publish_vlm_capture_trigger(self, reason: str = "wp8") -> None:
        """Publish exactly one non-blocking request to snapshot the latest VLM frame."""
        if self.vlm_capture_triggered:
            return
        self.vlm_capture_triggered = True
        msg = String()
        msg.data = str(reason)
        self.vlm_trigger_pub.publish(msg)
        self.get_logger().info(
            "[VLM] capture trigger published: topic=%s reason=%s; navigation continues"
            % (self.args.vlm_trigger_topic, msg.data)
        )


    def _watch_vlm_process(self) -> None:
        proc = self.vlm_process
        if proc is None:
            return
        try:
            if proc.stdout is not None:
                for raw in proc.stdout:
                    sys.stdout.write("[VLM] " + raw)
                    sys.stdout.flush()
            code = proc.wait()
        except Exception as error:
            self.get_logger().error(f"VLM launch watcher failed: {error}")
            code = -1
        self.vlm_exit_code = code
        self.vlm_process_done = True
        self.get_logger().info(
            f"VLM launch exited code={code}; no navigation action is tied to this exit"
        )


    def maybe_activate_qr_route(self) -> bool:
        if not self.state.backup_done or not self.waiting_for_qr_route:
            return False
        if self.route_direction is None:
            # WP2 differs by QR parity, so we cannot safely choose a path yet. This is
            # only a temporary hold: keep/restart QR acquisition and resume immediately
            # when accept_qr_value() receives any valid integer.
            self.publish_cmd(0.0, 0.0)
            self.maybe_retry_qr_process()
            now = self.now_sec()
            if now - self.last_qr_wait_log_s >= 1.0:
                state = "running"
                proc = self.qr_process
                if proc is None or proc.poll() is not None:
                    state = "retry_pending"
                self.get_logger().warn(
                    "WP1 waiting TEMPORARILY for QR route result; qr_state=%s attempt=%d. "
                    "A valid integer will immediately activate WP2->WP14."
                    % (state, self.qr_attempt)
                )
                self.last_qr_wait_log_s = now
            return True
        self.waiting_for_qr_route = False
        self.state.next_anchor_index = 1
        if self.route_source == "fixed_test":
            self.get_logger().warn(
                "FIXED TEST route ready after WP1 backup: %s; enter POST_BACKUP_JOIN to WP2 (QR resources disabled)"
                % self.route_direction.upper()
            )
        else:
            self.get_logger().info(
                "QR route ready after WP1 backup: value=%d -> %s; enter POST_BACKUP_JOIN to WP2"
                % (self.qr_value, self.route_direction.upper())
            )
        self.build_post_backup_join_route()
        self.force_follow_refresh()
        return True


    def stop_child_launches(self) -> None:
        for label, proc in (("QR", self.qr_process), ("VLM", self.vlm_process)):
            if proc is None or proc.poll() is not None:
                continue
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except Exception as error:
                self.get_logger().warn(f"failed to stop {label} child launch: {error}")

