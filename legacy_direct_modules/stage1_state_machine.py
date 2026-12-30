import math


class Stage1StartToWp1StateMachine:
    """Stage1: start -> WP1 while QR decoding runs in parallel."""

    name = "stage1_start_to_wp1"

    def enter(self, cruise, reason: str) -> None:
        cruise.course_stage = self.name
        cruise.get_logger().info(
            "[STAGE1] enter start->WP1 cruise (%s); QR decoding is live in parallel"
            % reason
        )

    def on_qr_decoded(self, cruise, reason: str) -> None:
        if not cruise.args.qr_enabled:
            return
        if cruise.course_stage != self.name:
            return
        if cruise.state.backup_done or cruise.state.backup_until is not None:
            return
        if cruise.state.next_anchor_index != 0:
            return
        cruise.qr_backup_requested = True
        cruise.get_logger().info(
            "[STAGE1] QR decoded (%s); request immediate direct backup"
            % reason
        )

    def start_requested_backup_if_ready(self, cruise) -> bool:
        if not cruise.qr_backup_requested:
            return False
        cruise.start_wp1_backup("qr_detected")
        return True

    def on_wp1_reached(self, cruise, pose_x: float, pose_y: float, anchor_dist: float) -> bool:
        if cruise.state.backup_done:
            return False
        cruise.get_logger().info(
            "[STAGE1] reached WP1: pose=(%.2f,%.2f) dist=%.3f; QR=%s; start backup"
            % (pose_x, pose_y, anchor_dist, cruise.route_direction or "pending")
        )
        cruise.start_wp1_backup("wp1_reached")
        return True

    def handle_backup(self, cruise) -> bool:
        if cruise.state.backup_until is None:
            return False

        now = cruise.now_sec()
        if now < cruise.state.backup_until:
            steer = math.radians(cruise.args.backup_steer_deg)
            cruise.publish_backup_cmd(cruise.args.backup_speed, steer)
            if now - cruise.last_backup_log_s >= 0.50:
                wz = cruise.cmd_angular_z(cruise.args.backup_speed, steer)
                cruise.get_logger().info(
                    "[STAGE1] backup ACTIVE direct: v=%.2f steer=%.1fdeg wz=%.2f remaining=%.2fs"
                    % (
                        cruise.args.backup_speed,
                        cruise.args.backup_steer_deg,
                        wz,
                        max(0.0, cruise.state.backup_until - now),
                    )
                )
                cruise.last_backup_log_s = now
            return True

        cruise.state.backup_until = None
        cruise.state.backup_done = True
        cruise.state.next_anchor_index = 1
        cruise.publish_backup_cmd(0.0, 0.0)
        cruise.publish_cmd(0.0, 0.0)
        cruise.waiting_for_qr_route = True
        cruise.get_logger().info(
            "[STAGE1] backup finished at pose=(%.2f, %.2f, %.1fdeg); QR route=%s"
            % (
                cruise.state.x,
                cruise.state.y,
                math.degrees(cruise.state.yaw),
                cruise.route_direction or "pending",
            )
        )
        cruise.maybe_activate_qr_route()
        return True
