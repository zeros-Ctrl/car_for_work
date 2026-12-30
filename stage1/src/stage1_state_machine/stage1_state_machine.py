import math


class Stage1StartToWp1StateMachine:
    """Stage1: start -> WP1 while QR decoding runs in parallel."""

    name = "stage1_start_to_wp1"
    CRUISING_TO_WP1 = "cruising_to_wp1"
    WAITING_FOR_QR_RESULT = "waiting_for_qr_result"
    COMPLETE = "complete"

    def __init__(self) -> None:
        self.state = self.CRUISING_TO_WP1

    def enter(self, cruise, reason: str) -> None:
        cruise.course_stage = self.name
        self.state = self.CRUISING_TO_WP1
        cruise.get_logger().info(
            "[STAGE1] enter state=%s (%s); QR decoding is live in parallel"
            % (self.state, reason)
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
        cruise.qr_backup_requested = False
        self.state = self.COMPLETE
        cruise.get_logger().info(
            "[STAGE1] event=qr_decoded state=%s (%s); enter stage2 for mandatory backup"
            % (self.state, reason)
        )
        cruise.stage2.enter(cruise, "qr_decoded_before_stage2")

    def on_wp1_reached(self, cruise, pose_x: float, pose_y: float, anchor_dist: float) -> bool:
        if cruise.state.backup_done:
            return False

        if cruise.route_direction is not None:
            cruise.get_logger().info(
                "[STAGE1] reached WP1 with QR route ready: pose=(%.2f,%.2f) dist=%.3f; enter stage2 backup"
                % (pose_x, pose_y, anchor_dist)
            )
            self.state = self.COMPLETE
            cruise.stage2.enter(cruise, "wp1_reached_qr_ready")
            return True

        self.state = self.WAITING_FOR_QR_RESULT
        cruise.cancel_follow_goal()
        cruise.publish_cmd(0.0, 0.0)
        cruise.publish_backup_cmd(0.0, 0.0)
        cruise.maybe_retry_qr_process()
        now = cruise.now_sec()
        if now - cruise.last_qr_wait_log_s >= 1.0:
            cruise.get_logger().warn(
                "[STAGE1] reached WP1 but QR result is still pending; stop at WP1 and keep decoding"
            )
            cruise.last_qr_wait_log_s = now
        return True

    def tick(self, cruise, pose_x=None, pose_y=None, pose_yaw=None) -> bool:
        """Run the whole Start->WP1 state machine for one control cycle.

        Return True only when Stage1 must hold the vehicle at WP1 waiting for a real QR
        result or when it has just handed control to Stage2. Normal cruising to WP1
        returns False so the unchanged FollowPath / avoidance pipeline can continue.
        """
        if cruise.args.qr_enabled:
            cruise.maybe_retry_qr_process()

        if cruise.course_stage != self.name:
            return False
        if pose_x is None or pose_y is None:
            return False
        if cruise.state.next_anchor_index != 0 or cruise.state.backup_done:
            return False

        anchor = cruise.anchors[0]
        anchor_dist = math.hypot(anchor.x - pose_x, anchor.y - pose_y)
        if anchor_dist > anchor.arrive_radius:
            self.state = self.CRUISING_TO_WP1
            return False
        return self.on_wp1_reached(cruise, pose_x, pose_y, anchor_dist)
