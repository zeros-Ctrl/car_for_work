import math


VLM_WP_INDEX = 6
VLM_TRIGGER_WP_INDEX = 7


class Stage2Wp2ToWp8StateMachine:
    """Competition-safe Stage2: backup -> WP2 join -> fixed WP2->WP14 -> WP8.

    Design goals:
    1. Normal flow never rebuilds POST_BACKUP_JOIN repeatedly.
    2. WP2 completion (next_anchor_index >= 2) permanently prevents falling back
       into QR/WP2 activation during normal operation.
    3. If route/state corruption is detected, recover the route appropriate to
       the current mission phase instead of simply disabling navigation.
    """

    name = "stage2_wp2_to_wp8"

    BACKING_UP = "backing_up"
    WAITING_FOR_QR_ROUTE = "waiting_for_qr_route"
    JOINING_WP2 = "joining_wp2"
    CRUISING_TO_WP8 = "cruising_to_wp8"
    COMPLETE = "complete"

    # Recovery is deliberately rate-limited.  A broken route should be rebuilt,
    # but never at control-loop frequency.
    RECOVERY_RETRY_SEC = 0.50

    def __init__(self) -> None:
        self.state = self.BACKING_UP
        self.last_join_recovery_s = -math.inf
        self.last_main_recovery_s = -math.inf

    # ---------------------------------------------------------------- enter
    def enter(self, cruise, reason: str) -> None:
        if cruise.course_stage == self.name:
            return

        cruise.course_stage = self.name

        if not cruise.state.backup_done:
            self.state = self.BACKING_UP
            cruise.get_logger().info(
                "[STAGE2] enter state=%s (%s); QR route=%s, start mandatory backup first"
                % (self.state, reason, cruise.route_direction or "pending")
            )
            cruise.start_wp1_backup(reason)
            return

        if cruise.state.next_anchor_index >= 2:
            # WP2 has already been completed. Never return to QR->WP2 activation.
            self.state = self.CRUISING_TO_WP8
        elif cruise.post_backup_join_active:
            self.state = self.JOINING_WP2
        elif cruise.route_direction is None:
            self.state = self.WAITING_FOR_QR_ROUTE
        else:
            # Backup done + QR known + WP2 still pending.
            self.state = self.JOINING_WP2

        cruise.get_logger().info(
            "[STAGE2] enter state=%s (%s); avoidance remains active"
            % (self.state, reason)
        )

    # -------------------------------------------------------------- WP7/WP8
    def on_anchor_passed(self, cruise, anchor_index: int) -> None:
        if anchor_index == VLM_WP_INDEX and not cruise.vlm_started:
            cruise.get_logger().info(
                "[STAGE2] WP7 passed: start depth camera/VLM side task; continue to WP8"
            )
            cruise.start_vlm_process()
            return

        if anchor_index == VLM_TRIGGER_WP_INDEX:
            if cruise.vlm_started:
                cruise.publish_vlm_capture_trigger("wp8")

            cruise.stage3.enter(cruise, "wp8_passed")
            self.state = self.COMPLETE

    # --------------------------------------------------------------- backup
    def handle_backup(self, cruise) -> bool:
        if cruise.state.backup_until is None:
            return False

        self.state = self.BACKING_UP
        now = cruise.now_sec()

        if now < cruise.state.backup_until:
            steer = math.radians(cruise.args.backup_steer_deg)
            cruise.publish_backup_cmd(cruise.args.backup_speed, steer)

            if now - cruise.last_backup_log_s >= 0.50:
                wz = cruise.cmd_angular_z(cruise.args.backup_speed, steer)
                cruise.get_logger().info(
                    "[STAGE2] backup ACTIVE direct: "
                    "v=%.2f steer=%.1fdeg wz=%.2f remaining=%.2fs"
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

        # Release direct reverse before MPPI receives any new path.
        cruise.publish_backup_cmd(0.0, 0.0)
        cruise.publish_cmd(0.0, 0.0)

        cruise.get_logger().info(
            "[STAGE2] backup finished at pose=(%.2f, %.2f, %.1fdeg); QR route=%s"
            % (
                cruise.state.x,
                cruise.state.y,
                math.degrees(cruise.state.yaw),
                cruise.route_direction or "pending",
            )
        )

        return self.activate_route_after_backup(cruise)

    # ----------------------------------------------------- QR / WP2 activation
    def activate_route_after_backup(self, cruise) -> bool:
        """Wait for QR or ensure a valid POST_BACKUP_JOIN while WP2 is still pending.

        Normal operation:
            backup_done + next_anchor=1 + QR known
                -> build POST_BACKUP_JOIN once
                -> post_backup_join_active=True

        Recovery:
            if WP2 is still pending but the temporary join route disappeared,
            rebuild it from the *current pose* after a short retry cooldown.

        Critically, next_anchor_index >= 2 means WP2 is already complete and this
        function is permanently bypassed.
        """
        if not cruise.state.backup_done:
            return False

        # HARD MISSION-PROGRESS LATCH:
        # Once WP2 is complete, QR/WP2 activation must never run again.
        if cruise.state.next_anchor_index >= 2:
            cruise.waiting_for_qr_route = False
            if self.state != self.COMPLETE:
                self.state = self.CRUISING_TO_WP8
            return False

        # WP2 is still pending.
        cruise.state.next_anchor_index = 1

        if cruise.route_direction is None:
            self.state = self.WAITING_FOR_QR_ROUTE
            cruise.waiting_for_qr_route = True
            cruise.publish_cmd(0.0, 0.0)
            cruise.maybe_retry_qr_process()

            now = cruise.now_sec()
            if now - cruise.last_qr_wait_log_s >= 1.0:
                cruise.get_logger().warn(
                    "[STAGE2] backup finished but QR route is missing; "
                    "hold and keep decoding"
                )
                cruise.last_qr_wait_log_s = now

            return True

        cruise.waiting_for_qr_route = False

        # Healthy temporary route already exists: do nothing.
        if cruise.post_backup_join_active:
            self.state = self.JOINING_WP2
            return False

        now = cruise.now_sec()

        # If the fixed route claims to be active while WP2 is still marked pending,
        # repair the mission-progress variable instead of falling back to WP2 join.
        # This prevents an accidental next_anchor regression from recreating the
        # loop observed in competition logs.
        if getattr(cruise, "last_stage", "") == "main_cruise_fixed_wp2_wp14":
            cruise.get_logger().error(
                "[STAGE2][RECOVERY] next_anchor regressed to WP2 while fixed main "
                "route is already active; repair next_anchor_index=2"
            )
            cruise.state.next_anchor_index = 2
            self.state = self.CRUISING_TO_WP8
            return False

        # No active join route while WP2 is genuinely pending -> recover it.
        if now - self.last_join_recovery_s < self.RECOVERY_RETRY_SEC:
            cruise.publish_cmd(0.0, 0.0)
            return True

        self.last_join_recovery_s = now
        self.state = self.JOINING_WP2

        cruise.get_logger().warn(
            "[STAGE2][RECOVERY] WP2 still pending but POST_BACKUP_JOIN is missing; "
            "rebuild from current pose. QR=%s -> %s"
            % (
                str(cruise.qr_value) if cruise.qr_value is not None else "fixed_test",
                cruise.route_direction.upper(),
            )
        )

        cruise.build_post_backup_join_route()

        # Verify that the builder really produced a usable active join.
        route_ok = len(getattr(cruise, "route", [])) >= 2
        join_ok = bool(getattr(cruise, "post_backup_join_active", False))

        if not route_ok or not join_ok:
            cruise.get_logger().error(
                "[STAGE2][RECOVERY] POST_BACKUP_JOIN rebuild failed "
                "(route_ok=%s join_active=%s); stop briefly and retry"
                % (route_ok, join_ok)
            )
            cruise.publish_cmd(0.0, 0.0)
            return True

        cruise.force_follow_refresh()
        return False

    # -------------------------------------------------------------- WP2 join
    def tick_join_wp2(self, cruise, pose_x: float, pose_y: float) -> bool:
        """Complete/recover the temporary current-pose -> WP2 merge."""

        if not cruise.post_backup_join_active:
            return False

        # If WP2 is already marked complete but the temporary flag survived,
        # this is a stale flag, not a reason to go backwards in mission progress.
        if cruise.state.next_anchor_index >= 2:
            cruise.get_logger().error(
                "[STAGE2][RECOVERY] stale POST_BACKUP_JOIN flag after WP2 completion; "
                "keep forward mission progress and recover fixed main route if needed"
            )
            cruise.post_backup_join_active = False
            self.state = self.CRUISING_TO_WP8
            return self.ensure_fixed_main_route(cruise)

        # If an unexpected value below WP2 appears after backup, recover forward
        # to WP2 instead of abandoning the race.
        if cruise.state.next_anchor_index != 1:
            cruise.get_logger().error(
                "[STAGE2][RECOVERY] POST_BACKUP_JOIN active with invalid "
                "next_anchor=%d; repair next_anchor_index=1 and continue WP2 join"
                % cruise.state.next_anchor_index
            )
            cruise.state.next_anchor_index = 1

        self.state = self.JOINING_WP2

        joined, join_reason, radial, lateral = cruise._wp2_join_gate_satisfied(
            pose_x, pose_y
        )

        if not joined:
            return False

        cruise.get_logger().warn(
            "[STAGE2] POST_BACKUP_JOIN complete by %s: pose=(%.2f,%.2f) "
            "WP2_dist=%.3fm lateral=%.3fm; switch to fixed WP2->WP14 race route"
            % (join_reason, pose_x, pose_y, radial, lateral)
        )

        # Mission progress is latched BEFORE rebuilding the fixed route.
        # Therefore a later QR activation cannot legally return to WP2.
        cruise.post_backup_join_active = False
        cruise.state.next_anchor_index = 2
        self.state = self.CRUISING_TO_WP8

        cruise.build_fixed_main_route()
        cruise.force_follow_refresh()
        return True

    # --------------------------------------------------------- main recovery
    def ensure_fixed_main_route(self, cruise) -> bool:
        """Ensure WP2->WP14 route exists after WP2 has been completed.

        Returns True when this cycle is consumed by emergency recovery.
        """
        if cruise.state.next_anchor_index < 2:
            return False

        if self.state == self.COMPLETE:
            return False

        route = getattr(cruise, "route", [])
        anchor_route_index = getattr(cruise, "anchor_route_index", {})
        last_stage = getattr(cruise, "last_stage", "")

        # Current reference anchor should exist on the fixed route while Stage2
        # still owns WP3..WP8 progression.
        next_idx = cruise.state.next_anchor_index
        current_anchor_mapped = (
            next_idx > VLM_TRIGGER_WP_INDEX
            or next_idx in anchor_route_index
        )

        healthy = (
            len(route) >= 2
            and last_stage == "main_cruise_fixed_wp2_wp14"
            and current_anchor_mapped
        )

        if healthy:
            return False

        now = cruise.now_sec()

        # Do not thrash the planner if rebuilding itself fails.
        if now - self.last_main_recovery_s < self.RECOVERY_RETRY_SEC:
            cruise.publish_cmd(0.0, 0.0)
            return True

        self.last_main_recovery_s = now

        cruise.get_logger().error(
            "[STAGE2][RECOVERY] fixed WP2->WP14 route unhealthy: "
            "route_pts=%d last_stage=%s next_anchor=%d mapped=%s; "
            "rebuild fixed main route and continue race"
            % (
                len(route),
                last_stage or "none",
                next_idx,
                current_anchor_mapped,
            )
        )

        # Keep forward mission progress. Never decrement next_anchor_index.
        saved_next_anchor = max(2, int(cruise.state.next_anchor_index))

        cruise.post_backup_join_active = False
        self.state = self.CRUISING_TO_WP8
        cruise.build_fixed_main_route()

        # build_fixed_main_route resets route geometry/indexes but must not reset
        # logical mission progress to WP2.
        cruise.state.next_anchor_index = saved_next_anchor

        route_ok = len(getattr(cruise, "route", [])) >= 2
        map_ok = (
            saved_next_anchor > VLM_TRIGGER_WP_INDEX
            or saved_next_anchor in getattr(cruise, "anchor_route_index", {})
        )

        if not route_ok or not map_ok:
            cruise.get_logger().error(
                "[STAGE2][RECOVERY] fixed route rebuild still invalid "
                "(route_ok=%s anchor_map_ok=%s); stop briefly and retry"
                % (route_ok, map_ok)
            )
            cruise.publish_cmd(0.0, 0.0)
            return True

        cruise.force_follow_refresh()

        cruise.get_logger().warn(
            "[STAGE2][RECOVERY] fixed main route restored; "
            "resume from logical next_anchor=%d"
            % cruise.state.next_anchor_index
        )
        return False

    # ---------------------------------------------------------- WP3 -> WP8
    def tick_reference_waypoints(self, cruise) -> bool:
        """Advance WP3..WP8 reference events on the fixed main route only."""

        if cruise.post_backup_join_active:
            return False

        if cruise.state.next_anchor_index < 2:
            return False

        changed = False
        self.state = self.CRUISING_TO_WP8

        while cruise.state.next_anchor_index <= VLM_TRIGGER_WP_INDEX:
            if cruise.state.next_anchor_index >= len(cruise.anchors) - 1:
                break

            idx = cruise.state.next_anchor_index
            route_idx = cruise.anchor_route_index.get(idx)

            if route_idx is None or cruise.route_index < route_idx:
                break

            passed = cruise.anchors[idx]

            cruise.get_logger().info(
                "[STAGE2] route-passed %s %d/%d: "
                "route=%d >= anchor_route=%d (reference only, no gate)"
                % (
                    passed.name,
                    idx + 1,
                    len(cruise.anchors),
                    cruise.route_index,
                    route_idx,
                )
            )

            self.on_anchor_passed(cruise, idx)
            cruise.state.next_anchor_index += 1
            changed = True

            if idx == VLM_TRIGGER_WP_INDEX:
                break

        return changed

    # ---------------------------------------------------------------- tick
    def tick(self, cruise, pose_x=None, pose_y=None, pose_yaw=None) -> bool:
        """Strict competition ordering with phase-aware self-recovery.

        BACKUP
          -> QR wait if necessary
          -> current-pose POST_BACKUP_JOIN to WP2
          -> fixed WP2->WP14
          -> WP7 camera side task
          -> WP8 capture + Stage3

        Normal transitions never repeat. Genuine route/state corruption triggers
        a phase-appropriate rebuild instead of abandoning navigation.
        """
        if cruise.course_stage != self.name:
            return False

        # 1) Reverse always has highest priority.
        if self.handle_backup(cruise):
            return True

        # 2) Before WP2 completion, maintain QR + WP2 join.
        if cruise.state.next_anchor_index < 2:
            if self.activate_route_after_backup(cruise):
                return True

        if pose_x is None or pose_y is None:
            return False

        # 3) Temporary WP2 join owns the navigation stage exclusively.
        if cruise.post_backup_join_active:
            self.tick_join_wp2(cruise, pose_x, pose_y)
            return False

        # 4) After WP2, verify that the official fixed route exists.
        if cruise.state.next_anchor_index >= 2:
            if self.ensure_fixed_main_route(cruise):
                return True

        # 5) Normal fixed-route reference events.
        self.tick_reference_waypoints(cruise)
        return False
