class Stage3Wp9ToFinishStateMachine:
    """Stage3: after WP8, navigation continues while VLM runs in the background."""

    name = "stage3_wp9_to_finish"
    CRUISING_TO_FINISH = "cruising_to_finish"
    FINAL_APPROACH = "final_approach"
    FINISHED = "finished"

    def __init__(self) -> None:
        self.state = self.CRUISING_TO_FINISH

    def enter(self, cruise, reason: str) -> None:
        if cruise.course_stage == self.name:
            return
        cruise.course_stage = self.name
        self.state = self.CRUISING_TO_FINISH
        cruise.get_logger().info(
            "[STAGE3] enter state=%s (%s); VLM may finish in background"
            % (self.state, reason)
        )

    def tick_reference_waypoints(self, cruise) -> bool:
        changed = False
        while cruise.state.next_anchor_index < len(cruise.anchors) - 1:
            idx = cruise.state.next_anchor_index
            route_idx = cruise.anchor_route_index.get(idx)
            if route_idx is None or cruise.route_index < route_idx:
                break
            passed = cruise.anchors[idx]
            cruise.get_logger().info(
                "[STAGE3] route-passed %s %d/%d: route=%d >= anchor_route=%d "
                "(reference only, no gate)"
                % (passed.name, idx + 1, len(cruise.anchors), cruise.route_index, route_idx)
            )
            cruise.state.next_anchor_index += 1
            changed = True
        return changed

    def tick_finish(self, cruise, pose_x: float, pose_y: float) -> bool:
        if cruise.state.next_anchor_index != len(cruise.anchors) - 1:
            return False

        anchor = cruise.anchors[cruise.state.next_anchor_index]
        anchor_dist = ((anchor.x - pose_x) ** 2 + (anchor.y - pose_y) ** 2) ** 0.5
        now = cruise.now_sec()
        self.state = self.FINAL_APPROACH

        if cruise.finish_stage_started_s is None:
            cruise.finish_stage_started_s = now
            cruise.get_logger().info(
                "[STAGE3] FINAL APPROACH started: WP14=(%.2f, %.2f), "
                "soft_brake<=%.2fm at %.2fm/s, stop<=%.2fm, timeout=%.2fs"
                % (
                    anchor.x,
                    anchor.y,
                    cruise.args.finish_slow_radius,
                    cruise.args.finish_slow_speed,
                    cruise.args.finish_radius,
                    cruise.args.finish_timeout,
                )
            )

        if anchor_dist <= cruise.args.finish_radius:
            cruise.get_logger().info(
                "[STAGE3] FINISH STOP: target=(%.2f, %.2f), pose=(%.2f, %.2f), "
                "dist=%.3f <= %.3fm"
                % (anchor.x, anchor.y, pose_x, pose_y, anchor_dist, cruise.args.finish_radius)
            )
            cruise.finish(reason="wp14_stop_radius")
            self.state = self.FINISHED
            return True

        if anchor_dist <= cruise.args.finish_slow_radius:
            if not cruise.finish_brake_active:
                cruise.finish_brake_active = True
                cruise.set_finish_speed_limit(cruise.args.finish_slow_speed)
                cruise.get_logger().info(
                    "[STAGE3] WP14 SOFT BRAKE entered: dist=%.3fm <= %.3fm; Nav2 vmax=%.2fm/s"
                    % (
                        anchor_dist,
                        cruise.args.finish_slow_radius,
                        cruise.args.finish_slow_speed,
                    )
                )
            elif now - cruise.last_finish_brake_log_s >= 0.75:
                cruise.get_logger().info(
                    "[STAGE3] WP14 SOFT BRAKE active: dist=%.3fm, vmax=%.2fm/s, stop_at=%.2fm"
                    % (anchor_dist, cruise.args.finish_slow_speed, cruise.args.finish_radius)
                )
                cruise.last_finish_brake_log_s = now
        elif cruise.finish_brake_active:
            cruise.finish_brake_active = False
            cruise.clear_finish_speed_limit()
            cruise.get_logger().warn(
                "[STAGE3] WP14 SOFT BRAKE released: dist=%.3fm > %.3fm"
                % (anchor_dist, cruise.args.finish_slow_radius)
            )

        elapsed = now - cruise.finish_stage_started_s
        if cruise.args.finish_timeout > 0.0 and elapsed >= cruise.args.finish_timeout:
            cruise.get_logger().warn(
                "[STAGE3] FINISH optional timeout: elapsed=%.2fs >= %.2fs, remaining=%.3fm"
                % (elapsed, cruise.args.finish_timeout, anchor_dist)
            )
            cruise.finish(reason="optional_timeout")
            self.state = self.FINISHED
            return True
        return False

    def tick(self, cruise, pose_x: float, pose_y: float, pose_yaw=None) -> bool:
        if cruise.course_stage != self.name:
            return False
        self.tick_reference_waypoints(cruise)
        return self.tick_finish(cruise, pose_x, pose_y)
