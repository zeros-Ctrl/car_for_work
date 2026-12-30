VLM_WP_INDEX = 6
VLM_TRIGGER_WP_INDEX = 7


class Stage2Wp2ToWp8StateMachine:
    """Stage2: WP2 -> WP8, starting VLM at WP7 and triggering capture at WP8."""

    name = "stage2_wp2_to_wp8"

    def enter(self, cruise, reason: str) -> None:
        if cruise.course_stage == self.name:
            return
        cruise.course_stage = self.name
        cruise.get_logger().info(
            "[STAGE2] enter WP2->WP8 cruise (%s); avoidance remains active"
            % reason
        )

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
