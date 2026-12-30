class Stage3Wp9ToFinishStateMachine:
    """Stage3: after WP8, navigation continues while VLM runs in the background."""

    name = "stage3_wp9_to_finish"

    def enter(self, cruise, reason: str) -> None:
        if cruise.course_stage == self.name:
            return
        cruise.course_stage = self.name
        cruise.get_logger().info(
            "[STAGE3] enter post-WP8 cruise (%s); VLM may finish in background"
            % reason
        )
