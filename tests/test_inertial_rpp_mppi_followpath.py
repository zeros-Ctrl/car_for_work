#!/usr/bin/env python3

import importlib.util
import math
import sys
import types
import unittest
from pathlib import Path

import yaml
from builtin_interfaces.msg import Time


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
MODULE_PATH = SRC_DIR / "inertial_rpp_mppi_followpath.py"
PARAMS_PATH = ROOT_DIR / "config" / "nav2_params.yaml"
SPEC = importlib.util.spec_from_file_location("inertial_followpath", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class FakeLogger:
    def info(self, _message):
        pass

    def warn(self, _message):
        pass

    def error(self, _message):
        pass


class FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class PendingFuture:
    def done(self):
        return False


class CompletedFuture:
    def __init__(self, result):
        self.result_value = result

    def done(self):
        return True

    def result(self):
        return self.result_value


class RaisingFuture:
    def done(self):
        return True

    def result(self):
        raise RuntimeError("action transport failed")


class SendFuture(PendingFuture):
    def add_done_callback(self, callback):
        self.callback = callback


class FakeFollowClient:
    def __init__(self):
        self.goals = []

    def server_is_ready(self):
        return True

    def send_goal_async(self, goal):
        self.goals.append(goal)
        return SendFuture()


class AcceptedGoalHandle:
    accepted = True

    def get_result_async(self):
        return PendingFuture()


class FollowPathRegressionTests(unittest.TestCase):
    def test_nav2_goal_checker_yields_to_mission_waypoint_transition(self):
        parameters = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8"))

        tolerance = parameters["controller_server"]["ros__parameters"][
            "rolling_goal_checker"
        ]["xy_goal_tolerance"]
        self.assertEqual(tolerance, 0.20)

    def test_main_path_contains_all_remaining_anchors_and_ends_at_finish(self):
        node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
        node.state = MODULE.CruiseState(3.30, 0.50, 0.0)
        node.args = types.SimpleNamespace(
            dense_step=0.18,
            curvature_scan_points=8,
            sharp_yaw_delta=1.00,
            bend_yaw_delta=0.50,
            sharp_speed_gain=0.70,
            bend_speed_gain=0.85,
            sharp_angular_gain=1.25,
            bend_angular_gain=1.10,
            sharp_pass_radius=0.35,
            frame_id="odom_combined",
        )
        node.get_logger = lambda: FakeLogger()
        node.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(to_msg=lambda: Time())
        )
        node.extrapolated_pose = lambda: (3.25, 3.07, 1.09)

        node.build_route_from_pose(1, "main")
        path = node.build_local_path(3.25, 3.07)

        endpoint = path.poses[-1].pose.position
        finish = MODULE.ANCHORS[-1]
        self.assertEqual(
            set(node.anchor_route_index),
            set(range(1, len(MODULE.ANCHORS))),
        )
        self.assertAlmostEqual(endpoint.x, finish.x, places=2)
        self.assertAlmostEqual(endpoint.y, finish.y, places=2)

    def test_progressed_path_suffix_still_ends_at_finish(self):
        node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
        wp7 = MODULE.ANCHORS[6]
        node.state = MODULE.CruiseState(wp7.x, wp7.y, 0.0)
        node.args = types.SimpleNamespace(
            dense_step=0.18,
            curvature_scan_points=8,
            sharp_yaw_delta=1.00,
            bend_yaw_delta=0.50,
            sharp_speed_gain=0.70,
            bend_speed_gain=0.85,
            sharp_angular_gain=1.25,
            bend_angular_gain=1.10,
            sharp_pass_radius=0.35,
            frame_id="odom_combined",
        )
        node.get_logger = lambda: FakeLogger()
        node.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(to_msg=lambda: Time())
        )
        node.extrapolated_pose = lambda: (wp7.x, wp7.y, 0.0)

        node.build_route_from_pose(7, "main")
        node.route_index = node.anchor_route_index[7]
        path = node.build_local_path(wp7.x, wp7.y)

        endpoint = path.poses[-1].pose.position
        finish = MODULE.ANCHORS[-1]
        self.assertEqual(len(path.poses), 1 + len(node.route) - node.route_index)
        self.assertAlmostEqual(endpoint.x, finish.x, places=2)
        self.assertAlmostEqual(endpoint.y, finish.y, places=2)

    def test_soft_waypoint_pass_requires_crossing_within_lateral_corridor(self):
        previous = (0.0, 0.0)
        anchor = (1.0, 0.0)

        self.assertTrue(
            MODULE.crossed_waypoint_plane(
                (1.10, 0.50), previous, anchor, lateral_limit_m=0.55
            )
        )
        self.assertFalse(
            MODULE.crossed_waypoint_plane(
                (0.90, 0.00), previous, anchor, lateral_limit_m=0.55
            )
        )
        self.assertFalse(
            MODULE.crossed_waypoint_plane(
                (1.10, 0.56), previous, anchor, lateral_limit_m=0.55
            )
        )

    def test_continuous_route_progress_can_move_beyond_current_anchor(self):
        node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
        node.route = [MODULE.RoutePoint(float(i), 0.0) for i in range(6)]
        node.route_index = 0
        node.anchor_route_index = {1: 2}
        node.state = types.SimpleNamespace(next_anchor_index=1)
        node.args = types.SimpleNamespace(
            reacquire_window_points=8,
            path_skip_margin=0.03,
        )

        node.update_route_progress(5.0, 0.0)

        self.assertEqual(node.route_index, 5)

    def test_control_loop_updates_route_before_soft_pass_check(self):
        node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
        node.state = types.SimpleNamespace(
            finished=False,
            odom_seen=True,
            last_wall_time=10.0,
        )
        node.args = types.SimpleNamespace(odom_timeout=0.25)
        node.now_sec = lambda: 10.0
        node.update_follow_state = lambda: None
        node.handle_backup = lambda: False
        node.extrapolated_pose = lambda: (1.1, 0.5, 0.0)
        calls = []
        node.update_route_progress = lambda _x, _y: calls.append("progress")
        node.maybe_pass_anchor = lambda _x, _y: calls.append("pass") or True

        node.control_loop()

        self.assertEqual(calls, ["progress", "pass"])

    def test_soft_anchor_pass_keeps_continuous_route_and_active_goal(self):
        node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
        node.state = MODULE.CruiseState(0.0, 0.0, 0.0)
        node.state.next_anchor_index = 1
        node.state.backup_done = True
        node.route = [MODULE.RoutePoint(0.0, 0.0), MODULE.RoutePoint(1.0, 0.0)]
        original_route = node.route
        node.route_index = 0
        node.anchor_route_index = {1: 0, 2: 1}
        node.route_start = (0.0, 0.0)
        node.best_anchor_distance = math.inf
        node.force_next_follow_goal = False
        node.follow_retry_after_s = -math.inf
        node.args = types.SimpleNamespace(
            soft_pass_lateral=0.55,
            enable_wp1_backup=False,
        )
        node.get_logger = lambda: FakeLogger()
        rebuilds = []
        node.build_route_from_pose = lambda anchor, stage: rebuilds.append((anchor, stage))

        wp2 = MODULE.ANCHORS[1]
        self.assertTrue(node.maybe_pass_anchor(wp2.x, wp2.y))

        self.assertEqual(node.state.next_anchor_index, 2)
        self.assertIs(node.route, original_route)
        self.assertEqual(rebuilds, [])
        self.assertFalse(node.force_next_follow_goal)
        self.assertEqual(node.best_anchor_distance, math.inf)

    def test_wp1_without_backup_switches_to_full_main_route(self):
        node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
        node.state = MODULE.CruiseState(0.0, 0.0, 0.0)
        node.route = [MODULE.RoutePoint(0.0, 0.0)]
        node.route_index = 0
        node.anchor_route_index = {0: 0}
        node.route_start = (0.0, 0.0)
        node.best_anchor_distance = math.inf
        node.force_next_follow_goal = False
        node.follow_retry_after_s = -math.inf
        node.args = types.SimpleNamespace(
            soft_pass_lateral=0.55,
            enable_wp1_backup=False,
        )
        node.get_logger = lambda: FakeLogger()
        rebuilds = []
        node.build_route_from_pose = lambda anchor, stage: rebuilds.append((anchor, stage))

        wp1 = MODULE.ANCHORS[0]
        self.assertTrue(node.maybe_pass_anchor(wp1.x, wp1.y))

        self.assertEqual(node.state.next_anchor_index, 1)
        self.assertEqual(rebuilds, [(1, "main")])
        self.assertTrue(node.force_next_follow_goal)

    def test_wp1_backup_starts_reverse_immediately(self):
        node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
        node.state = MODULE.CruiseState(0.0, 0.0, 0.0)
        node.route = [MODULE.RoutePoint(0.0, 0.0)]
        node.route_index = 0
        node.anchor_route_index = {0: 0}
        node.route_start = (0.0, 0.0)
        node.best_anchor_distance = math.inf
        node.args = types.SimpleNamespace(
            soft_pass_lateral=0.55,
            enable_wp1_backup=True,
            backup_seconds=2.2,
            backup_speed=-0.55,
            backup_steer_deg=-20.0,
        )
        node.now_sec = lambda: 10.0
        node.get_logger = lambda: FakeLogger()
        node.cancel_follow_goal = lambda: None
        commands = []
        node.publish_cmd = lambda speed, yaw: commands.append((speed, yaw))

        wp1 = MODULE.ANCHORS[0]
        self.assertTrue(node.maybe_pass_anchor(wp1.x, wp1.y))

        commands.clear()
        self.assertTrue(node.handle_backup())
        self.assertEqual(
            commands,
            [(-0.55, math.radians(-20.0))],
        )

    def test_active_follow_goal_keeps_stable_path_without_forced_replan(self):
        node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
        node.follow_client = FakeFollowClient()
        node.follow_goal_handle = object()
        node.follow_result_future = PendingFuture()
        node.follow_request_future = None
        node.follow_goal_generation = 0
        node.follow_result_generation = 0
        node.force_next_follow_goal = False
        node.last_follow_goal_s = 0.0
        node.last_follow_result = "active"
        node.last_follow_log_s = 0.0
        node.route_index = 0
        node.route = [MODULE.RoutePoint(0.0, 0.0), MODULE.RoutePoint(1.0, 0.0)]
        node.args = types.SimpleNamespace(
            follow_goal_period=0.35,
            controller_id="InertialAvoidPath",
            goal_checker_id="rolling_goal_checker",
        )
        node.path_pub = FakePublisher()
        node.now_sec = lambda: 1.0
        node.get_logger = lambda: FakeLogger()
        path = MODULE.Path()
        path.poses = [MODULE.PoseStamped(), MODULE.PoseStamped()]
        node.build_local_path = lambda _x, _y: path

        node.maybe_send_follow_goal(0.0, 0.0)

        self.assertEqual(len(node.follow_client.goals), 0)

    def test_route_replans_only_after_sustained_deviation(self):
        node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
        node.route = [MODULE.RoutePoint(0.0, 0.0), MODULE.RoutePoint(2.0, 0.0)]
        node.route_index = 0
        node.anchor_route_index = {}
        node.state = types.SimpleNamespace(next_anchor_index=1)
        node.last_stage = "main"
        node.best_anchor_distance = math.inf
        node.deviation_since = None
        node.force_next_follow_goal = False
        node.follow_retry_after_s = 99.0
        node.args = types.SimpleNamespace(
            replan_deviation=0.35,
            replan_hold=0.30,
            soft_pass_lateral=0.55,
        )
        now = [10.0]
        node.now_sec = lambda: now[0]
        node.get_logger = lambda: FakeLogger()
        rebuilds = []
        node.build_route_from_pose = lambda anchor, stage: rebuilds.append((anchor, stage))
        node.cancel_follow_goal = lambda: None

        self.assertFalse(node.maybe_replan_for_deviation(1.0, 0.40))
        now[0] = 10.29
        self.assertFalse(node.maybe_replan_for_deviation(1.0, 0.40))
        now[0] = 10.31
        self.assertTrue(node.maybe_replan_for_deviation(1.0, 0.40))
        self.assertEqual(rebuilds, [(1, "main")])
        self.assertTrue(node.force_next_follow_goal)
        self.assertEqual(node.follow_retry_after_s, -math.inf)

    def test_deviation_ignores_spatially_close_route_already_traversed(self):
        node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
        node.route = [
            MODULE.RoutePoint(0.0, 0.0),
            MODULE.RoutePoint(1.0, 0.0),
            MODULE.RoutePoint(2.0, 0.0),
            MODULE.RoutePoint(2.0, 1.0),
            MODULE.RoutePoint(1.0, 1.0),
            MODULE.RoutePoint(0.0, 1.0),
        ]
        node.route_index = 3
        node.state = types.SimpleNamespace(next_anchor_index=2)
        node.last_stage = "main"
        node.deviation_since = None
        node.force_next_follow_goal = False
        node.follow_retry_after_s = -math.inf
        node.args = types.SimpleNamespace(
            replan_deviation=0.35,
            replan_hold=0.30,
            soft_pass_lateral=0.55,
        )
        node.now_sec = lambda: 10.0

        self.assertFalse(node.maybe_replan_for_deviation(1.0, 0.10))
        self.assertEqual(node.deviation_since, 10.0)

    def test_deviation_replan_skips_one_blocked_waypoint_already_progressed(self):
        node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
        node.route = [
            MODULE.RoutePoint(0.0, 0.0),
            MODULE.RoutePoint(1.0, 0.0),
            MODULE.RoutePoint(2.0, 0.0),
            MODULE.RoutePoint(3.0, 0.0),
        ]
        node.route_index = 2
        node.anchor_route_index = {1: 1, 2: 3}
        node.state = types.SimpleNamespace(next_anchor_index=1)
        node.last_stage = "main"
        node.best_anchor_distance = 0.60
        node.deviation_since = None
        node.force_next_follow_goal = False
        node.follow_retry_after_s = -math.inf
        node.args = types.SimpleNamespace(
            replan_deviation=0.35,
            replan_hold=0.30,
            soft_pass_lateral=0.55,
        )
        now = [10.0]
        node.now_sec = lambda: now[0]
        node.get_logger = lambda: FakeLogger()
        rebuilds = []
        node.build_route_from_pose = lambda anchor, stage: rebuilds.append((anchor, stage))

        self.assertFalse(node.maybe_replan_for_deviation(1.1, 0.60))
        now[0] = 10.31
        self.assertTrue(node.maybe_replan_for_deviation(1.1, 0.60))

        self.assertEqual(node.state.next_anchor_index, 2)
        self.assertEqual(rebuilds, [(2, "main")])
        self.assertEqual(node.best_anchor_distance, math.inf)

    def test_preempted_result_cannot_force_an_immediate_third_goal(self):
        node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
        node.follow_goal_handle = object()
        node.follow_result_future = CompletedFuture(types.SimpleNamespace(status=6))
        node.follow_request_future = PendingFuture()
        node.follow_goal_generation = 2
        node.follow_result_generation = 1
        node.force_next_follow_goal = False

        node.update_follow_state()

        self.assertIsNone(node.follow_goal_handle)
        self.assertIsNone(node.follow_result_future)
        self.assertFalse(node.force_next_follow_goal)

    def test_rejected_refresh_retries_without_publishing_stop(self):
        for active_goal in (False, True):
            with self.subTest(active_goal=active_goal):
                node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
                node.follow_goal_generation = 3
                node.follow_request_future = PendingFuture()
                node.follow_goal_handle = object() if active_goal else None
                node.follow_result_future = PendingFuture() if active_goal else None
                node.force_next_follow_goal = False
                node.last_follow_result = "active" if active_goal else "idle"
                node.args = types.SimpleNamespace(follow_goal_period=0.35)
                node.now_sec = lambda: 10.0
                commands = []
                node.publish_cmd = lambda speed, yaw: commands.append((speed, yaw))
                node.get_logger = lambda: FakeLogger()
                rejected = types.SimpleNamespace(accepted=False)

                node.follow_goal_response(CompletedFuture(rejected), generation=3)

                self.assertTrue(node.force_next_follow_goal)
                self.assertEqual(node.follow_retry_after_s, 10.35)
                self.assertEqual(commands, [])

    def test_rejected_refresh_retry_is_throttled(self):
        node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
        node.follow_client = FakeFollowClient()
        node.follow_goal_generation = 3
        node.follow_result_generation = 0
        node.follow_request_future = PendingFuture()
        node.follow_goal_handle = None
        node.follow_result_future = None
        node.force_next_follow_goal = False
        node.last_follow_goal_s = 10.0
        node.last_follow_log_s = 0.0
        node.last_follow_result = "idle"
        node.route_index = 0
        node.route = [MODULE.RoutePoint(0.0, 0.0), MODULE.RoutePoint(1.0, 0.0)]
        node.args = types.SimpleNamespace(
            follow_goal_period=0.35,
            controller_id="InertialAvoidPath",
            goal_checker_id="rolling_goal_checker",
        )
        now = [10.0]
        node.now_sec = lambda: now[0]
        node.publish_cmd = lambda _speed, _yaw: None
        node.get_logger = lambda: FakeLogger()
        node.path_pub = FakePublisher()
        path = MODULE.Path()
        path.poses = [MODULE.PoseStamped(), MODULE.PoseStamped()]
        node.build_local_path = lambda _x, _y: path

        node.follow_goal_response(
            CompletedFuture(types.SimpleNamespace(accepted=False)), generation=3
        )
        node.maybe_send_follow_goal(0.0, 0.0)
        now[0] = 10.34
        node.maybe_send_follow_goal(0.0, 0.0)
        self.assertEqual(len(node.follow_client.goals), 0)

        now[0] = 10.35
        node.maybe_send_follow_goal(0.0, 0.0)
        self.assertEqual(len(node.follow_client.goals), 1)

    def test_pending_response_cannot_overwrite_newer_refresh(self):
        for accepted in (False, True):
            with self.subTest(accepted=accepted):
                node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
                node.follow_goal_generation = 3
                node.follow_request_future = PendingFuture()
                node.follow_goal_handle = None
                node.follow_result_future = None
                node.force_next_follow_goal = True
                node.follow_retry_after_s = -math.inf
                node.last_follow_result = "idle"
                node.args = types.SimpleNamespace(follow_goal_period=0.35)
                node.now_sec = lambda: 10.0
                node.get_logger = lambda: FakeLogger()
                handle = (
                    AcceptedGoalHandle()
                    if accepted
                    else types.SimpleNamespace(accepted=False)
                )

                node.follow_goal_response(CompletedFuture(handle), generation=3)

                self.assertTrue(node.force_next_follow_goal)
                self.assertEqual(node.follow_retry_after_s, -math.inf)

    def test_action_future_errors_retry_with_throttle(self):
        node = MODULE.DenseRppCruise.__new__(MODULE.DenseRppCruise)
        node.follow_goal_generation = 3
        node.follow_result_generation = 3
        node.follow_request_future = RaisingFuture()
        node.follow_goal_handle = None
        node.follow_result_future = None
        node.force_next_follow_goal = False
        node.follow_retry_after_s = -math.inf
        node.last_follow_result = "idle"
        node.args = types.SimpleNamespace(follow_goal_period=0.35)
        node.now_sec = lambda: 10.0
        node.get_logger = lambda: FakeLogger()

        node.follow_goal_response(node.follow_request_future, generation=3)

        self.assertIsNone(node.follow_request_future)
        self.assertTrue(node.force_next_follow_goal)
        self.assertEqual(node.follow_retry_after_s, 10.35)

        node.follow_result_future = RaisingFuture()
        node.follow_goal_handle = object()
        node.force_next_follow_goal = False
        node.follow_retry_after_s = -math.inf
        node.update_follow_state()

        self.assertIsNone(node.follow_result_future)
        self.assertIsNone(node.follow_goal_handle)
        self.assertTrue(node.force_next_follow_goal)
        self.assertEqual(node.follow_retry_after_s, 10.35)


if __name__ == "__main__":
    unittest.main()
