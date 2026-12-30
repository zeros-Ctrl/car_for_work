#!/usr/bin/env python3
"""Adapt collision-protected Twist commands to the Origincar serial interface."""

import math
from dataclasses import dataclass


WHEELBASE_M = 0.143
MIN_TURNING_RADIUS_M = 0.25
DIRECTION_CHANGE_DWELL_S = 0.15
LEGACY_DRIVER_DIVISOR = 2.0
DEFAULT_MAX_FORWARD_SPEED_MPS = 0.50
MIN_TURNING_RADIUS_BOUNDS_M = (0.05, 5.0)
LEGACY_DRIVER_DIVISOR_BOUNDS = (0.10, 10.0)
MAX_FORWARD_SPEED_BOUNDS_MPS = (0.01, 3.0)
MAX_REVERSE_SPEED_BOUNDS_MPS = (0.01, 1.0)
COMMAND_TIMEOUT_BOUNDS_S = (0.05, 5.0)
DIRECTION_CHANGE_DWELL_BOUNDS_S = (0.0, 2.0)
COMMAND_DEBUG_INTERVAL_S = 0.50


def bounded_finite_configuration(
    value: float,
    name: str,
    bounds: tuple[float, float],
) -> float:
    value = float(value)
    lower, upper = bounds
    if not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(
            f"{name} must be finite and within [{lower}, {upper}], got {value}"
        )
    return value


@dataclass(frozen=True)
class ConverterConfiguration:
    min_turning_radius: float
    legacy_driver_divisor: float
    max_forward_speed: float
    max_reverse_speed: float
    command_timeout: float
    direction_change_dwell: float


def validated_converter_configuration(
    *,
    min_turning_radius: float,
    legacy_driver_divisor: float,
    max_forward_speed: float,
    max_reverse_speed: float,
    command_timeout: float,
    direction_change_dwell: float,
) -> ConverterConfiguration:
    return ConverterConfiguration(
        min_turning_radius=bounded_finite_configuration(
            min_turning_radius,
            "min_turning_radius",
            MIN_TURNING_RADIUS_BOUNDS_M,
        ),
        legacy_driver_divisor=bounded_finite_configuration(
            legacy_driver_divisor,
            "legacy_driver_divisor",
            LEGACY_DRIVER_DIVISOR_BOUNDS,
        ),
        max_forward_speed=bounded_finite_configuration(
            max_forward_speed,
            "max_forward_speed",
            MAX_FORWARD_SPEED_BOUNDS_MPS,
        ),
        max_reverse_speed=bounded_finite_configuration(
            max_reverse_speed,
            "max_reverse_speed",
            MAX_REVERSE_SPEED_BOUNDS_MPS,
        ),
        command_timeout=bounded_finite_configuration(
            command_timeout,
            "command_timeout",
            COMMAND_TIMEOUT_BOUNDS_S,
        ),
        direction_change_dwell=bounded_finite_configuration(
            direction_change_dwell,
            "direction_change_dwell",
            DIRECTION_CHANGE_DWELL_BOUNDS_S,
        ),
    )


def limit_speed_for_curvature(
    linear_x: float,
    angular_z: float,
    max_forward_speed: float = DEFAULT_MAX_FORWARD_SPEED_MPS,
) -> float:
    if not math.isfinite(linear_x) or not math.isfinite(angular_z):
        return 0.0
    if abs(linear_x) < 1.0e-6:
        return 0.0
    max_forward_speed = bounded_finite_configuration(
        max_forward_speed,
        "max_forward_speed",
        MAX_FORWARD_SPEED_BOUNDS_MPS,
    )
    curvature = abs(angular_z / linear_x)
    # V13 race profile.  V12 capped a tight turn at 0.65 m/s before the
    # Collision Monitor could apply another slowdown, which made steering events
    # consume too much lap time.  Keep a curvature-dependent cap, but preserve pace.
    if curvature >= 2.5:
        limit = 0.80
    elif curvature >= 1.0:
        limit = 0.92
    elif curvature >= 0.35:
        limit = 0.98
    else:
        limit = max_forward_speed
    return math.copysign(min(abs(linear_x), limit), linear_x)


def sanitize_twist(
    linear_x: float,
    angular_z: float,
    max_forward_speed: float,
    max_reverse_speed: float,
) -> tuple[float, float]:
    if not math.isfinite(linear_x) or not math.isfinite(angular_z):
        return 0.0, 0.0
    return max(-max_reverse_speed, min(max_forward_speed, linear_x)), angular_z


def limited_yaw_rate(
    linear_x: float,
    angular_z: float,
    min_turning_radius: float = MIN_TURNING_RADIUS_M,
) -> float:
    min_turning_radius = bounded_finite_configuration(
        min_turning_radius,
        "min_turning_radius",
        MIN_TURNING_RADIUS_BOUNDS_M,
    )
    if not math.isfinite(linear_x) or not math.isfinite(angular_z):
        return 0.0
    if abs(linear_x) < 1.0e-6:
        return 0.0
    maximum = abs(linear_x) / min_turning_radius
    return max(-maximum, min(maximum, angular_z))


def encode_legacy_chassis_yaw_rate(
    linear_x: float,
    angular_z: float,
    *,
    min_turning_radius: float = MIN_TURNING_RADIUS_M,
    driver_divisor: float = LEGACY_DRIVER_DIVISOR,
) -> float:
    """Encode yaw rate in the vendor driver's Ackermann serial field.

    ``origincar_base`` writes ``steering_angle / driver_divisor`` into the
    same serial slot used by ``Twist.angular.z``.  Publishing the inverse
    scaling here preserves the controller's body yaw-rate semantics, including
    during reverse where a physical steering angle has the opposite sign.
    """
    driver_divisor = bounded_finite_configuration(
        driver_divisor,
        "legacy_driver_divisor",
        LEGACY_DRIVER_DIVISOR_BOUNDS,
    )
    return driver_divisor * limited_yaw_rate(
        linear_x,
        angular_z,
        min_turning_radius,
    )


class DirectionInterlock:
    """Require a real zero-speed dwell before changing drive direction."""

    def __init__(self, dwell_seconds: float = DIRECTION_CHANGE_DWELL_S):
        self.dwell_seconds = dwell_seconds
        self.last_nonzero_sign = 0
        self.zero_since = None

    def update(
        self,
        speed: float,
        chassis_yaw_field: float,
        now: float,
    ) -> tuple[float, float]:
        if abs(speed) < 1.0e-6:
            if self.last_nonzero_sign and self.zero_since is None:
                self.zero_since = now
            return 0.0, 0.0
        target_sign = 1 if speed > 0.0 else -1
        if self.last_nonzero_sign == 0:
            self.last_nonzero_sign = target_sign
            self.zero_since = None
            return speed, chassis_yaw_field
        if target_sign == self.last_nonzero_sign:
            self.zero_since = None
            return speed, chassis_yaw_field
        if self.zero_since is None:
            self.zero_since = now
            return 0.0, 0.0
        if now - self.zero_since <= self.dwell_seconds:
            return 0.0, 0.0
        self.last_nonzero_sign = target_sign
        self.zero_since = None
        return speed, chassis_yaw_field


def twist_to_ackermann(
    linear_x: float,
    angular_z: float,
    wheelbase: float = WHEELBASE_M,
    min_turning_radius: float = MIN_TURNING_RADIUS_M,
) -> tuple[float, float]:
    if not math.isfinite(linear_x) or not math.isfinite(angular_z):
        return 0.0, 0.0
    if abs(linear_x) < 1.0e-6:
        return 0.0, 0.0
    yaw_rate = limited_yaw_rate(linear_x, angular_z, min_turning_radius)
    return linear_x, math.atan(wheelbase * yaw_rate / linear_x)


def main():
    import rclpy
    from ackermann_msgs.msg import AckermannDriveStamped
    from geometry_msgs.msg import Twist
    from rcl_interfaces.msg import SetParametersResult
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Bool

    class AckermannConverter(Node):
        def __init__(self):
            super().__init__("ackermann_converter_followpath")
            self.declare_parameter("min_turning_radius", MIN_TURNING_RADIUS_M)
            self.declare_parameter(
                "max_forward_speed",
                DEFAULT_MAX_FORWARD_SPEED_MPS,
            )
            self.declare_parameter("max_reverse_speed", 0.25)
            self.declare_parameter("command_timeout", 0.25)
            self.declare_parameter("direction_change_dwell", DIRECTION_CHANGE_DWELL_S)
            self.declare_parameter(
                "legacy_driver_divisor", LEGACY_DRIVER_DIVISOR
            )
            self.configuration = validated_converter_configuration(
                min_turning_radius=self.get_parameter(
                    "min_turning_radius"
                ).value,
                legacy_driver_divisor=self.get_parameter(
                    "legacy_driver_divisor"
                ).value,
                max_forward_speed=self.get_parameter("max_forward_speed").value,
                max_reverse_speed=self.get_parameter("max_reverse_speed").value,
                command_timeout=self.get_parameter("command_timeout").value,
                direction_change_dwell=self.get_parameter(
                    "direction_change_dwell"
                ).value,
            )
            self.direction_interlock = DirectionInterlock(
                self.configuration.direction_change_dwell
            )
            self.add_on_set_parameters_callback(self.parameter_callback)
            qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
            self.publisher = self.create_publisher(
                AckermannDriveStamped, "/ackermann_cmd", qos
            )
            self.subscription = self.create_subscription(
                Twist, "/cmd_vel", self.command_callback, qos
            )
            stop_qos = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self.stop_subscription = self.create_subscription(
                Bool,
                "/cruise/emergency_stop",
                self.emergency_stop_callback,
                stop_qos,
            )
            self.last_command_time = self.get_clock().now()
            self.timeout_stopped = False
            self.invalid_command_active = False
            self.emergency_stopped = False
            self.last_debug_log_time = 0.0
            self.timer = self.create_timer(0.05, self.watchdog)

        def parameter_callback(self, parameters):
            candidate = {
                "min_turning_radius": self.configuration.min_turning_radius,
                "legacy_driver_divisor": (
                    self.configuration.legacy_driver_divisor
                ),
                "max_forward_speed": self.configuration.max_forward_speed,
                "max_reverse_speed": self.configuration.max_reverse_speed,
                "command_timeout": self.configuration.command_timeout,
                "direction_change_dwell": (
                    self.configuration.direction_change_dwell
                ),
            }
            for parameter in parameters:
                if parameter.name in candidate:
                    candidate[parameter.name] = parameter.value
            try:
                configuration = validated_converter_configuration(**candidate)
            except (TypeError, ValueError) as error:
                return SetParametersResult(successful=False, reason=str(error))
            self.configuration = configuration
            self.direction_interlock.dwell_seconds = (
                configuration.direction_change_dwell
            )
            return SetParametersResult(successful=True)

        def publish(self, speed: float, chassis_yaw_field: float):
            message = AckermannDriveStamped()
            message.header.stamp = self.get_clock().now().to_msg()
            message.header.frame_id = "base_footprint"
            message.drive.speed = speed
            message.drive.steering_angle = chassis_yaw_field
            self.publisher.publish(message)

        @staticmethod
        def radius_text(speed: float, yaw_rate: float) -> str:
            if abs(yaw_rate) < 1.0e-3:
                return "inf"
            return f"{abs(speed / yaw_rate):.3f}"

        def log_command_debug(
            self,
            *,
            raw_speed: float,
            raw_yaw_rate: float,
            sanitized_speed: float,
            sanitized_yaw_rate: float,
            limited_speed: float,
            limited_yaw_rate_value: float,
            output_speed: float,
            output_chassis_yaw_field: float,
            now_s: float,
        ):
            moving = (
                abs(raw_speed) > 0.01
                or abs(raw_yaw_rate) > 0.03
                or abs(output_speed) > 0.01
            )
            if not moving or now_s - self.last_debug_log_time < COMMAND_DEBUG_INTERVAL_S:
                return
            self.last_debug_log_time = now_s
            speed_limited = abs(limited_speed - sanitized_speed) > 1.0e-4
            yaw_limited = abs(limited_yaw_rate_value - sanitized_yaw_rate) > 1.0e-4
            output_yaw_rate = (
                output_chassis_yaw_field / self.configuration.legacy_driver_divisor
            )
            self.get_logger().info(
                "ACK_DEBUG "
                f"raw=(v={raw_speed:+.3f},wz={raw_yaw_rate:+.3f},"
                f"R={self.radius_text(raw_speed, raw_yaw_rate)}) "
                f"sanitized=(v={sanitized_speed:+.3f},"
                f"wz={sanitized_yaw_rate:+.3f},"
                f"R={self.radius_text(sanitized_speed, sanitized_yaw_rate)}) "
                f"limited=(v={limited_speed:+.3f},"
                f"wz={limited_yaw_rate_value:+.3f},"
                f"R={self.radius_text(limited_speed, limited_yaw_rate_value)}) "
                f"ackermann=(speed={output_speed:+.3f},"
                f"yaw_field={output_chassis_yaw_field:+.3f},"
                f"yaw_rate_equiv={output_yaw_rate:+.3f}) "
                f"clamped=(speed={speed_limited},yaw={yaw_limited})"
            )

        def command_callback(self, message: Twist):
            if self.emergency_stopped:
                self.publish(0.0, 0.0)
                return
            raw_speed = message.linear.x
            raw_yaw_rate = message.angular.z
            valid = math.isfinite(message.linear.x) and math.isfinite(message.angular.z)
            speed, yaw_rate = sanitize_twist(
                message.linear.x,
                message.angular.z,
                self.configuration.max_forward_speed,
                self.configuration.max_reverse_speed,
            )
            if not valid and not self.invalid_command_active:
                self.get_logger().error("non-finite /cmd_vel rejected; commanding stop")
            self.invalid_command_active = not valid
            sanitized_speed = speed
            sanitized_yaw_rate = yaw_rate
            curvature_limited_speed = limit_speed_for_curvature(
                sanitized_speed,
                sanitized_yaw_rate,
                self.configuration.max_forward_speed,
            )
            limited_yaw_rate_value = limited_yaw_rate(
                curvature_limited_speed,
                sanitized_yaw_rate,
                self.configuration.min_turning_radius,
            )
            chassis_yaw_field = encode_legacy_chassis_yaw_rate(
                curvature_limited_speed,
                limited_yaw_rate_value,
                min_turning_radius=self.configuration.min_turning_radius,
                driver_divisor=self.configuration.legacy_driver_divisor,
            )
            now = self.get_clock().now()
            now_s = now.nanoseconds / 1.0e9
            speed, chassis_yaw_field = self.direction_interlock.update(
                curvature_limited_speed, chassis_yaw_field, now_s
            )
            self.last_command_time = now
            self.timeout_stopped = speed == 0.0
            self.log_command_debug(
                raw_speed=raw_speed,
                raw_yaw_rate=raw_yaw_rate,
                sanitized_speed=sanitized_speed,
                sanitized_yaw_rate=sanitized_yaw_rate,
                limited_speed=curvature_limited_speed,
                limited_yaw_rate_value=limited_yaw_rate_value,
                output_speed=speed,
                output_chassis_yaw_field=chassis_yaw_field,
                now_s=now_s,
            )
            self.publish(speed, chassis_yaw_field)

        def emergency_stop_callback(self, message: Bool):
            # This mission is one-shot.  Once latched, only restarting this node
            # can re-enable propulsion, which makes /cruise/stop fail safe.
            if message.data and not self.emergency_stopped:
                self.emergency_stopped = True
                self.publish(0.0, 0.0)
                self.get_logger().error("emergency stop latched; restart required")

        def watchdog(self):
            age = (self.get_clock().now() - self.last_command_time).nanoseconds / 1.0e9
            if (
                age > self.configuration.command_timeout
                and not self.timeout_stopped
            ):
                now = self.get_clock().now().nanoseconds / 1.0e9
                speed, chassis_yaw_field = self.direction_interlock.update(
                    0.0, 0.0, now
                )
                self.publish(speed, chassis_yaw_field)
                self.timeout_stopped = True
                self.get_logger().warn("/cmd_vel timeout: published Ackermann stop")

    rclpy.init()
    node = AckermannConverter()
    try:
        rclpy.spin(node)
    finally:
        node.publish(0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
