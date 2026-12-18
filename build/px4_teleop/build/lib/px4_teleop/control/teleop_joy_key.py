#!/usr/bin/env python3
"""Manual velocity source: joystick -> /cmd/manual.

This node no longer arms, sets Offboard, or streams the heartbeat. It only maps
stick/button input to a velocity TrajectorySetpoint (position/yaw = NaN) on
/cmd/manual. mode_manager owns the PX4-critical topics (arm, set-mode, heartbeat)
and routes either this node or path_follower to /cmd/trajectory_setpoint.
"""

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Joy
from px4_msgs.msg import TrajectorySetpoint


class DroneController(Node):
    def __init__(self):
        super().__init__('teleop_px4')
        self.get_logger().info(
            'Manual velocity source on /cmd/manual. mode_manager handles arming '
            '(button 7 = MANUAL, button 6 = AUTO).')

        # PX4 requires Best Effort QoS for high-frequency setpoints
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.trajectory_pub = self.create_publisher(
            TrajectorySetpoint,
            self.declare_parameter('cmd_topic', '/cmd/manual').value,
            qos_profile
        )

        self.joy_sub = self.create_subscription(Joy, 'joy', self.joy_callback, 10)
        self.timer = self.create_timer(0.1, self.timer_callback)

        self.init = False

        # Velocity Vars
        self.v_x = 0.0
        self.v_y = 0.0
        self.v_z = 0.0
        self.v_yaw = 0.0

        # Speed Limits
        self.MAX_XY_SPEED = 2.0   # m/s
        self.MAX_Z_SPEED = 1.0    # m/s
        self.MAX_YAW_SPEED = 1.0  # rad/s

    def joy_callback(self, joy_msg):
        if not self.init:
            self.buttons = list(joy_msg.buttons)
            self.axes = list(joy_msg.axes)
            self.init = True
            return

        self.buttons = list(joy_msg.buttons)
        self.axes = list(joy_msg.axes)

        # Left Stick Up/Down (Axis 1): Forward (+) / Backward (-)
        self.v_x = self.axes[1] * self.MAX_XY_SPEED

        # Left Stick Left/Right (Axis 0): ROS Left is (+), PX4 Right is (+) -> Invert
        self.v_y = -self.axes[0] * self.MAX_XY_SPEED

        # Right Stick Up/Down (Axis 4): ROS Up is (+), PX4 Down is (+) -> Invert
        self.v_z = -self.axes[4] * self.MAX_Z_SPEED

        if self.buttons[4]:
            self.v_yaw = -1.0 * self.MAX_YAW_SPEED
        elif self.buttons[5]:
            self.v_yaw = 1.0 * self.MAX_YAW_SPEED
        else:
            self.v_yaw = 0.0

    def timer_callback(self):
        timestamp = 0  # PX4's DDS bridge will stamp with hrt_absolute_time()

        setpoint_msg = TrajectorySetpoint()
        setpoint_msg.position = [float('nan'), float('nan'), float('nan')]
        setpoint_msg.velocity = [self.v_x, self.v_y, self.v_z]
        setpoint_msg.yaw = float('nan')
        setpoint_msg.yawspeed = self.v_yaw
        setpoint_msg.timestamp = timestamp
        self.trajectory_pub.publish(setpoint_msg)


def main(args=None):
    rclpy.init(args=args)
    teleop_px4 = DroneController()
    try:
        rclpy.spin(teleop_px4)
    except KeyboardInterrupt:
        pass
    except ExternalShutdownException:
        pass
    finally:
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
