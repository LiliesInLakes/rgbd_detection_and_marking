#!/usr/bin/env python3
"""Mode manager: the ONLY node that arms, sets Offboard, and streams the heartbeat.

Button 7 = MANUAL (teleop_joy_key flies the drone), button 6 = AUTO
(path_follower flies the planner's path). The selected source's latest setpoint
is forwarded to /cmd/trajectory_setpoint, and collision_guard then gates that
against the lidar before it reaches PX4.

The heartbeat is derived from the setpoint being forwarded, because the two
sources use different control modes: teleop sends velocity, path_follower sends
position. This is not cosmetic. PX4's commander maps the OffboardControlMode
flags to the control mode it will actually run (ModeUtil/control_mode.cpp): with
`velocity` set and `position` clear it forces flag_control_position_enabled to
false, so a position setpoint would be silently ignored.

This node publishes to the PX4-critical topics, so a dead heartbeat is a real
hazard: keep it running even if no source is active.
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Joy
from std_msgs.msg import String
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand

MANUAL = 'MANUAL'
AUTO = 'AUTO'

# Joystick button indices (Xbox layout, 0-based). 4/5 are yaw in teleop_joy_key.
BTN_MANUAL = 7
BTN_AUTO = 6


class ModeManager(Node):
    def __init__(self):
        super().__init__('mode_manager')

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        p = self.declare_parameter
        self.manual_topic = p('manual_topic', '/cmd/manual').value
        self.auto_topic = p('auto_topic', '/cmd/auto').value
        self.out_topic = p('out_topic', '/cmd/trajectory_setpoint').value
        self.mode_topic = p('mode_topic', '/mode').value
        self.rate = p('rate', 20.0).value
        self.stale_timeout = p('stale_timeout', 0.4).value
        self.button_manual = p('button_manual', BTN_MANUAL).value
        self.button_auto = p('button_auto', BTN_AUTO).value
        self.mode_request_topic = p('mode_request_topic', '/mode/request').value

        # PX4-critical publishers
        self.offboard_pub = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos_profile)
        self.trajectory_pub = self.create_publisher(
            TrajectorySetpoint, self.out_topic, qos_profile)
        self.command_pub = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos_profile)
        # /mode is published only on change, so it has to latch: a path_follower
        # that starts (or restarts) after the last switch would otherwise never
        # learn the mode and would sit in MANUAL publishing a hold, which this
        # node would then dutifully forward while in AUTO. Both ends must ask for
        # TRANSIENT_LOCAL for late-join delivery to happen.
        self.mode_pub = self.create_publisher(
            String, self.mode_topic,
            QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       history=HistoryPolicy.KEEP_LAST, depth=1))

        # Sources
        self.create_subscription(TrajectorySetpoint, self.manual_topic,
                                 lambda m: self._src_cb(m, 'manual'), qos_profile)
        self.create_subscription(TrajectorySetpoint, self.auto_topic,
                                 lambda m: self._src_cb(m, 'auto'), qos_profile)
        self.create_subscription(Joy, 'joy', self.joy_callback, 10)
        # A mode request from another node (waypoint_manager's go-home needs
        # path_follower to be the forwarded source). This widens who can ask
        # for AUTO, but mode_manager is still the only node that arms and sets
        # Offboard, so it stays the sole PX4 gatekeeper.
        self.create_subscription(String, self.mode_request_topic,
                                 self._mode_request_cb, 10)

        self._sources = {'manual': {'msg': None, 't': None},
                         'auto': {'msg': None, 't': None}}
        self.mode = MANUAL
        self._prev_buttons = None
        self.timer = self.create_timer(1.0 / self.rate, self.timer_callback)

        self.get_logger().info(
            f'mode_manager: {self.manual_topic} (MANUAL) / {self.auto_topic} (AUTO) '
            f'-> {self.out_topic}; buttons {self.button_manual}=MANUAL '
            f'{self.button_auto}=AUTO; re-arms on every press; '
            f'mode requests on {self.mode_request_topic}')

        self._publish_mode()

    # ---- inputs ----
    def _src_cb(self, msg, name):
        self._sources[name]['msg'] = msg
        self._sources[name]['t'] = self.get_clock().now().nanoseconds * 1e-9

    def joy_callback(self, joy_msg):
        buttons = list(joy_msg.buttons)
        prev = self._prev_buttons
        self._prev_buttons = buttons

        def pressed(idx):
            if idx >= len(buttons):
                return False
            now = buttons[idx] > 0.5
            was = prev is not None and idx < len(prev) and prev[idx] > 0.5
            return now and not was

        if pressed(self.button_manual):
            self._switch(MANUAL, 'button %d' % self.button_manual)
        if pressed(self.button_auto):
            self._switch(AUTO, 'button %d' % self.button_auto)

    def _mode_request_cb(self, msg):
        mode = msg.data.strip().upper()
        if mode not in (MANUAL, AUTO):
            self.get_logger().warn(
                f"ignoring mode request '{msg.data}': expected {MANUAL} or {AUTO}")
            return
        # Re-arming on every repeat of the current mode would spam PX4 with
        # set-mode/arm commands, so only act on an actual change.
        if mode == self.mode:
            return
        self._switch(mode, f'request on {self.mode_request_topic}')

    # ---- mode switching ----
    def _switch(self, mode, why):
        self.mode = mode
        self._publish_mode()
        # Set Offboard FIRST - the commander evaluates canArm() for the nav_state.
        self._command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
        self._command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
        self.get_logger().info(f'mode -> {mode} ({why}); offboard + arm sent')

    def _command(self, command, param1=0.0, param2=0.0):
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = param1
        msg.param2 = param2
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = 0  # PX4's DDS bridge stamps with hrt_absolute_time()
        self.command_pub.publish(msg)

    def _publish_mode(self):
        self.mode_pub.publish(String(data=self.mode))

    # ---- output ----
    def timer_callback(self):
        # 1. Pick what to forward: the active source, or a fallback if it is stale.
        name = 'manual' if self.mode == MANUAL else 'auto'
        src = self._sources[name]
        msg = src['msg']
        fresh = (msg is not None and src['t'] is not None and
                 (self.get_clock().now().nanoseconds * 1e-9 - src['t']) <= self.stale_timeout)
        if not fresh:
            msg = self._fallback(msg)

        # 2. Heartbeat must describe the setpoint we are about to send (see the
        # module docstring) - publish it FIRST so the control mode is already
        # right when the setpoint lands.
        self.offboard_pub.publish(self._heartbeat(msg))
        self.trajectory_pub.publish(msg)

    @staticmethod
    def _heartbeat(sp):
        hb = OffboardControlMode()
        hb.position = bool(math.isfinite(sp.position[0]))
        hb.velocity = bool(math.isfinite(sp.velocity[0]))
        hb.acceleration = False
        hb.attitude = False
        hb.body_rate = False
        hb.timestamp = 0
        return hb

    def _fallback(self, stale):
        """Return what to send when the active source has gone quiet.

        A stale POSITION setpoint is still a valid hold - re-sending it keeps
        PX4 in position control, actively resisting drift. Dropping to zero
        velocity instead would hand position control back mid-flight and let the
        drone slide. Only a velocity source falls back to zero velocity.
        """
        if stale is not None and math.isfinite(stale.position[0]):
            return stale
        return self._zero_velocity()

    @staticmethod
    def _zero_velocity():
        msg = TrajectorySetpoint()
        msg.position = [float('nan'), float('nan'), float('nan')]
        msg.velocity = [0.0, 0.0, 0.0]
        msg.yaw = float('nan')
        msg.yawspeed = 0.0
        msg.timestamp = 0
        return msg


def main(args=None):
    rclpy.init(args=args)
    node = ModeManager()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
