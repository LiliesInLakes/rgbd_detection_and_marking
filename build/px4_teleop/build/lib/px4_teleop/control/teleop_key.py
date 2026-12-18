#!/usr/bin/env python3

import sys
import os
import time
import termios
import tty
import select
import threading
import signal

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand

class DroneController(Node):
    # Complete multi-byte key sequences (arrow keys only)
    KEY_SEQUENCES = (
        b'\x1b[A', b'\x1b[B', b'\x1b[C', b'\x1b[D',
    )

    # key -> (name, axis, sign) where sign is multiplied onto the axis speed.
    KEY_BINDINGS = {
        '\x1b[A': ('forward',       'v_x',    1.0),
        '\x1b[B': ('backward',      'v_x',   -1.0),
        '\x1b[C': ('strafe right',  'v_y',    1.0),
        '\x1b[D': ('strafe left',   'v_y',   -1.0),
        'w':      ('climb',         'v_z',   -1.0),
        's':      ('descend',       'v_z',    1.0),
        # TrajectorySetpoint.yawspeed is a NED heading rate: N,E,D is right-handed
        # with D pointing down, so a POSITIVE yawspeed carries North toward East,
        # i.e. turns CLOCKWISE seen from above. The signs here were inverted --
        # 'a' was labelled ccw but sent +1.0 and rotated the drone right.
        'a':      ('yaw ccw',       'v_yaw', -1.0),
        'd':      ('yaw cw',        'v_yaw',  1.0),
    }

    REPEAT_DEBOUNCE = 0.3   # identical event inside this window = OS key-repeat
    ACTION_GATE = 1.5       # min seconds between arm / quit actions
    ESC_TIMEOUT = 0.2       # drop a lone/incomplete ESC after this long

    def __init__(self):
        super().__init__('teleop_key_px4')
        self.get_logger().info("""
        PX4 Teleop Started!
        -------------------------------------------
        Wait for Gazebo to load, then press '7' to arm.

        Controls (tap a key to toggle it ON, tap it again to toggle OFF):
          Up/Down Arrows     : pitch — forward / backward
          Left/Right Arrows  : roll  — strafe left / right
          W / S              : altitude — climb (W) / descend (S)
          A / D              : yaw — rotate CCW (A) / CW (D)

        Speeds: 2.0 m/s horizontal, 1.0 m/s vertical, 1.0 rad/s yaw.
        Tap once and the drone keeps that motion until tapped again.
        Each axis keeps only the last tapped direction — e.g. tapping 's'
        while 'w' is on switches straight to descending.

        Press '7' to arm + switch to offboard, 'q' or CTRL+C to quit.
        -------------------------------------------
        """)

        # PX4 requires Best Effort QoS for high-frequency setpoints
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Publishers List with QoS applied
        self.offboard_pub = self.create_publisher(
            OffboardControlMode,
            '/fmu/in/offboard_control_mode',
            qos_profile
        )

        cmd_topic = self.declare_parameter('cmd_topic', '/cmd/trajectory_setpoint').value
        self.trajectory_pub = self.create_publisher(
            TrajectorySetpoint,
            cmd_topic,
            qos_profile
        )

        self.command_pub = self.create_publisher(
            VehicleCommand,
            '/fmu/in/vehicle_command',
            qos_profile
        )

        # Velocity Vars
        self.v_x = 0.0
        self.v_y = 0.0
        self.v_z = 0.0
        self.v_yaw = 0.0

        # Speed Limits
        self.XY_SPEED = 2.0  # m/s
        self.Z_SPEED = 1.0   # m/s
        self.YAW_SPEED = 1.0 # rad/s

        # Toggle latches and press-tracking
        self.latch = {}                  # key -> bool (toggle state)
        self.last_seen = {}              # key -> last event time
        self.last_action = {}            # 'arm'/'quit' -> last accepted time
        self._buf = b''                  # byte-stream parser buffer
        self._pending_since = None       # when an incomplete ESC sequence started

        # Start the ROS 2 timer for publishing setpoints
        self.timer = self.create_timer(0.1, self.timer_callback)

        # Start the terminal listener in a background thread
        self.running = True
        self.key_thread = threading.Thread(target=self.key_loop, daemon=True)
        self.key_thread.start()

    def key_loop(self):
        """Background thread that reads raw OS input and feeds it to the parser."""
        old_settings = termios.tcgetattr(sys.stdin)
        try:
            tty.setraw(sys.stdin.fileno())

            while self.running and rclpy.ok():
                rlist, _, _ = select.select([sys.stdin], [], [], 0.1)

                if rlist:
                    chunk = os.read(sys.stdin.fileno(), 10)
                    for key in self._parse_keys(chunk):
                        self.process_key(key)
                else:
                    self._flush_stale_esc()

        finally:
            # CRITICAL: Always restore the terminal settings on exit
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)

    def _parse_keys(self, chunk):
        """Slice raw bytes into discrete key events, one per dequeued element.

        Multiple keystrokes that arrive in one read are each emitted
        separately (e.g. '7' then an arrow), instead of being merged and
        dropped. Incomplete ESC sequences are buffered until complete.
        """
        self._buf += chunk
        out = []
        while self._buf:
            if self._buf.startswith(b'\x1b'):
                matched = self._full_sequence_match()
                if matched is not None:
                    self._buf = self._buf[len(matched):]
                    self._pending_since = None
                    out.append(matched.decode('utf-8'))
                    continue

                if self._is_prefix():
                    if self._pending_since is None:
                        self._pending_since = time.monotonic()
                    elif time.monotonic() - self._pending_since > self.ESC_TIMEOUT:
                        self._buf = b''
                        self._pending_since = None
                    break

                self._buf = self._buf[1:]
                self._pending_since = None
                continue

            out.append(chr(self._buf[0]))
            self._buf = self._buf[1:]
            self._pending_since = None
        return out

    def _full_sequence_match(self):
        """Return the longest known sequence that is a prefix of the buffer."""
        match = None
        for seq in self.KEY_SEQUENCES:
            if self._buf.startswith(seq) and (match is None or len(seq) > len(match)):
                match = seq
        return match

    def _is_prefix(self):
        """True if the buffer is a proper prefix of a known sequence."""
        return any(seq.startswith(self._buf) and seq != self._buf
                   for seq in self.KEY_SEQUENCES)

    def _flush_stale_esc(self):
        """Drop a lone / abandoned ESC (e.g. Meta key press)."""
        if self._pending_since is not None and \
                time.monotonic() - self._pending_since > self.ESC_TIMEOUT:
            self._buf = b''
            self._pending_since = None

    def process_key(self, key):
        """Maps a parsed key event to a toggle or one-shot action."""
        now = time.monotonic()

        if key == '\x03' or key == 'q':  # Ctrl-C or 'q'
            if now - self.last_seen.get(key, 0.0) < self.REPEAT_DEBOUNCE:
                self.last_seen[key] = now
                return
            self.last_seen[key] = now
            if now - self.last_action.get('quit', 0.0) < self.ACTION_GATE:
                return
            self.last_action['quit'] = now
            self.running = False
            # Send a SIGINT to the main thread so rclpy.spin() exits cleanly
            os.kill(os.getpid(), signal.SIGINT)
            return

        if key == '7':
            if now - self.last_seen.get(key, 0.0) < self.REPEAT_DEBOUNCE:
                self.last_seen[key] = now
                return
            self.last_seen[key] = now
            if now - self.last_action.get('arm', 0.0) < self.ACTION_GATE:
                return
            self.last_action['arm'] = now
            self.arm_andset_offboard()
            return

        if key not in self.KEY_BINDINGS:
            return

        # OS auto-repeat sends identical events while a key is held.
        # Ignore repeats so a *single* tap toggles exactly once.
        if now - self.last_seen.get(key, 0.0) < self.REPEAT_DEBOUNCE:
            self.last_seen[key] = now
            return

        self.last_seen[key] = now

        # Exclusive per axis: pressing a direction clears the opposite one,
        # so the last tapped direction on an axis is the only one that moves.
        axis = self.KEY_BINDINGS[key][1]
        for other, binding in self.KEY_BINDINGS.items():
            if other != key and binding[1] == axis and self.latch.get(other, False):
                self.latch[other] = False
                self.get_logger().info(f'{binding[0]} OFF')

        self.latch[key] = not self.latch.get(key, False)
        name = self.KEY_BINDINGS[key][0]
        state = 'ON' if self.latch[key] else 'OFF'
        self.get_logger().info(f'{name} {state}')

        self._resolve_velocity()

    def _resolve_velocity(self):
        """Derives axis velocities from the toggle latches (last tap wins)."""
        sums = {'v_x': 0.0, 'v_y': 0.0, 'v_z': 0.0, 'v_yaw': 0.0}
        for key, latched in self.latch.items():
            if not latched:
                continue
            _, axis, sign = self.KEY_BINDINGS[key]
            sums[axis] += sign

        clamp = lambda s: max(-1.0, min(1.0, s))
        self.v_x = clamp(sums['v_x']) * self.XY_SPEED
        self.v_y = clamp(sums['v_y']) * self.XY_SPEED
        self.v_z = clamp(sums['v_z']) * self.Z_SPEED
        self.v_yaw = clamp(sums['v_yaw']) * self.YAW_SPEED

    def arm_andset_offboard(self):
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
        self.get_logger().info('Offboard mode command sent')
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
        self.get_logger().info('Arm command sent')

    def publish_vehicle_command(self, command, param1=0.0, param2=0.0):
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = param1
        msg.param2 = param2
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = 0
        self.command_pub.publish(msg)

    def timer_callback(self):
        timestamp = 0  # PX4's DDS bridge will stamp with hrt_absolute_time()

        self._resolve_velocity()

        # 1. Publish Heartbeat
        offboard_msg = OffboardControlMode()
        offboard_msg.position = False
        offboard_msg.velocity = True
        offboard_msg.acceleration = False
        offboard_msg.attitude = False
        offboard_msg.body_rate = False
        offboard_msg.timestamp = timestamp
        self.offboard_pub.publish(offboard_msg)

        # 2. Publish Velocity Setpoints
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
        teleop_px4.running = False  # Signal the thread to stop
        try:
            rclpy.shutdown()
        except Exception:
            pass

if __name__ == '__main__':
    main()