#!/usr/bin/env python3
"""Reflex collision guard on the PX4 command path.

Sits between the command source (teleop now, the A*/RRT planner later) and PX4:
subscribes the *requested* velocity setpoint on /cmd/trajectory_setpoint, checks it
against the live 360 deg lidar, and republishes a gated setpoint on
/fmu/in/trajectory_setpoint. It is a last-resort reflex, not a planner: it only
brakes and blocks motion TOWARD obstacles (directional veto), so normal flight is
untouched and the drone can always back away / strafe. Horizontal (XY) only; v_z and
yawspeed pass through (ceiling/floor safety is handled by ToF + altitude limits).

Threat model = "closing", not "footprint overlap": a wall the drone flies ALONGSIDE
is ignored; only obstacles the drone is heading INTO brake it. A return is a threat if
it is ahead and either within an angular cone of the motion direction (approaching), or
within a tight near-field radius in the forward half-plane (about to be clipped).

Command velocity is world-NED; the scan is body-frame. We relate them with the drone
yaw from /fmu/out/vehicle_odometry (attitude is well-observed even if position drifts):
a scan ray at body angle theta points at world bearing  beta = psi - theta.

Failsafe note: the zero-velocity hold only keeps the drone in place while the offboard
*heartbeat* keeps streaming (mode_manager sends it). If the sole command source dies
entirely, PX4's own offboard-loss failsafe is the real backstop; this hold covers a source
that stops sending setpoints but keeps the heartbeat alive.

LIMITATION - the guard is INERT for position setpoints. It only ever gated the velocity
field, so a position setpoint (which is what path_follower sends in AUTO) passes straight
through: AUTO is unguarded by an explicit decision. Such a setpoint is forwarded UNCHANGED
rather than half-gated, because stripping the velocity feed-forward while PX4 still flies
to an ungated position would be worse than either extreme. The follower's own `max_lead`
and cross-track freeze are the safety net in that mode.

Two things to fix whenever the guard is revisited:
  1. It tests the COMMANDED direction, not the drone's actual velocity, so a drone drifting
     sideways into a wall is invisible to it.
  2. Its zones are absolute ranges. The maze corridors are 0.92 m wide, so the side walls
     sit permanently at ~0.46 m - inside slow_zone and barely outside stop_zone during
     perfectly normal flight. It stays quiet only because the 25 deg cone misses them;
     widening the cone would make it veto constantly. A corridor this tight needs a
     relative/clearance-based threat model, not fixed radii.
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy, HistoryPolicy,
                       DurabilityPolicy, qos_profile_sensor_data)
from rclpy.executors import ExternalShutdownException

from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from px4_msgs.msg import TrajectorySetpoint, VehicleOdometry

from px4_teleop.common.transforms import get_euler_from_quaternion


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class CollisionGuard(Node):
    def __init__(self):
        super().__init__('collision_guard')

        # --- parameters ---
        self.cmd_topic = self.declare_parameter('cmd_topic', '/cmd/trajectory_setpoint').value
        self.out_topic = self.declare_parameter('out_topic', '/fmu/in/trajectory_setpoint').value
        self.scan_topic = self.declare_parameter('scan_topic', '/scan').value
        self.status_topic = self.declare_parameter('status_topic', '/collision_guard/status').value
        self.robot_radius = self.declare_parameter('robot_radius', 0.39).value
        self.safety_margin = self.declare_parameter('safety_margin', 0.05).value
        self.stop_zone = self.declare_parameter('stop_zone', 0.40).value
        self.slow_zone = self.declare_parameter('slow_zone', 0.70).value
        self.cone = math.radians(self.declare_parameter('cone_deg', 25.0).value)
        self.near_lookahead = self.declare_parameter('near_lookahead', 0.5).value
        self.min_obstacle_range = self.declare_parameter('min_obstacle_range', 0.0).value
        self.cmd_timeout = self.declare_parameter('cmd_timeout', 0.5).value
        self.scan_timeout = self.declare_parameter('scan_timeout', 1.0).value
        self.publish_rate = self.declare_parameter('publish_rate', 15.0).value
        self.scan_stale_speed = self.declare_parameter('scan_stale_speed', 0.3).value
        self.debug = self.declare_parameter('debug', True).value

        # PX4 in/out topics need Best Effort + Transient Local QoS.
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.pub = self.create_publisher(TrajectorySetpoint, self.out_topic, px4_qos)
        self.status_pub = self.create_publisher(String, self.status_topic, 10)
        self.create_subscription(TrajectorySetpoint, self.cmd_topic, self.cmd_callback, px4_qos)
        self.create_subscription(LaserScan, self.scan_topic, self.scan_callback,
                                 qos_profile_sensor_data)
        self.create_subscription(VehicleOdometry, '/fmu/out/vehicle_odometry',
                                 self.odom_callback, qos_profile_sensor_data)

        self.scan = None
        self.scan_time = None
        self.yaw = None
        self.last_cmd = None
        self.last_cmd_time = None
        self._status = ('IDLE', None, float('inf'), 'IDLE')  # (dir, bearing_deg, nearest_m, state)
        self._warned_position = False

        self.timer = self.create_timer(1.0 / self.publish_rate, self.timer_callback)
        self.near_halfwidth = self.robot_radius + self.safety_margin
        self.get_logger().info(
            f'collision_guard up: stop_zone={self.stop_zone} slow_zone={self.slow_zone} '
            f'cone={math.degrees(self.cone):.0f}deg near=(<{self.near_halfwidth:.2f}m perp, '
            f'<{self.near_lookahead}m ahead). Gating {self.cmd_topic} -> {self.out_topic}.')

    # ---- inputs (store only; the timer is the single gate+publish path) ----
    def odom_callback(self, msg):
        if math.isnan(msg.q[0]):
            return
        _, _, self.yaw = get_euler_from_quaternion(msg.q[0], msg.q[1], msg.q[2], msg.q[3])

    def scan_callback(self, msg):
        self.scan = msg
        self.scan_time = self.get_clock().now()

    def cmd_callback(self, msg):
        self.last_cmd = msg
        self.last_cmd_time = self.get_clock().now()

    # ---- gating ----
    def gate(self, cmd):
        """Return a (possibly) velocity-limited copy of cmd, checked against the latest scan."""
        # Position-mode setpoint: pass through untouched (see the module docstring).
        if math.isfinite(cmd.position[0]):
            if not self._warned_position:
                self._warned_position = True
                self.get_logger().warn(
                    'position setpoint seen: collision_guard is INERT in position mode, '
                    'AUTO is unguarded (by design, for now)')
            self._status = ('POSITION', None, float('inf'), 'BYPASS')
            return cmd

        vN, vE, vD = float(cmd.velocity[0]), float(cmd.velocity[1]), float(cmd.velocity[2])

        # Only gate velocity-mode horizontal motion.
        if math.isnan(vN) or math.isnan(vE):
            self._status = ('IDLE', None, float('inf'), 'IDLE')
            return cmd
        s = math.hypot(vN, vE)
        if s < 1e-3:
            self._status = ('IDLE', None, float('inf'), 'IDLE')
            return cmd

        now = self.get_clock().now()
        scan_stale = (self.scan is None or self.scan_time is None or
                      (now - self.scan_time).nanoseconds * 1e-9 > self.scan_timeout)
        if scan_stale or self.yaw is None:
            self.get_logger().warn('scan/odom unavailable — capping speed', throttle_duration_sec=2.0)
            self._status = ('NO_SCAN', None, float('inf'), 'NO_SCAN')
            if s > self.scan_stale_speed:
                k = self.scan_stale_speed / s
                vN, vE = vN * k, vE * k
            return self._rebuild(cmd, vN, vE, vD)

        beta_cmd = math.atan2(vE, vN)
        rel = math.degrees(wrap(beta_cmd - self.yaw))   # motion direction in the body frame
        sc = self.scan

        # Pick the single most-restrictive threat (largest inbound veto) and block toward it.
        # Also track the nearest obstacle in the guarded region for the status topic.
        best_factor = 0.0
        best_u = None
        best_along = None
        nearest_report = float('inf')
        for i, r in enumerate(sc.ranges):
            if not math.isfinite(r) or r < sc.range_min or r > sc.range_max:
                continue
            if r < self.min_obstacle_range:
                continue
            th = sc.angle_min + i * sc.angle_increment
            beta_i = self.yaw - th                 # world bearing of this ray
            dpsi = wrap(beta_cmd - beta_i)          # angle between motion and ray
            c = math.cos(dpsi)
            if c <= 0.0:                            # ray is behind the motion
                continue
            along = r * c
            # Threat if we are heading INTO it (within the cone), OR it lies inside the drone's
            # swept footprint just ahead (perp < body half-width within a short lookahead) — the
            # latter catches off-axis obstacles the body would clip without flagging walls we pass.
            perp = abs(r * math.sin(dpsi))
            near = perp < self.near_halfwidth and along < self.near_lookahead
            if not (abs(dpsi) < self.cone or near):
                continue
            if r < nearest_report:                  # closest obstacle in the guarded region
                nearest_report = r
            if along > self.slow_zone:              # too far to brake for yet (still reported above)
                continue
            alpha = 0.0 if along <= self.stop_zone else \
                (along - self.stop_zone) / max(1e-6, self.slow_zone - self.stop_zone)
            u = (math.cos(beta_i), math.sin(beta_i))
            factor = (1.0 - alpha) * max(0.0, vN * u[0] + vE * u[1])   # inbound speed to remove
            if factor > best_factor:
                best_factor = factor
                best_u = u
                best_along = along

        if best_u is None or best_factor <= 1e-3:
            self._status = (self._dir_label(rel), rel, nearest_report, 'CLEAR')
            return self._rebuild(cmd, vN, vE, vD)

        self._status = (self._dir_label(rel), rel, nearest_report,
                        'STOP' if best_along <= self.stop_zone else 'SLOW')

        vN2 = vN - best_factor * best_u[0]
        vE2 = vE - best_factor * best_u[1]

        if self.debug:
            self.get_logger().warn(
                f'veto: yaw={math.degrees(self.yaw):.0f} cmd_brg={math.degrees(beta_cmd):.0f} '
                f'obst {best_along:.2f}m @brg={math.degrees(math.atan2(best_u[1], best_u[0])):.0f} '
                f'v ({vN:.2f},{vE:.2f})->({vN2:.2f},{vE2:.2f})', throttle_duration_sec=0.5)
        return self._rebuild(cmd, vN2, vE2, vD)

    def _rebuild(self, cmd, vN, vE, vD):
        out = TrajectorySetpoint()
        out.timestamp = 0  # PX4's DDS bridge restamps
        out.position = cmd.position
        out.velocity = [float(vN), float(vE), float(vD)]
        out.yaw = cmd.yaw
        out.yawspeed = cmd.yawspeed
        return out

    def _hold(self):
        """Hold when the command source has gone quiet.

        If the last command was a POSITION setpoint, re-send it: a static
        position already is a hold, and PX4 will actively resist drift. Emitting
        a NaN position instead would drop position control mid-flight while
        mode_manager's heartbeat still claims it.
        """
        if self.last_cmd is not None and math.isfinite(self.last_cmd.position[0]):
            return self.last_cmd

        out = TrajectorySetpoint()
        out.timestamp = 0
        out.position = [float('nan'), float('nan'), float('nan')]
        out.velocity = [0.0, 0.0, 0.0]
        out.yaw = float('nan')
        out.yawspeed = 0.0
        return out

    # ---- status ----
    def _dir_label(self, rel_deg):
        """Body-relative motion direction quantized to the 4 'cones' (NED: +rel = right)."""
        if rel_deg is None:
            return 'IDLE'
        if abs(rel_deg) <= 45.0:
            return 'FORWARD'
        if 45.0 < rel_deg <= 135.0:
            return 'RIGHT'
        if -135.0 <= rel_deg < -45.0:
            return 'LEFT'
        return 'BACKWARD'

    def _publish_status(self):
        d, brg, nearest, state = self._status
        brg_s = '-' if brg is None else f'{brg:.0f}'
        near_s = 'inf' if not math.isfinite(nearest) else f'{nearest:.2f}'
        msg = String()
        msg.data = f'dir={d} bearing={brg_s} nearest={near_s} state={state}'
        self.status_pub.publish(msg)

    # ---- single gate+publish path / failsafe ----
    def timer_callback(self):
        now = self.get_clock().now()
        cmd_stale = (self.last_cmd_time is None or
                     (now - self.last_cmd_time).nanoseconds * 1e-9 > self.cmd_timeout)
        if cmd_stale or self.last_cmd is None:
            # Dead command source: hold (zero velocity) rather than fly a stale setpoint.
            out = self._hold()
            self._status = ('IDLE', None, float('inf'), 'IDLE')
        else:
            # Re-gate the last raw command against the FRESHEST scan (continuous protection).
            out = self.gate(self.last_cmd)
        self.pub.publish(out)
        self._publish_status()


def main(args=None):
    rclpy.init(args=args)
    node = CollisionGuard()
    try:
        rclpy.spin(node)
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
