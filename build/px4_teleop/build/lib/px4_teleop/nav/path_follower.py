#!/usr/bin/env python3
"""AUTO velocity/position source: track /nav/path with PX4's own position controller.

Only active in AUTO: mode_manager routes this node's setpoints to
/cmd/trajectory_setpoint when the operator selects AUTO (button 6). In MANUAL it
publishes a hold at the current pose so the handover is bumpless. It owns no
PX4-critical topics.

Why position setpoints and not velocity
---------------------------------------
PX4's mc_pos_control already runs `vel_sp = (pos_sp - pos) * MPC_XY_P` (default
0.95) over a velocity PID *with an integrator*, in the flight controller. A
proportional velocity controller in ROS is the same gain recomputed at 20 Hz over
DDS with no integral term and no cross-track correction, so it can only be worse.
We hand PX4 a position and let it close the loop. The `velocity` field is sent as
a feed-forward term, which PX4 ADDS to the position term (PositionControl.cpp,
`addIfNotNanVector3f`), so it cancels tracking lag without fighting the position
loop.

Reference governor
------------------
The setpoint is NOT the path vertex nearest the drone, and NOT a fixed lookahead
ahead of it. It is a cursor `s_ref` in arc length along the path that advances at
`v_cruise` and is clamped so it can never be more than `max_lead` ahead of the
drone's own projection onto the path. That clamp is the whole safety property:
PX4 applies MPC_XY_ERR_MAX (the same idea) only in GotoControl, never to offboard
setpoints, so a setpoint placed far ahead would command full MPC_XY_VEL_MAX.
Bounding the lead bounds the commanded speed and the position error together.

Cross-track error slows the cursor down and, past `ct_stop`, freezes it: the
reference waits for the drone to get back on the line instead of dragging it
through a wall.

Frames
------
The path arrives in the SLAM `map` frame; PX4 wants world NED. That transform is
rigid and comes from TF in one lookup, `px4_local_enu <- map`, where
`px4_local_enu` is the static frame odom_broadcaster publishes for PX4's EKF
origin. Then ENU->NED is the usual swap (N=y, E=x, D=-z). Deriving it instead by
differencing EKF2's yaw against SLAM's yaw every tick — what this node used to do
— puts both estimators' yaw noise straight onto the commanded direction.
"""

import math

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import (QoSProfile, ReliabilityPolicy, HistoryPolicy,
                       DurabilityPolicy, qos_profile_sensor_data)
from tf2_ros import Buffer, TransformListener, TransformException

from nav_msgs.msg import Path
from std_msgs.msg import String
from px4_msgs.msg import (TrajectorySetpoint, VehicleLandDetected,
                          VehicleOdometry)
from px4_teleop.common.transforms import get_euler_from_quaternion

AUTO = 'AUTO'
NAN = float('nan')


# ------------------------------------------------------------------ geometry
def map_to_ned(tx, ty, yaw, pts):
    """Map-frame (N, 2) xy -> PX4 world-NED (N, 2) [north, east].

    (tx, ty, yaw) is the `px4_local_enu <- map` transform: it takes a point in
    `map` into PX4's EKF origin expressed in ENU axes. NED is then the standard
    swap, north = y_enu and east = x_enu.
    """
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    c, s = math.cos(yaw), math.sin(yaw)
    x_enu = tx + pts[:, 0] * c - pts[:, 1] * s
    y_enu = ty + pts[:, 0] * s + pts[:, 1] * c
    return np.column_stack([y_enu, x_enu])


def arc_lengths(pts):
    """Cumulative arc length of an (N, 2) polyline; cum[0] == 0."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 2:
        return np.zeros(len(pts))
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    return np.concatenate([[0.0], np.cumsum(seg)])


def project(pts, cum, p):
    """Project point p onto the polyline. Returns (arc length, cross-track error).

    Checks every segment rather than only the nearest vertex: the nearest vertex
    can sit on a different leg of an L-shaped path than the nearest point does,
    which is how a lookahead picked off a vertex index ends up jumping backwards.
    """
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 2:
        return 0.0, float(np.hypot(*(p - pts[0]))) if len(pts) else 0.0

    a = pts[:-1]
    d = pts[1:] - a
    ll = (d * d).sum(axis=1)
    ll = np.where(ll < 1e-12, 1e-12, ll)
    t = np.clip(((p - a) * d).sum(axis=1) / ll, 0.0, 1.0)
    foot = a + t[:, None] * d
    dist = np.hypot(foot[:, 0] - p[0], foot[:, 1] - p[1])
    i = int(np.argmin(dist))
    return float(cum[i] + t[i] * math.sqrt(ll[i])), float(dist[i])


def point_at(pts, cum, s):
    """Point and unit tangent at arc length s along the polyline."""
    pts = np.asarray(pts, dtype=float)
    s = float(np.clip(s, 0.0, cum[-1]))
    i = int(np.searchsorted(cum, s, side='right') - 1)
    i = max(0, min(i, len(pts) - 2))
    seg = cum[i + 1] - cum[i]
    f = 0.0 if seg <= 1e-12 else (s - cum[i]) / seg
    pt = pts[i] + f * (pts[i + 1] - pts[i])
    d = pts[i + 1] - pts[i]
    n = math.hypot(d[0], d[1])
    tangent = (d / n) if n > 1e-12 else np.array([1.0, 0.0])
    return pt, tangent


# ---------------------------------------------------------------- node
class PathFollower(Node):
    def __init__(self):
        super().__init__('path_follower')
        p = self.declare_parameter

        self.path_topic = p('path_topic', '/nav/path').value
        self.mode_topic = p('mode_topic', '/mode').value
        self.odom_topic = p('odom_topic', '/fmu/out/vehicle_odometry').value
        self.land_topic = p('land_topic', '/fmu/out/vehicle_land_detected').value
        self.cmd_topic = p('cmd_topic', '/cmd/auto').value
        self.status_topic = p('status_topic', '/nav/follow_status').value
        self.global_frame = p('global_frame', 'map').value
        self.px4_enu_frame = p('px4_enu_frame', 'px4_local_enu').value

        self.rate = p('rate', 20.0).value
        self.path_timeout = p('path_timeout', 2.0).value
        self.v_cruise = p('v_cruise', 0.25).value
        self.max_lead = p('max_lead', 0.2).value
        self.ct_slow = p('ct_slow', 0.10).value
        self.ct_stop = p('ct_stop', 0.20).value
        self.goal_tolerance = p('goal_tolerance', 0.15).value
        self.feedforward = p('feedforward', True).value
        # Re-transform the cached path when the map->PX4 transform actually moves
        # (a SLAM loop closure), not on every tick.
        self.tf_move_trans = p('tf_move_trans', 0.02).value
        self.tf_move_rot = p('tf_move_rot', 0.0087).value   # 0.5 deg

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.pub = self.create_publisher(TrajectorySetpoint, self.cmd_topic, px4_qos)
        self.status_pub = self.create_publisher(String, self.status_topic, 10)

        self.create_subscription(Path, self.path_topic, self._path_cb, 1)
        # mode_manager publishes /mode only on change, so this has to be
        # TRANSIENT_LOCAL on BOTH ends or a follower that starts (or restarts)
        # after the last mode switch sits in MANUAL forever, publishing a hold.
        self.create_subscription(String, self.mode_topic, self._mode_cb,
                                 QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                                            durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                            history=HistoryPolicy.KEEP_LAST, depth=1))
        # PX4 publishes every /fmu/out/* topic on a BEST_EFFORT stream; a
        # RELIABLE subscriber silently never matches it.
        self.create_subscription(VehicleOdometry, self.odom_topic, self._odom_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(VehicleLandDetected, self.land_topic, self._land_cb,
                                 qos_profile_sensor_data)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.timer = self.create_timer(1.0 / self.rate, self.timer_callback)

        self._pts_map = np.empty((0, 2))     # latest path, map frame
        self._path_t = None
        self._ned = np.empty((0, 2))         # cached path, NED
        self._cum = np.zeros(0)
        self._tf = None                      # (tx, ty, yaw) of px4_local_enu <- map
        self._tf_t = None
        self._s_ref = 0.0
        self._ref_pt = None                  # last reference point, NED
        self._mode = 'MANUAL'
        self._pos_ned = None
        self._yaw_ned = None
        self._z_hold = None
        self._yaw_hold = None
        self._hold = None                    # latched hold pose while not tracking
        self._last_t = None
        self._status = 'INIT'
        self._landed = None                  # None = unknown until the first message
        self._logged_status = None

        self.get_logger().info(
            f'path_follower (position setpoints): {self.path_topic} -> {self.cmd_topic}, '
            f'v_cruise={self.v_cruise} max_lead={self.max_lead} '
            f'ct_slow={self.ct_slow} ct_stop={self.ct_stop} feedforward={self.feedforward}')

    # ---- inputs ----
    def _path_cb(self, msg):
        self._pts_map = np.array([[q.pose.position.x, q.pose.position.y]
                                  for q in msg.poses], dtype=float)
        self._path_t = self._now()
        self._rebuild_cache()

    def _mode_cb(self, msg):
        was, self._mode = self._mode, msg.data
        if self._mode == AUTO and was != AUTO:
            self._engage()

    def _land_cb(self, msg):
        self._landed = bool(msg.landed)

    def _odom_cb(self, msg):
        if math.isnan(msg.position[0]) or math.isnan(msg.q[0]):
            return
        self._pos_ned = np.array([float(msg.position[0]), float(msg.position[1]),
                                  float(msg.position[2])])
        _, _, self._yaw_ned = get_euler_from_quaternion(
            msg.q[0], msg.q[1], msg.q[2], msg.q[3])

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ---- mode ----
    def _engage(self):
        """Latch the altitude and heading to hold for this AUTO run.

        Refuses while landed. AUTO inherits the MANUAL altitude by design, so on
        the ground z_hold would equal the current z -- and PX4 only leaves
        TakeoffState::ready_for_takeoff when the setpoint is ABOVE the vehicle
        (`want_takeoff` in MulticopterPositionControl). Equal z means the takeoff
        ramp never starts and the setpoint is replaced by a large downward
        acceleration: zero thrust and no explanation. Take off in MANUAL first;
        this engages itself once the land detector clears.
        """
        if self._pos_ned is None or self._yaw_ned is None:
            self.get_logger().warn('AUTO engaged with no odometry yet; holding on first sample')
            return
        # `is not False` on purpose: None means the land detector has not spoken
        # yet, and that is NOT permission to engage. /mode is TRANSIENT_LOCAL, so
        # a follower restarted while the latched mode is already AUTO runs
        # _engage() from its very first _mode_cb, potentially before the first
        # VehicleLandDetected sample -- on the ground. _blocked() retries every
        # tick, so an unknown state costs one tick, not a stuck follower.
        if self._landed is not False:
            self.get_logger().warn(
                'AUTO refused: vehicle is landed. AUTO holds the altitude it inherits, so it '
                'cannot take off - climb in MANUAL first and AUTO will engage by itself.'
                if self._landed else
                'AUTO deferred: no /fmu/out/vehicle_land_detected yet, so the follower cannot '
                'tell whether it is on the ground. Engaging on the first sample.')
            return

        self._z_hold = float(self._pos_ned[2])
        self._yaw_hold = float(self._yaw_ned)
        self._ref_pt = None
        self._hold = None
        self._rebuild_cache()
        # Seed the cursor at the drone's own projection, not at the path origin:
        # the planner snaps its start cell up to start_snap_cells away, which can
        # land BEHIND the drone, and s_ref = 0 would then open AUTO by reversing.
        if len(self._ned) >= 2:
            self._s_ref, _ = project(self._ned, self._cum, self._pos_ned[:2])
        else:
            self._s_ref = 0.0
        self.get_logger().info(
            f'AUTO engaged: holding z={self._z_hold:.2f} m (NED down) '
            f'yaw={math.degrees(self._yaw_hold):.0f} deg, s_ref={self._s_ref:.2f} m')

    # ---- frames ----
    def _lookup_tf(self):
        """(tx, ty, yaw) for px4_local_enu <- map, or None."""
        try:
            t = self.tf_buffer.lookup_transform(
                self.px4_enu_frame, self.global_frame, rclpy.time.Time())
        except TransformException:
            return None
        q = t.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return (t.transform.translation.x, t.transform.translation.y, yaw)

    def _tf_moved(self, tf):
        if self._tf is None:
            return True
        dx = math.hypot(tf[0] - self._tf[0], tf[1] - self._tf[1])
        dyaw = abs(math.atan2(math.sin(tf[2] - self._tf[2]), math.cos(tf[2] - self._tf[2])))
        return dx > self.tf_move_trans or dyaw > self.tf_move_rot

    def _rebuild_cache(self):
        """Re-project the path into NED, keeping the reference point continuous.

        Called on a new path and on a map correction. `s_ref` is re-derived by
        projecting the PREVIOUS reference point onto the new polyline — not the
        drone, and not zero — so a 1 Hz replan or a loop closure shifts the path
        without teleporting the setpoint.
        """
        if self._tf is None or len(self._pts_map) < 2:
            self._ned = np.empty((0, 2))
            self._cum = np.zeros(0)
            return
        self._ned = map_to_ned(self._tf[0], self._tf[1], self._tf[2], self._pts_map)
        self._cum = arc_lengths(self._ned)
        if self._ref_pt is not None:
            self._s_ref, _ = project(self._ned, self._cum, self._ref_pt)

    # ---- output ----
    def timer_callback(self):
        now = self._now()
        dt = 0.0 if self._last_t is None else min(now - self._last_t, 0.5)
        self._last_t = now

        tf = self._lookup_tf()
        if tf is not None:
            # Rebuild when the map correction actually moves, and also whenever
            # the cache is empty but buildable: a path that arrived before the
            # transform did would otherwise sit unconverted until either the
            # transform moved or a fresh path turned up, which is a silent stall
            # if the planner has stopped republishing.
            stale = len(self._ned) < 2 and len(self._pts_map) >= 2
            moved = self._tf_moved(tf)
            self._tf = tf
            if moved or stale:
                self._rebuild_cache()
            self._tf_t = now

        reason = self._blocked(now, tf)
        if reason is not None:
            self._status = reason
            self._log_status()
            self._publish_hold()
            self._publish_status()
            return

        pos = self._pos_ned[:2]
        s_drone, e_ct = project(self._ned, self._cum, pos)

        # Cross-track error throttles the cursor: full speed while tracking well,
        # a linear ramp down between ct_slow and ct_stop, frozen past ct_stop so
        # the reference waits for the drone instead of towing it off the path.
        span = max(1e-6, self.ct_stop - self.ct_slow)
        v = self.v_cruise * max(0.0, min(1.0, (self.ct_stop - e_ct) / span))

        s_total = float(self._cum[-1])
        # Monotonic, speed-limited, and never more than max_lead ahead of the drone.
        self._s_ref = min(self._s_ref + v * dt, s_drone + self.max_lead, s_total)
        self._s_ref = max(self._s_ref, 0.0)

        ref, tangent = point_at(self._ned, self._cum, self._s_ref)
        self._ref_pt = ref
        self._hold = None

        remaining = s_total - self._s_ref
        at_goal = remaining <= self.goal_tolerance
        self._status = ('SLOW' if v < self.v_cruise - 1e-6 else 'TRACK')
        if e_ct >= self.ct_stop:
            self._status = 'RECOVER'
        if at_goal:
            self._status = 'GOAL'
        self._log_status()

        sp = TrajectorySetpoint()
        sp.timestamp = 0
        sp.position = [float(ref[0]), float(ref[1]), float(self._z_hold)]
        if self.feedforward and not at_goal:
            sp.velocity = [float(v * tangent[0]), float(v * tangent[1]), 0.0]
        else:
            # PositionControl::_inputValid needs a finite acceleration estimate
            # for any finite velocity setpoint; NaN drops the feed-forward term
            # entirely and leaves pure position control.
            sp.velocity = [NAN, NAN, NAN]
        sp.acceleration = [NAN, NAN, NAN]
        sp.jerk = [NAN, NAN, NAN]
        sp.yaw = float(self._yaw_hold)
        sp.yawspeed = NAN
        self.pub.publish(sp)

        self._publish_status(s_drone, e_ct, v, s_total)

    def _blocked(self, now, tf):
        """Reason this tick cannot track, or None."""
        if self._pos_ned is None or self._yaw_ned is None:
            return 'NO_ODOM'
        if self._mode != AUTO:
            return 'MANUAL'
        if self._landed is None:
            return 'NO_LAND_STATE'
        if self._landed:
            return 'LANDED'
        if self._z_hold is None or self._yaw_hold is None:
            self._engage()          # airborne with odom by now, so this latches
            return 'ENGAGING'
        if tf is None:
            return 'NO_TF'
        if self._path_t is None or (now - self._path_t) > self.path_timeout:
            return 'NO_PATH'
        if len(self._ned) < 2 or self._cum[-1] <= 1e-6:
            return 'SHORT_PATH'
        return None

    # Each of these is a distinct misconfiguration, so name it rather than only
    # burying it in /nav/follow_status. Not logging this cost a test flight: the
    # follower knew it had no transform on its very first tick and said nothing.
    _WHY = {
        'NO_ODOM': 'no /fmu/out/vehicle_odometry - PX4 publishes BEST_EFFORT, check the QoS',
        'LANDED': 'vehicle is landed - climb in MANUAL, AUTO will engage itself',
        'NO_LAND_STATE': 'no /fmu/out/vehicle_land_detected yet - cannot tell ground from air, '
                         'so AUTO is held until the first sample',
        'NO_TF': 'no transform px4_local_enu <- map - is slam_toolbox up, and does '
                 '`ros2 run tf2_tools view_frames` show ONE connected tree?',
        'NO_PATH': 'no /nav/path within path_timeout - is the planner stack running?',
        'SHORT_PATH': 'path has fewer than 2 usable points after transforming to NED',
    }

    def _log_status(self):
        """Announce the tracking state on every change, then repeat it slowly."""
        if self._status == self._logged_status:
            if self._status in self._WHY:
                self.get_logger().warn(f'not tracking: {self._status} - '
                                       f'{self._WHY[self._status]}',
                                       throttle_duration_sec=10.0)
            return
        self._logged_status = self._status
        if self._status in self._WHY:
            self.get_logger().warn(f'not tracking: {self._status} - {self._WHY[self._status]}')
        else:
            self.get_logger().info(f'follower state -> {self._status}')

    def _publish_hold(self):
        """Hold a fixed pose.

        The pose is latched on the first blocked tick, not re-read each tick:
        re-reading would make the setpoint chase the drone's own drift, which is
        a slow runaway rather than a hold. In MANUAL the latch is refreshed every
        tick instead, so the MANUAL->AUTO handover starts from where the drone
        actually is.
        """
        if self._pos_ned is None:
            return
        if self._hold is None or self._mode != AUTO:
            self._hold = (float(self._pos_ned[0]), float(self._pos_ned[1]),
                          float(self._pos_ned[2]),
                          float(self._yaw_ned) if self._yaw_ned is not None else NAN)

        sp = TrajectorySetpoint()
        sp.timestamp = 0
        sp.position = [self._hold[0], self._hold[1], self._hold[2]]
        sp.velocity = [NAN, NAN, NAN]
        sp.acceleration = [NAN, NAN, NAN]
        sp.jerk = [NAN, NAN, NAN]
        sp.yaw = self._hold[3]
        sp.yawspeed = NAN
        self.pub.publish(sp)

    def _publish_status(self, s_drone=NAN, e_ct=NAN, v=NAN, s_total=NAN):
        age = NAN if self._tf_t is None else (self._now() - self._tf_t)
        msg = String()
        msg.data = (f'state={self._status} s_ref={self._s_ref:.2f} s_drone={s_drone:.2f} '
                    f'lead={self._s_ref - s_drone:.2f} total={s_total:.2f} '
                    f'e_ct={e_ct:.3f} v_cmd={v:.2f} tf_age={age:.2f}')
        self.status_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = PathFollower()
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
