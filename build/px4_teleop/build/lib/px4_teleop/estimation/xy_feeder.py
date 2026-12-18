import math

from nav_msgs.msg import Odometry
import numpy as np
from px4_msgs.msg import VehicleOdometry
from px4_teleop.common.transforms import (get_euler_from_quaternion,
                                          get_quaternion_from_euler)
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)

NAN = float('nan')

# rf2o's twist covariance lives at these row-major indices of the ROS 6x6
# (vx, vy, vz, wx, wy, wz) block: vx, vy and wz.
TWIST_IDX = (0, 1, 5)


def twist_cov_3x3(covariance):
    """Pull rf2o's (vx, vy, w) covariance out of a ROS 6x6 twist covariance."""
    c = np.asarray(covariance, dtype=float).reshape(6, 6)
    return c[np.ix_(TWIST_IDX, TWIST_IDX)]


def shape_2x2(cov, floor, ratio_cap, yaw=0.0):
    """Turn a 2x2 covariance into a floored, ratio-capped, rotated diagonal.

    Only the SHAPE of rf2o's covariance is used, never its magnitude. The
    underlying `sigma^2 (A^T A)^-1` is the textbook least-squares covariance,
    which is well known to be over-optimistic in absolute terms, and rf2o makes
    it worse by mixing an IRLS-weighted `AtA` with an unweighted residual. The
    eigen-structure is still the honest part: it is what says "this direction is
    unobservable". So the smallest eigenvalue is pinned to `floor` and the
    larger one is scaled by the (capped) condition number.

    `yaw` rotates the result into another frame before the diagonal is taken.
    That is exact when the eigenvectors line up with the target axes and
    degrades gracefully otherwise -- it drops the correlation term rather than
    ever claiming more confidence than it has.
    """
    cov = np.asarray(cov, dtype=float)
    cov = 0.5 * (cov + cov.T)                      # symmetrise
    w, V = np.linalg.eigh(cov)                     # ascending, V columns
    lo, hi = max(float(w[0]), 0.0), max(float(w[1]), 0.0)
    if lo <= 1e-12:
        ratio = ratio_cap                          # fully degenerate
    else:
        ratio = min(hi / lo, ratio_cap)
    shaped = V @ np.diag([floor, floor * ratio]) @ V.T
    if yaw:
        c, sn = math.cos(yaw), math.sin(yaw)
        r = np.array([[c, -sn], [sn, c]])
        shaped = r @ shaped @ r.T
    return float(shaped[0, 0]), float(shaped[1, 1])


def flu_to_frd_2x2(cov):
    """Reflect a 2x2 covariance from x-fwd/y-LEFT (ROS) to x-fwd/y-RIGHT (PX4)."""
    cov = np.asarray(cov, dtype=float)
    s = np.diag([1.0, -1.0])
    return s @ cov @ s


class XyFeeder(Node):
    """Feed rf2o laser odometry to PX4 EKF2 as external vision (X/Y/Yaw).

    Consumes /odom_rf2o, the scan-match result from rf2o_laser_odometry (fed by
    scan_filter, which strips the +Inf no-return beams rf2o's eigensolver cannot
    handle). rf2o depends only on /scan, never on EKF2, so this is the one EV
    source that both bootstraps EKF2 with no GPS and carries no feedback loop.
    This is THE position source in GPS-denied mode; slam_toolbox and the RBL EKF
    are downstream observers that never feed PX4.

    Do NOT re-point this at slam_toolbox's /pose: SLAM's prior is EKF2's own
    odom->base TF, so feeding it back here closes the loop that made the estimate
    teleport (see ARCHITECTURE.md section 8, "Design history").

    Only horizontal position + yaw are sent (rf2o is 2D). Z, roll, pitch and
    velocity are masked with a huge variance so EKF2 never fuses them. Requires
    EKF2_EV_CTRL = 9 (EV horizontal pos + yaw) and EKF2_HGT_REF 0 (baro height).
    """

    def __init__(self):
        super().__init__('xy_feeder')

        # PX4's XRCE-DDS subscriptions use Best Effort QoS -- must match.
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.pub = self.create_publisher(
            VehicleOdometry,
            '/fmu/in/vehicle_visual_odometry',
            px4_qos
        )

        self.sub = self.create_subscription(
            Odometry,
            '/odom_rf2o',
            self.odom_callback,
            10
        )

        p = self.declare_parameter
        # Never tell EKF2 we are more certain than ~0.2 m in XY / ~0.1 rad in yaw.
        self.min_xy_var = p('min_xy_var', 0.04).value      # (0.2 m)^2
        self.min_yaw_var = p('min_yaw_var', 0.01).value    # (~0.1 rad)^2
        self.min_vel_var = p('min_vel_var', 0.01).value    # (0.1 m/s)^2, = EKF2_EVV_NOISE
        # How anisotropic the shaped covariance is allowed to get. 100 means the
        # degenerate axis is treated as 10x worse in sigma than the observable one.
        self.ratio_cap = p('ratio_cap', 100.0).value
        self.send_velocity = p('send_velocity', True).value
        # Effectively "do not use this axis".
        self.zero_cov_patience = p('zero_cov_patience', 20).value
        self.big_var = 1000.0
        self._warned_no_cov = False
        self._zero_cov_run = 0

    def odom_callback(self, msg):
        # Real sample time (us). Node runs use_sim_time=True; under SITL lockstep
        # the ROS/sim clock matches PX4 time. NEVER leave this at 0 -- EKF2 uses
        # timestamp_sample to place the measurement on its fixed-lag horizon.
        stamp = msg.header.stamp
        ts_us = stamp.sec * 1_000_000 + stamp.nanosec // 1000

        # --- ENU (map) -> NED, keep only X, Y and Yaw ---
        x_enu = msg.pose.pose.position.x
        y_enu = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        _, _, yaw_enu = get_euler_from_quaternion(q.w, q.x, q.y, q.z)
        yaw_ned = -yaw_enu + math.pi / 2.0
        qw, qx, qy, qz = get_quaternion_from_euler(0.0, 0.0, yaw_ned)

        # --- degeneracy-aware uncertainty, from rf2o's own solver ---
        # rf2o publishes its (vx, vy, w) covariance on twist.covariance ONLY with
        # our local patch applied (see ARCHITECTURE section 2). Upstream leaves it
        # zeroed, in which case we fall back to the old constant floor -- but say
        # so, because a silent fallback looks identical to a working fix.
        cov_body = twist_cov_3x3(msg.twist.covariance)
        have_cov = bool(np.any(cov_body))
        # A single zeroed frame is normal: the patched rf2o withholds the
        # covariance when a level saw too few valid ranges to re-solve, rather
        # than publishing a stale matrix. Only a sustained run of them means the
        # patch is missing entirely, so require several before crying wolf.
        self._zero_cov_run = 0 if have_cov else self._zero_cov_run + 1
        if self._zero_cov_run > self.zero_cov_patience and not self._warned_no_cov:
            self._warned_no_cov = True
            self.get_logger().warn(
                'rf2o twist.covariance has been all zero for '
                f'{self._zero_cov_run} consecutive messages: this is UNPATCHED '
                'upstream rf2o. Falling back to a constant isotropic covariance '
                '- the corridor degeneracy fix is NOT active. '
                'See ARCHITECTURE.md section 2.')

        # rf2o's local frame is ROS x-forward/y-left; PX4 wants x-forward/y-right.
        cov_t = flu_to_frd_2x2(cov_body[:2, :2]) if have_cov else np.eye(2)

        # Position: shape in body FRD, then rotate into NED and keep the diagonal.
        # VehicleOdometry.position_variance is diagonal-in-NED only (EKF2 does
        # `matrix::diag(position_var)` with no rotation for POSE_FRAME_NED), so a
        # corridor that is not axis-aligned loses the correlation term.
        if have_cov:
            var_north, var_east = shape_2x2(cov_t, self.min_xy_var,
                                            self.ratio_cap, yaw=yaw_ned)
        else:
            var_north = var_east = self.min_xy_var
        # Yaw keeps the constant floor. cov_odo(2,2) is a variance over the
        # angular RATE, not over accumulated heading, and yaw is the one thing a
        # corridor observes well anyway: two parallel walls pin it even when
        # translation along them does not.
        var_yaw = self.min_yaw_var

        out = VehicleOdometry()
        out.timestamp = ts_us
        out.timestamp_sample = ts_us

        out.pose_frame = VehicleOdometry.POSE_FRAME_NED
        # North = Y_enu, East = X_enu, Down = invalid (rf2o has no Z).
        out.position = [float(y_enu), float(x_enu), 0.0]
        out.q = [float(qw), float(qx), float(qy), float(qz)]

        # --- velocity: the quantity rf2o actually measures ---
        # rf2o is a range-flow estimator; it solves for a body twist and then
        # integrates it into the pose. Handing EKF2 the twist lets EKF2 do that
        # integration against the IMU instead, which is exactly the substitution
        # we want in the degenerate direction -- and EKF2 fuses BODY_FRD velocity
        # per axis with an UNROTATED body-frame variance (Ekf::fuseBodyFrameVelocity),
        # so the anisotropy survives whatever way the corridor happens to point.
        # Requires EKF2_EV_CTRL bit 2 (see the airframe).
        if self.send_velocity:
            lin = msg.twist.twist.linear
            var_vx, var_vy = (shape_2x2(cov_t, self.min_vel_var, self.ratio_cap)
                              if have_cov else (self.min_vel_var, self.min_vel_var))
            out.velocity_frame = VehicleOdometry.VELOCITY_FRAME_BODY_FRD
            # y flips: rf2o reports y-left, PX4 FRD wants y-right. vz must be
            # finite (EKF2 checks isAllFinite) so it is masked by variance, not NaN.
            out.velocity = [float(lin.x), float(-lin.y), 0.0]
            out.velocity_variance = [var_vx, var_vy, self.big_var]
        else:
            out.velocity_frame = VehicleOdometry.VELOCITY_FRAME_UNKNOWN
            out.velocity = [0.0, 0.0, 0.0]
            out.velocity_variance = [self.big_var, self.big_var, self.big_var]
        out.angular_velocity = [0.0, 0.0, 0.0]

        # Mask Z (position) and roll/pitch (orientation) with huge variance so
        # EKF2 ignores them regardless of how EKF2_EV_CTRL is set.
        # var_north/var_east are already in NED (shape_2x2 rotated them there).
        out.position_variance = [var_north, var_east, self.big_var]
        out.orientation_variance = [self.big_var, self.big_var, var_yaw]

        out.reset_counter = 0
        out.quality = 100

        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    feeder_node = XyFeeder()

    try:
        rclpy.spin(feeder_node)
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
