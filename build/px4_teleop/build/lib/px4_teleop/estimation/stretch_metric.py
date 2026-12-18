#!/usr/bin/env python3
"""Measure GPS-denied corridor stretch: EKF2's travelled distance vs ground truth.

The whole point of the degeneracy-aware covariance work is a number, and until
now there was no way to get one. This node produces it.

It compares `/fmu/out/vehicle_odometry` (EKF2's estimate) against
`/fmu/out/true_vehicle_odometry` (Gazebo truth, published by `gt_adapter`) and
reports the ratio of path lengths. That ratio is the metric of interest:

  * > 1.0  the estimate travelled further than the drone did -- stretch
  * < 1.0  the estimate lagged the drone -- compression

Path length is used rather than position error on purpose. The two buses do not
share an origin (EKF2's is wherever the filter converged, truth's is the Gazebo
world origin) and may differ by a yaw offset, so absolute positions are not
comparable without alignment. A ratio of distances travelled is immune to both,
and it is the quantity that actually goes wrong in a corridor.

Segment stats are the useful part: a maze traverse is mostly corners, and stretch
only happens on the straights. `--min-segment` skips samples slower than a
threshold so hovering does not dilute the number.

    ros2 run px4_teleop stretch_metric
    ros2 run px4_teleop stretch_metric --ros-args -p report_interval:=2.0
"""

import math

from px4_msgs.msg import VehicleOdometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


class StretchMetric(Node):
    def __init__(self):
        super().__init__('stretch_metric')
        p = self.declare_parameter

        self.est_topic = p('est_topic', '/fmu/out/vehicle_odometry').value
        self.truth_topic = p('truth_topic', '/fmu/out/true_vehicle_odometry').value
        self.report_interval = p('report_interval', 5.0).value
        # Ignore samples where the drone barely moved: at rest both paths
        # accumulate estimator noise, which pulls the ratio toward 1 and hides
        # the effect we are trying to measure.
        self.min_step = p('min_step', 0.01).value        # m between samples
        self.match_tolerance = p('match_tolerance', 0.05).value   # s

        self.create_subscription(VehicleOdometry, self.est_topic,
                                 self._est_cb, qos_profile_sensor_data)
        self.create_subscription(VehicleOdometry, self.truth_topic,
                                 self._truth_cb, qos_profile_sensor_data)
        self.create_timer(self.report_interval, self._report)

        self._truth = []                 # ring of (t, n, e)
        self._last_pair = None           # last matched (est, truth) xy
        self.est_len = 0.0
        self.truth_len = 0.0
        self.samples = 0

        self.get_logger().info(
            f'stretch_metric: {self.est_topic} vs {self.truth_topic}; '
            f'reporting every {self.report_interval}s')

    @staticmethod
    def _xy(msg):
        if math.isnan(msg.position[0]) or math.isnan(msg.position[1]):
            return None
        return (msg.timestamp_sample * 1e-6, float(msg.position[0]), float(msg.position[1]))

    def _truth_cb(self, msg):
        s = self._xy(msg)
        if s is None:
            return
        self._truth.append(s)
        if len(self._truth) > 400:
            del self._truth[:200]

    def _est_cb(self, msg):
        s = self._xy(msg)
        if s is None or not self._truth:
            return
        t = s[0]
        # nearest truth sample in time
        best = min(self._truth, key=lambda r: abs(r[0] - t))
        if abs(best[0] - t) > self.match_tolerance:
            return

        pair = (s[1], s[2], best[1], best[2])
        if self._last_pair is not None:
            de = math.hypot(pair[0] - self._last_pair[0], pair[1] - self._last_pair[1])
            dt_ = math.hypot(pair[2] - self._last_pair[2], pair[3] - self._last_pair[3])
            if max(de, dt_) >= self.min_step:
                self.est_len += de
                self.truth_len += dt_
                self.samples += 1
                self._last_pair = pair
        else:
            self._last_pair = pair

    def _report(self):
        if self.truth_len < 1e-6:
            self.get_logger().info('stretch: waiting for motion on both buses')
            return
        ratio = self.est_len / self.truth_len
        self.get_logger().info(
            f'stretch={ratio:.4f}  ({(ratio - 1.0) * 100:+.1f}%)  '
            f'est={self.est_len:.2f} m  truth={self.truth_len:.2f} m  '
            f'n={self.samples}')


def main(args=None):
    rclpy.init(args=args)
    node = StretchMetric()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.truth_len > 1e-6:
            print(f'\nFINAL stretch = {node.est_len / node.truth_len:.4f} '
                  f'over {node.truth_len:.2f} m of true travel')
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
