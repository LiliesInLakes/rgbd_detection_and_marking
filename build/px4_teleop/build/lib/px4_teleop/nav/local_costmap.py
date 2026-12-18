#!/usr/bin/env python3
"""Lightweight local costmap: static SLAM /map + live /scan -> inflated /costmap.

Each cycle it builds a small rolling window centred on the drone:
  static layer   = the matching slice of /map (occupied where >= threshold),
  obstacle layer = the current /scan returns, rebuilt FRESH each cycle so dynamic
                   obstacles appear/clear naturally with no accumulation or clearing
                   logic (persistence comes from /map),
  inflation      = common/costmap.build_cost -- the SAME model global_costmap
                   uses (100 obstacle / 99 inscribed plateau / 1..98 gradient /
                   -1 unknown, Nav2 exponential + normalised clearance term).

This map used to have its own model: lethal at robot_radius with no 99 plateau
and a single linear ramp, so "traversable" and "how risky is this cell" meant
different things depending on which map a planner was reading. The two now
differ only in their PARAMETERS -- deliberately, with the global layer looser
(route finding) and this one stricter (centreline refinement). See
ARCHITECTURE 7e. `inscribed_radius` is the exception and must match the global
map exactly: it is the measured swept radius and it defines the traversable
set, so a smaller one here could route somewhere the global layer forbids.
Designed to be RPi-light: fixed-size window, vectorised scan transform, one C-level
EDT, ~4 Hz. Publishes nav_msgs/OccupancyGrid in the map frame for the future planner
(and RViz). It does NOT touch the command path — collision_guard stays the reflex.

v2 (later): tag cells with the drone's z (map->base translation.z, from ToF/baro) for a
2.5D height-band map (fly over/under partial obstacles). The occupancy build is isolated
so that drops in without reshaping the node.
"""

import math
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import (qos_profile_sensor_data, QoSProfile, HistoryPolicy,
                       ReliabilityPolicy, DurabilityPolicy)
from rclpy.executors import ExternalShutdownException

from nav_msgs.msg import OccupancyGrid, MapMetaData
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener, TransformException

from px4_teleop.common.transforms import get_euler_from_quaternion
from px4_teleop.common.costmap import build_cost
from px4_teleop.common.occgrid import world_to_cell_arr


class LocalCostmap(Node):
    def __init__(self):
        super().__init__('local_costmap')

        self.map_topic = self.declare_parameter('map_topic', '/map').value
        self.scan_topic = self.declare_parameter('scan_topic', '/scan').value
        self.costmap_topic = self.declare_parameter('costmap_topic', '/costmap').value
        self.global_frame = self.declare_parameter('global_frame', 'map').value
        self.robot_frame = self.declare_parameter('robot_frame', 'custom_x500_0').value
        self.window_size = self.declare_parameter('window_size', 3.0).value
        # MUST equal global_costmap's. It is the measured swept radius and it
        # defines the traversable set for both planners.
        self.inscribed_radius = self.declare_parameter('inscribed_radius', 0.39).value
        self.inflation_radius = self.declare_parameter('inflation_radius', 0.9).value
        self.cost_scaling_factor = self.declare_parameter('cost_scaling_factor', 10.0).value
        # Stricter than the global map on purpose: inside the window the path
        # should be pulled hard onto the corridor centre.
        self.clearance_weight = self.declare_parameter('clearance_weight', 45.0).value
        self.clearance_power = self.declare_parameter('clearance_power', 1.0).value
        # FIXED normaliser, NOT the window maximum -- a windowed max bleeds a
        # nearby room's width back into a corridor. Measured and rejected; see
        # common/costmap.shape_cost.
        self.clearance_max = self.declare_parameter('clearance_max', 3.0).value
        self.occupied_threshold = self.declare_parameter('occupied_threshold', 50).value
        self.unknown_as_obstacle = self.declare_parameter('unknown_as_obstacle', False).value
        self.update_rate = self.declare_parameter('update_rate', 4.0).value

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.map = None
        self.map_arr = None      # cached reshape (rebuilt only when /map changes)
        self.scan = None

        # TRANSIENT_LOCAL, matching global_costmap. slam_toolbox publishes /map
        # latched, and a VOLATILE subscriber gets nothing until the next update
        # -- so this node sat with self.map = None and published no costmap at
        # all, silently, while local_planner logged 965 stale-costmap warnings.
        map_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, self.map_topic, self._map_cb, map_qos)
        self.create_subscription(LaserScan, self.scan_topic, self._scan_cb, qos_profile_sensor_data)
        self.pub = self.create_publisher(OccupancyGrid, self.costmap_topic, 1)

        self.timer = self.create_timer(1.0 / self.update_rate, self._build)
        self.get_logger().info(
            f'local_costmap: {self.window_size} m window, shared cost model '
            f'(inscribed {self.inscribed_radius}, cs={self.cost_scaling_factor}, '
            f'clearance_weight={self.clearance_weight}), '
            f'{self.update_rate} Hz -> {self.costmap_topic}')

    # ---- inputs ----
    def _map_cb(self, msg):
        self.map = msg
        # reshape once per map update (rare), not per build cycle
        self.map_arr = np.asarray(msg.data, dtype=np.int16).reshape(
            msg.info.height, msg.info.width)

    def _scan_cb(self, msg):
        self.scan = msg

    def _lookup_xy_yaw(self, child):
        t = self.tf_buffer.lookup_transform(self.global_frame, child, rclpy.time.Time())
        tr = t.transform.translation
        q = t.transform.rotation
        _, _, yaw = get_euler_from_quaternion(q.w, q.x, q.y, q.z)
        return tr.x, tr.y, yaw

    # ---- build ----
    def _build(self):
        # Say WHY nothing is being published. Silence here cost a flight: the
        # node logged its startup line and then nothing for 12 minutes while
        # local_planner starved, and there was no way to tell which of the two
        # preconditions was missing.
        if self.map is None or self.map_arr is None:
            self.get_logger().warn(
                f'no {self.map_topic} yet, publishing no costmap '
                f'(is slam_toolbox up?)', throttle_duration_sec=5.0)
            return
        try:
            cx, cy, _ = self._lookup_xy_yaw(self.robot_frame)
        except TransformException:
            self.get_logger().warn(
                f'no transform {self.global_frame} -> {self.robot_frame}, '
                f'publishing no costmap', throttle_duration_sec=5.0)
            return

        res = self.map.info.resolution
        n = max(1, int(round(self.window_size / res)))
        origin_x = cx - (n * res) / 2.0
        origin_y = cy - (n * res) / 2.0

        info = MapMetaData()
        info.resolution = res
        info.width = info.height = n
        info.origin.position.x = origin_x
        info.origin.position.y = origin_y
        info.origin.orientation.w = 1.0

        occ = np.zeros((n, n), dtype=bool)
        unk = np.zeros((n, n), dtype=bool)

        # --- static layer: slice /map into the window (assumes costmap res == map res) ---
        mox = self.map.info.origin.position.x
        moy = self.map.info.origin.position.y
        H, W = self.map_arr.shape
        row0 = int(round((origin_y - moy) / res))
        col0 = int(round((origin_x - mox) / res))
        r_lo, r_hi = max(0, row0), min(H, row0 + n)
        c_lo, c_hi = max(0, col0), min(W, col0 + n)
        if r_hi > r_lo and c_hi > c_lo:
            sub = self.map_arr[r_lo:r_hi, c_lo:c_hi]
            rs = slice(r_lo - row0, r_hi - row0)
            cs = slice(c_lo - col0, c_hi - col0)
            occ[rs, cs] = sub >= self.occupied_threshold
            unk[rs, cs] = sub < 0
        # Window cells outside /map entirely are unknown, not free: the global
        # map treats unexplored space as -1 and the two must agree, or the local
        # planner would happily route off the edge of what has been mapped.
        outside = np.ones((n, n), dtype=bool)
        if r_hi > r_lo and c_hi > c_lo:
            outside[r_lo - row0:r_hi - row0, c_lo - col0:c_hi - col0] = False
        unk |= outside

        # --- obstacle layer: current /scan into the window (fresh each cycle) ---
        if self.scan is not None:
            try:
                tx, ty, yaw = self._lookup_xy_yaw(self.scan.header.frame_id)
                sc = self.scan
                ang = sc.angle_min + np.arange(len(sc.ranges)) * sc.angle_increment
                r = np.asarray(sc.ranges, dtype=np.float32)
                valid = np.isfinite(r) & (r >= sc.range_min) & (r <= sc.range_max)
                r = r[valid]
                ang = ang[valid]
                xs = r * np.cos(ang)
                ys = r * np.sin(ang)
                cyaw, syaw = math.cos(yaw), math.sin(yaw)
                mx = tx + xs * cyaw - ys * syaw
                my = ty + xs * syaw + ys * cyaw
                rows, cols = world_to_cell_arr(info, mx, my)
                inb = (rows >= 0) & (rows < n) & (cols >= 0) & (cols < n)
                occ[rows[inb], cols[inb]] = True
                # A live return proves the cell is observed, so it can no longer
                # be unknown -- otherwise a scan hit beyond the edge of /map
                # would be both occupied and -1.
                unk[rows[inb], cols[inb]] = False
            except TransformException:
                pass

        # --- inflation: the SAME model global_costmap uses ---
        cost = build_cost(occ, unk, res, self.inscribed_radius,
                          self.inflation_radius, self.cost_scaling_factor,
                          self.clearance_weight, self.clearance_power,
                          self.clearance_max, self.unknown_as_obstacle)

        # --- publish ---
        grid = OccupancyGrid()
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.header.frame_id = self.global_frame
        grid.info = info
        grid.data = cost.flatten().tolist()   # row-major, from bottom-left origin
        self.pub.publish(grid)


def main(args=None):
    rclpy.init(args=args)
    node = LocalCostmap()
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
