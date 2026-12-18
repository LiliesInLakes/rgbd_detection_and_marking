#!/usr/bin/env python3
"""Layered costmap with Nav2-style exponential inflation.

Mirrors Nav2's costmap_2d model in one lightweight node (no plugin / lifecycle
framework). Layers:

  1. static    - full SLAM /map occupancy (occupied -> 100, unknown -> -1)
  2. obstacle  - live /scan hits (-> 100), rebuilt fresh each cycle (persistence
                 via /map; no mark/clear bookkeeping)
  3. inflation - Nav2 exponential decay from the fused obstacle set

Master = static + obstacle, then inflated. Cost scale follows /map (0..100):
  100 obstacle | 99 inscribed plateau (drone core) | 1..98 exponential band |
  0 free | -1 unknown.

Unknown cells are always untraversable (they stay -1). `unknown_as_obstacle`
only decides whether they additionally SEED inflation, Nav2-style. It defaults
OFF: seeding from unknown puts a 99 plateau around every frontier, and a
frontier is unknown-adjacent by definition, so it makes the one thing the
explorer is trying to reach unreachable.

Nav2 curve ported from inflation_layer.hpp computeCost:
  d == 0                 -> 100               (LETHAL 254)
  0 < d <= inscribed     -> 99                (INSCRIBED_INFLATED 253)
  inscribed < d          -> 98*exp(-cs*(d - inscribed)), clipped [1, 98]
with cs = cost_scaling_factor, applied only out to inflation_radius.

Publishes /costmap_global plus /costmap_global/layers/{static,obstacle,inflation}.
Planning substrate / visual reference only - not a controller.
"""

import math

import numpy as np
from scipy.ndimage import distance_transform_edt

import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, DurabilityPolicy, ReliabilityPolicy,
                       HistoryPolicy, qos_profile_sensor_data)
from rclpy.executors import ExternalShutdownException
from tf2_ros import Buffer, TransformListener, TransformException

from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan

from px4_teleop.common.occgrid import array_from_grid
from px4_teleop.common.transforms import get_euler_from_quaternion
from px4_teleop.common.costmap import shape_cost


class GlobalCostmap(Node):
    def __init__(self):
        super().__init__('global_costmap')
        p = self.declare_parameter

        self.map_topic = p('map_topic', '/map').value
        self.scan_topic = p('scan_topic', '/scan').value
        self.costmap_topic = p('costmap_topic', '/costmap_global').value
        self.layers_prefix = p('layers_prefix', '/costmap_global/layers').value
        self.global_frame = p('global_frame', 'map').value
        self.robot_frame = p('robot_frame', 'custom_x500_0').value

        self.update_rate = p('update_rate', 1.0).value

        self.static_layer = p('static_layer', True).value
        self.obstacle_layer = p('obstacle_layer', True).value
        self.inflation_layer = p('inflation_layer', True).value
        self.publish_layers = p('publish_layers', True).value

        self.occupied_threshold = p('occupied_threshold', 50).value
        self.unknown_as_obstacle = p('unknown_as_obstacle', False).value

        self.inscribed_radius = p('inscribed_radius', 0.39).value
        self.inflation_radius = p('inflation_radius', 0.4).value
        self.cost_scaling_factor = p('cost_scaling_factor', 10.0).value

        # Clearance term. The Nav2 exponential is truncated at inflation_radius,
        # so every cell further than that from a wall is cost 0 and the field is
        # FLAT -- in a 6 m room, 45 of 61 cells across it tie at the minimum, and
        # the planners' cost_weight has nothing to descend. This term is
        # normalised against the widest clearance on the map instead of a fixed
        # radius, so it never saturates and open areas keep a gradient toward
        # their centre. clearance_weight = 0 reproduces the old field exactly.
        self.clearance_weight = p('clearance_weight', 30.0).value
        self.clearance_power = p('clearance_power', 1.0).value
        # The normaliser. Fixed on purpose: scaling against the widest clearance
        # actually observed would reshape every corridor's cost the moment
        # exploration opened somewhere wider. Anything roomier counts as equal.
        self.clearance_max = p('clearance_max', 3.0).value

        map_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(OccupancyGrid, self.map_topic, self._map_cb, map_qos)
        self.create_subscription(LaserScan, self.scan_topic, self._scan_cb,
                                 qos_profile_sensor_data)

        self.pub_master = self.create_publisher(OccupancyGrid, self.costmap_topic, 1)
        if self.publish_layers:
            self.pub_static = self.create_publisher(
                OccupancyGrid, f'{self.layers_prefix}/static', 1)
            self.pub_obstacle = self.create_publisher(
                OccupancyGrid, f'{self.layers_prefix}/obstacle', 1)
            self.pub_inflation = self.create_publisher(
                OccupancyGrid, f'{self.layers_prefix}/inflation', 1)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(1.0 / self.update_rate, self._timer_cb)

        self._map = None
        self._scan = None
        self.get_logger().info(
            f'global_costmap (layered): {self.map_topic} + {self.scan_topic} -> '
            f'{self.costmap_topic} | inflate to {self.inflation_radius} m '
            f'(inscribed {self.inscribed_radius}, cs={self.cost_scaling_factor})')

    # ---- inputs ----
    def _map_cb(self, msg):
        self._map = msg

    def _scan_cb(self, msg):
        self._scan = msg

    # ---- build ----
    def _timer_cb(self):
        if self._map is None:
            return
        try:
            self._build(self._map)
        except Exception as e:  # noqa: BLE001 - never kill the timer
            self.get_logger().warn(f'build failed: {e}')

    def _build(self, msg):
        info = msg.info
        res = info.resolution
        ox, oy = info.origin.position.x, info.origin.position.y
        H, W = info.height, info.width
        arr = array_from_grid(msg)

        # ---- static layer ----
        occ_s = arr >= self.occupied_threshold
        unk = arr == -1

        # ---- obstacle layer: current /scan hits -> global grid cells ----
        occ_o = np.zeros((H, W), dtype=bool)
        if self.obstacle_layer and self._scan is not None:
            sc = self._scan
            try:
                t = self.tf_buffer.lookup_transform(
                    self.global_frame, sc.header.frame_id, rclpy.time.Time())
            except TransformException:
                pass
            else:
                tr, q = t.transform.translation, t.transform.rotation
                _, _, yaw = get_euler_from_quaternion(q.w, q.x, q.y, q.z)
                ang = sc.angle_min + np.arange(len(sc.ranges)) * sc.angle_increment
                r = np.asarray(sc.ranges, dtype=np.float32)
                valid = np.isfinite(r) & (r >= sc.range_min) & (r <= sc.range_max)
                r, ang = r[valid], ang[valid]
                cy, sy = math.cos(yaw), math.sin(yaw)
                mx = tr.x + r * np.cos(ang) * cy - r * np.sin(ang) * sy
                my = tr.y + r * np.cos(ang) * sy + r * np.sin(ang) * cy
                cols = np.floor((mx - ox) / res).astype(int)
                rows = np.floor((my - oy) / res).astype(int)
                inb = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
                occ_o[rows[inb], cols[inb]] = True

        occ = occ_s | occ_o

        # ---- base cost (no inflation) ----
        cost = np.zeros((H, W), dtype=np.int8)
        cost[occ] = 100
        if unk.any():
            cost[unk] = -1

        # ---- inflation: Nav2 exponential decay ----
        if self.inflation_layer:
            blocked = occ | unk if self.unknown_as_obstacle else occ
            if blocked.any():
                dist = distance_transform_edt(~blocked) * res
            else:
                dist = np.full((H, W), self.inflation_radius + 1.0)
            free = ~occ & ~unk
            plateau = free & (dist > 0) & (dist <= self.inscribed_radius)
            beyond = free & (dist > self.inscribed_radius)
            cost[plateau] = 99
            if beyond.any():
                cost[beyond] = self._shape(dist[beyond])

        # ---- publish ----
        self._publish(self.pub_master, info, cost)
        if self.publish_layers:
            static = np.zeros((H, W), dtype=np.int8)
            static[occ_s] = 100
            if unk.any():
                static[unk] = -1
            self._publish(self.pub_static, info, static)

            obstacle = np.zeros((H, W), dtype=np.int8)
            obstacle[occ_o] = 100
            self._publish(self.pub_obstacle, info, obstacle)

            inflation = np.zeros((H, W), dtype=np.int8)
            inflation[occ] = 100
            if unk.any():
                inflation[unk] = -1
            if self.inflation_layer:
                inflation[free] = cost[free]
            self._publish(self.pub_inflation, info, inflation)

    def _shape(self, d):
        """Cost for the free cells outside the inscribed plateau.

        The model itself lives in `common/costmap.shape_cost` so that
        `local_costmap` scores a cell exactly the same way; the two maps differ
        only in their parameters (looser global, stricter local -- see
        ARCHITECTURE 7e). Keep this wrapper thin.
        """
        return shape_cost(d, self.inscribed_radius, self.inflation_radius,
                          self.cost_scaling_factor, self.clearance_weight,
                          self.clearance_power, self.clearance_max)

    def _publish(self, pub, info, cost):
        grid = OccupancyGrid()
        grid.header.frame_id = self.global_frame
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.info = info
        grid.data = cost.flatten().tolist()
        pub.publish(grid)


def main(args=None):
    rclpy.init(args=args)
    node = GlobalCostmap()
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
