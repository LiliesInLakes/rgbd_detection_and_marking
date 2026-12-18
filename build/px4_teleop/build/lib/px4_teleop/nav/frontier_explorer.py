#!/usr/bin/env python3
"""Frontier detection following Yamauchi (1997), "A Frontier-Based Approach
for Autonomous Exploration", Section 2.2.

Cell classes (paper -> OccupancyGrid):
  open     : 0 <= value < free_threshold
  unknown  : value == -1
  occupied : everything else
A frontier edge cell is an open cell adjacent (4-connected) to an unknown cell.
Adjacent edge cells are grouped into regions (8-connected); regions smaller
than roughly the robot size are discarded.

Publishes:
  /nav/frontier_markers  (visualization_msgs/MarkerArray) -> frontier cells as
                          colored POINTS, centroid spheres, bare-index labels
  /nav/frontiers         (geometry_msgs/PoseArray) -> centroids for the
                          multi-path planner
  /nav/frontier_bearing  (std_msgs/Float32) -> bearing to nearest frontier
  /nav/frontier_distance (std_msgs/Float32) -> distance to nearest frontier

Vectorized: cell classification + unknown-adjacency are numpy ops; region
grouping uses scipy.ndimage.label (8-connected, equivalent to the paper's BFS).
Recompute is throttled to `min_interval` and only triggered by a new /map.
"""

import math

import numpy as np
from scipy.ndimage import label

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
from tf2_ros import Buffer, TransformListener, TransformException

from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Point, Pose, PoseArray
from std_msgs.msg import ColorRGBA, Float32
from visualization_msgs.msg import Marker, MarkerArray

from px4_teleop.common import occgrid
from px4_teleop.common.colour import hue_rgba_id


class FrontierExplorer(Node):
    def __init__(self):
        super().__init__('frontier_explorer')

        self.map_topic = self.declare_parameter('map_topic', '/map').value
        self.markers_topic = self.declare_parameter('markers_topic', '/nav/frontier_markers').value
        self.frontiers_topic = self.declare_parameter('frontiers_topic', '/nav/frontiers').value
        self.bearing_topic = self.declare_parameter('bearing_topic', '/nav/frontier_bearing').value
        self.distance_topic = self.declare_parameter('distance_topic', '/nav/frontier_distance').value
        self.global_frame = self.declare_parameter('global_frame', 'map').value
        self.robot_frame = self.declare_parameter('robot_frame', 'custom_x500_0').value
        self.min_interval = self.declare_parameter('min_interval', 1.0).value
        self.free_threshold = self.declare_parameter('free_threshold', 25).value
        self.min_frontier_size = self.declare_parameter('min_frontier_size', 0.3).value
        self.match_radius = self.declare_parameter('match_radius', 0.75).value

        # slam_toolbox /map is latched (transient local)
        map_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(OccupancyGrid, self.map_topic, self._map_cb, map_qos)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self._map = None
        self._map_stamp = None
        self._dirty = False
        self._next_id = 0
        self._tracks = []      # previous frame: [{'id': int, 'x': float, 'y': float}]
        self._published_ids = set()   # frontier ids currently on screen

        self.pub_markers = self.create_publisher(MarkerArray, self.markers_topic, 10)
        self.pub_centroids = self.create_publisher(PoseArray, self.frontiers_topic, 10)
        self.pub_bearing = self.create_publisher(Float32, self.bearing_topic, 1)
        self.pub_distance = self.create_publisher(Float32, self.distance_topic, 1)

        self.timer = self.create_timer(self.min_interval, self._timer_cb)
        self.get_logger().info(
            f'frontier_explorer (Yamauchi): {self.map_topic} -> {self.markers_topic}, '
            f'free < {self.free_threshold}, min frontier {self.min_frontier_size} m')

    def _map_cb(self, msg):
        self._dirty = True
        if self._map_stamp == msg.header.stamp:
            return
        self._map_stamp = msg.header.stamp
        self._map = msg

    def _timer_cb(self):
        if not self._dirty or self._map is None:
            return
        self._dirty = False
        self._run()

    # ---- core (Yamauchi) ----
    def _run(self):
        info = self._map.info
        h, w = info.height, info.width
        if h == 0 or w == 0:
            return

        min_cells = max(1, math.ceil(self.min_frontier_size / info.resolution))
        grid = np.asarray(self._map.data, dtype=np.int16).reshape(h, w)

        frontier = self._detect_frontier_cells(grid)
        regions = self._group_regions(frontier, min_cells)

        centroids = []
        for cells in regions:
            xs, ys = occgrid.cell_to_world_arr(info, cells[:, 0], cells[:, 1])
            centroids.append((float(xs.mean()), float(ys.mean())))

        ids = self._associate(centroids)

        self._publish(info, regions, ids)
        self._publish_centroids(info, centroids, ids)
        self._publish_bearing(centroids)
        self.get_logger().info(
            f'{int(frontier.sum())} frontier cells, {len(regions)} frontiers '
            f'(min {min_cells} cells)', throttle_duration_sec=2.0)

    def _detect_frontier_cells(self, grid):
        """Open cells with at least one 4-connected unknown neighbour."""
        unknown = grid == -1
        free = (grid >= 0) & (grid < self.free_threshold)

        u = np.pad(unknown, 1, constant_values=False)
        near_unknown = (u[:-2, 1:-1] | u[2:, 1:-1] |      # up, down
                        u[1:-1, :-2] | u[1:-1, 2:])       # left, right
        return free & near_unknown

    def _group_regions(self, frontier, min_cells):
        """8-connected grouping (scipy label == paper's BFS); drop small regions."""
        labels, _ = label(frontier, structure=np.ones((3, 3)))
        counts = np.bincount(labels.ravel())
        small = np.where(counts < min_cells)[0]
        labels[np.isin(labels, small)] = 0

        regions = []
        for lab in np.unique(labels):
            if lab == 0:
                continue
            regions.append(np.argwhere(labels == lab))
        regions.sort(key=len, reverse=True)
        return regions

    # ---- helpers ----
    # (cells<->world conversion lives in common/occgrid; shared with the planner)

    # ---- persistent ids ----
    def _associate(self, centroids):
        """Greedy nearest-centroid matching vs the previous frame.

        A current frontier inherits the id of the nearest unmatched previous
        track within `match_radius`; otherwise it gets a fresh monotonic id.
        Previous tracks that matched nothing are considered resolved (explored).
        Returns ids aligned with `centroids`.
        """
        ids = []
        used = set()
        for cx, cy in centroids:
            best = None
            best_d = self.match_radius
            for t in self._tracks:
                if t['id'] in used:
                    continue
                d = math.hypot(cx - t['x'], cy - t['y'])
                if d < best_d:
                    best_d = d
                    best = t
            if best is not None:
                used.add(best['id'])
                ids.append(best['id'])
            else:
                self._next_id += 1
                ids.append(self._next_id)

        for t in self._tracks:
            if t['id'] not in used:
                self.get_logger().info(f'frontier {t["id"]} resolved (explored)')

        self._tracks = [{'id': fid, 'x': cx, 'y': cy}
                        for fid, (cx, cy) in zip(ids, centroids)]
        return ids

    # ---- output ----
    def _publish(self, info, regions, ids):
        header = self._map.header
        markers = MarkerArray()
        live_ids = set()

        for i, cells in enumerate(regions):
            fid = ids[i]
            live_ids.add(fid)
            xs, ys = occgrid.cell_to_world_arr(info, cells[:, 0], cells[:, 1])
            col = hue_rgba_id(fid)

            pts = Marker()
            pts.header = header
            pts.ns = 'frontier_cells'
            pts.id = fid
            pts.type = Marker.POINTS
            pts.action = Marker.ADD
            pts.scale.x = pts.scale.y = info.resolution
            pts.color = col
            pts.pose.orientation.w = 1.0
            pts.points = [Point(x=float(x), y=float(y), z=0.02) for x, y in zip(xs, ys)]
            markers.markers.append(pts)

            cx, cy = float(xs.mean()), float(ys.mean())
            sphere = Marker()
            sphere.header = header
            sphere.ns = 'frontier_centroids'
            sphere.id = fid
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position.x, sphere.pose.position.y = cx, cy
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.15
            sphere.color = col
            markers.markers.append(sphere)

            label_m = Marker()
            label_m.header = header
            label_m.ns = 'frontier_labels'
            label_m.id = fid
            label_m.type = Marker.TEXT_VIEW_FACING
            label_m.action = Marker.ADD
            label_m.pose.position.x, label_m.pose.position.y = cx, cy
            label_m.pose.position.z = 0.3
            label_m.pose.orientation.w = 1.0
            label_m.scale.z = 0.15
            label_m.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            label_m.text = f'{fid}'
            markers.markers.append(label_m)

        # Retire only our own per-frontier markers that no longer exist. A
        # DELETEALL here would wipe every other MarkerArray topic in the same
        # RViz display (the other planner nodes publish on separate topics).
        for fid in sorted(self._published_ids - live_ids):
            for ns, mtype in (('frontier_cells', Marker.POINTS),
                              ('frontier_centroids', Marker.SPHERE),
                              ('frontier_labels', Marker.TEXT_VIEW_FACING)):
                d = Marker()
                d.header = header
                d.ns = ns
                d.id = fid
                d.type = mtype
                d.action = Marker.DELETE
                markers.markers.append(d)
        self._published_ids = live_ids

        self.pub_markers.publish(markers)

    def _publish_centroids(self, info, centroids, ids):
        """Structured centroid list (PoseArray) for the multi-path planner.

        pose.orientation.z carries the PERSISTENT frontier id (Quaternion has
        no yaw field; z is free here).
        """
        centroids_msg = PoseArray()
        centroids_msg.header = self._map.header
        for (cx, cy), fid in zip(centroids, ids):
            pose = Pose()
            pose.position.x, pose.position.y = cx, cy
            pose.orientation.w = 1.0
            pose.orientation.z = float(fid)
            centroids_msg.poses.append(pose)
        self.pub_centroids.publish(centroids_msg)

    def _publish_bearing(self, centroids):
        """Bearing/distance from the drone to the NEAREST frontier centroid."""
        bearing = Float32()
        distance = Float32()
        try:
            t = self.tf_buffer.lookup_transform(self.global_frame, self.robot_frame, rclpy.time.Time())
        except TransformException:
            bearing.data = float('nan')
            distance.data = float('nan')
            self.pub_bearing.publish(bearing)
            self.pub_distance.publish(distance)
            return

        tr = t.transform.translation
        best = None
        for cx, cy in centroids:
            dx = cx - tr.x
            dy = cy - tr.y
            d = math.hypot(dx, dy)
            if best is None or d < best[0]:
                best = (d, math.atan2(dy, dx))

        if best is None:
            bearing.data = float('nan')
            distance.data = float('nan')
        else:
            bearing.data = best[1]
            distance.data = best[0]
        self.pub_bearing.publish(bearing)
        self.pub_distance.publish(distance)


def main(args=None):
    rclpy.init(args=args)
    node = FrontierExplorer()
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