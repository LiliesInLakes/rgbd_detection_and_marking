#!/usr/bin/env python3
"""Windowed directional planner: one short path inside the local costmap.

Plans from the centre of the /costmap window (drone position) to the window-edge
cell best aligned with the bearing to the nearest frontier, or straight to the
frontier when it lies inside the window. A traversable goal is always picked
while the drone sits in free space, so a path is ALWAYS published — no global
whole-path-in-one-go search, no giving up on "unreachable" frontiers.

Costs come straight from /costmap (0 free .. 100 lethal; 100 -> blocked). One
skimage MCP_Geometric.find_costs([centre]) per recompute on the ~30x30 window.
Recompute is capped at `min_interval` (1 Hz), triggered by a new /costmap or
bearing or drone movement past `move_threshold`.

Publishes one LINE_STRIP on /nav/planned_paths (frame = map) per recompute.
"""

import math

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException

from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Point, PoseArray
from std_msgs.msg import ColorRGBA, Float32
from visualization_msgs.msg import Marker, MarkerArray


class DijkstraPlanner(Node):
    def __init__(self):
        super().__init__('dijkstra_planner')

        self.costmap_topic = self.declare_parameter('costmap_topic', '/costmap').value
        self.frontiers_topic = self.declare_parameter('frontiers_topic', '/nav/frontiers').value
        self.bearing_topic = self.declare_parameter('bearing_topic', '/nav/frontier_bearing').value
        self.distance_topic = self.declare_parameter('distance_topic', '/nav/frontier_distance').value
        self.paths_topic = self.declare_parameter('paths_topic', '/nav/planned_paths').value
        self.global_frame = self.declare_parameter('global_frame', 'map').value

        self.min_interval = self.declare_parameter('min_interval', 1.0).value
        self.move_threshold = self.declare_parameter('move_threshold', 0.3).value
        self.line_width = self.declare_parameter('line_width', 0.08).value
        self.cost_penalty = self.declare_parameter('cost_penalty', 0.05).value
        self.bearing_hysteresis_deg = self.declare_parameter('bearing_hysteresis_deg', 15.0).value

        self._costmap = None
        self._frontiers = []
        self._bearing = None
        self._distance = None
        self._aim = None
        self._dirty = False
        self._last_run = None
        self._last_center = None

        self.create_subscription(OccupancyGrid, self.costmap_topic, self._costmap_cb, 1)
        self.create_subscription(PoseArray, self.frontiers_topic, self._frontiers_cb, 1)
        self.create_subscription(Float32, self.bearing_topic, self._bearing_cb, 1)
        self.create_subscription(Float32, self.distance_topic, self._distance_cb, 1)
        self.pub_paths = self.create_publisher(MarkerArray, self.paths_topic, 1)

        self.timer = self.create_timer(self.min_interval, self._timer_cb)
        self.get_logger().info(
            f'dijkstra_planner: {self.costmap_topic} + {self.bearing_topic} -> {self.paths_topic}, '
            f'recompute <= {self.min_interval:.1f} Hz')

    # ---- inputs ----
    def _costmap_cb(self, msg):
        self._costmap = msg
        self._dirty = True

    def _frontiers_cb(self, msg):
        self._frontiers = list(msg.poses)
        self._dirty = True

    def _bearing_cb(self, msg):
        if self._bearing != msg.data:
            self._bearing = msg.data
            self._dirty = True

    def _distance_cb(self, msg):
        self._distance = msg.data

    # ---- throttle ----
    def _timer_cb(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self._last_run is not None and now < self._last_run + self.min_interval:
            return
        if self._costmap is None:
            return

        center = self._window_center()
        moved = False
        if self._last_center is None:
            moved = True
        else:
            dx = center[0] - self._last_center[0]
            dy = center[1] - self._last_center[1]
            moved = math.hypot(dx, dy) > self.move_threshold
        self._last_center = center

        if self._dirty or moved:
            self._dirty = False
            self._last_run = now
            self._replan(center)

    def _window_center(self):
        cm = self._costmap
        res = cm.info.resolution
        return (cm.info.origin.position.x + cm.info.width * res / 2.0,
                cm.info.origin.position.y + cm.info.height * res / 2.0)

    # ---- planning ----
    def _replan(self, center=None):
        try:
            from skimage.graph import MCP_Geometric
        except ImportError:
            self.get_logger().error('scikit-image not installed: apt install python3-skimage')
            return

        cm = self._costmap
        res = cm.info.resolution
        ox = cm.info.origin.position.x
        oy = cm.info.origin.position.y
        h, w = cm.info.height, cm.info.width
        arr = np.asarray(cm.data, dtype=np.int8).reshape(h, w).astype(np.float64)

        costs = np.where(arr >= 100.0, np.inf, 1.0 + 98.0 * (arr / 100.0))
        if center is None:
            center = (ox + w * res / 2.0, oy + h * res / 2.0)
        sr = int(round((center[1] - oy) / res - 0.5))
        sc = int(round((center[0] - ox) / res - 0.5))

        self._update_aim()

        markers = MarkerArray()

        start = Marker()
        start.ns = 'planner'
        start.id = 10000
        start.type = Marker.SPHERE
        start.action = Marker.ADD
        start.header.frame_id = self.global_frame
        start.header.stamp = self.get_clock().now().to_msg()
        start.pose.position.x = center[0]
        start.pose.position.y = center[1]
        start.pose.orientation.w = 1.0
        start.scale.x = start.scale.y = start.scale.z = 0.25
        start.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0)
        markers.markers.append(start)

        if not (0 <= sr < h and 0 <= sc < w and np.isfinite(costs[sr, sc])):
            self._publish_clear(markers)
            return

        mcp = MCP_Geometric(costs)
        mcp.find_costs([(sr, sc)])

        goal = self._pick_goal(mcp, costs, res, ox, oy)
        if goal is None:
            self._publish_clear(markers)
            return

        path = mcp.traceback(goal)

        line = Marker()
        line.ns = 'dijkstra_paths'
        line.id = 0
        line.type = Marker.LINE_STRIP
        line.action = Marker.ADD
        line.header.frame_id = self.global_frame
        line.header.stamp = self.get_clock().now().to_msg()
        line.pose.orientation.w = 1.0
        line.scale.x = self.line_width
        line.color = ColorRGBA(r=0.0, g=1.0, b=0.6, a=0.95)
        for r, c in path:
            q = Point()
            q.x = float(ox + (c + 0.5) * res)
            q.y = float(oy + (r + 0.5) * res)
            q.z = 0.0
            line.points.append(q)
        markers.markers.append(line)
        self.pub_paths.publish(markers)
        self.get_logger().info(
            f'planned: {len(path)} cells, goal (r={goal[0]}, c={goal[1]}) '
            f'bearing={math.degrees(self._bearing) if self._bearing is not None else float("nan"):.0f} deg')

    def _publish_clear(self, markers=None):
        """Publish only this node's markers, dropping the stale path.

        Marker.DELETEALL is global in RViz - it wipes every MarkerArray topic in
        the same display, including other planner nodes' overlays. Both ids here
        are fixed, so delete them by namespace instead.
        """
        out = markers if markers is not None else MarkerArray()
        stamp = self.get_clock().now().to_msg()
        for ns, mid in (('planner', 10000), ('dijkstra_paths', 0)):
            d = Marker()
            d.ns = ns
            d.id = mid
            d.action = Marker.DELETE
            d.header.frame_id = self.global_frame
            d.header.stamp = stamp
            out.markers.append(d)
        self.pub_paths.publish(out)

    # ---- goal selection ----
    def _pick_goal(self, mcp, costs, res, ox, oy):
        h, w = costs.shape
        sr, sc = int(h // 2), int(w // 2)

        inside = self._frontier_in_window(costs, res, ox, oy)
        if inside is not None:
            return inside

        if self._aim is None:
            return self._best_escape(costs)

        rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        boundary = (rows == 0) | (rows == h - 1) | (cols == 0) | (cols == w - 1)
        fin = np.isfinite(costs)
        cand = boundary & fin
        if not cand.any():
            return self._best_escape(costs)

        br = rows[cand].astype(np.float64)
        bc = cols[cand].astype(np.float64)
        dx = bc - sc
        dy = br - sr
        d = np.hypot(dx, dy)
        d[d < 1e-6] = 1.0
        align = (dx / d) * self._aim[0] + (dy / d) * self._aim[1]
        cost_mod = costs[br.astype(int), bc.astype(int)]
        score = align - self.cost_penalty * (cost_mod - 1.0)
        bi = int(np.argmax(score))
        return (int(br[bi]), int(bc[bi]))

    def _frontier_in_window(self, costs, res, ox, oy):
        """Nearest frontier's cell, if it lies INSIDE the window and is reachable."""
        if not self._frontiers:
            return None
        h, w = costs.shape
        best = None
        for p in self._frontiers:
            c = (p.position.x - ox) / res
            r = (p.position.y - oy) / res
            if not (-0.5 <= c < w - 0.5 and -0.5 <= r < h - 0.5):
                continue
            ri, ci = int(round(r - 0.5)), int(round(c - 0.5))
            if 0 <= ri < h and 0 <= ci < w and np.isfinite(costs[ri, ci]):
                best = (ri, ci)
                break
        return best

    def _best_escape(self, costs):
        """Lowest-cost traversable cell anywhere in the window (always-feasible)."""
        flat = costs.ravel()
        fin = np.isfinite(flat)
        if not fin.any():
            return None
        i = int(np.nanargmin(np.where(fin, flat, np.inf)))
        return np.unravel_index(i, costs.shape)

    def _update_aim(self):
        """Commit a new bearing only if it differs from the current aim by > hysteresis."""
        if self._bearing is None or not math.isfinite(self._bearing):
            self._aim = None
            return
        bx = math.cos(self._bearing)
        by = math.sin(self._bearing)
        if self._aim is None:
            self._aim = (bx, by)
            return
        dot = bx * self._aim[0] + by * self._aim[1]
        if dot < math.cos(math.radians(self.bearing_hysteresis_deg)):
            self._aim = (bx, by)


def main(args=None):
    rclpy.init(args=args)
    node = DijkstraPlanner()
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