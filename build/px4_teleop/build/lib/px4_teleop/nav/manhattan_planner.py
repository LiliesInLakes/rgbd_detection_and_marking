#!/usr/bin/env python3
"""Turn-penalized A* to the closest frontier on the layered costmap.

Search state is (cell, heading) over 8 headings, so A* can see turns:
  - axis moves cost 1 per cell
  - diagonal moves cost sqrt(2) * (1 + diag_penalty) per cell
  - every heading change (45 or 90 degrees alike) costs turn_cost, so one
    clean L corner beats turning into a diagonal and back out (two turns)
  - diagonal steps may not cut between two blocked orthogonal neighbours
Effect: in open space with diag_penalty >~ 0.55 the path prefers L shapes; where
geometry makes axis-aligned routes expensive (diagonal corridors, slanted gaps)
a straight diagonal leg is taken instead of a staircase.
allow_diagonal=False gives a strict 4-connected Manhattan search.

The goal is NOT chosen here: the global_frontier_planner already ranks every
frontier by flood cost and publishes the single minimum-cost one on
/nav/closest_frontier. This node receives that goal and runs one goal-directed
A* (octile heuristic, admissible -> optimal) to it, then publishes the refined
path as ONE thick bold line (ns 'manhattan_path') and as a nav_msgs/Path on
/nav/path for path_follower to chase.

Cost scale (0..100): 0 free, 1..98 inflation gradient, 99 inscribed plateau,
100 obstacle, -1 unknown. Traversable = (cost >= 0) & (cost < free_threshold);
the default 99 therefore plans across free + gradient but never enters the
plateau / lethal / unknown. Safety margin comes from the costmap's own
inflation, so no planner-side clearance erosion is needed.

Visual planning only - not a controller.
"""

import heapq
import math

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from tf2_ros import Buffer, TransformListener, TransformException

from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import Point, PoseStamped
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from px4_teleop.common.occgrid import (array_from_grid, cell_to_world_arr,
                                        world_to_cell_arr,
                                        nearest_traversable_cell)
from px4_teleop.common.colour import named_rgba
from px4_teleop.common.path import densify

# (dr, dc) in circular order, so heading d and d+-1 differ by 45 degrees
DIRS8 = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


# ---------------------------------------------------------------- search
def _octile(dr, dc, diag):
    """Octile (8-connected) or Manhattan (4-connected) distance, in cells."""
    dr, dc = abs(dr), abs(dc)
    lo, hi = min(dr, dc), max(dr, dc)
    return (math.sqrt(2.0) - 1.0) * lo + hi if diag else lo + hi


def _turn_targets(d, headings, diag):
    """Heading indices reachable from d by a legal turn (45 and/or 90 deg)."""
    step = 1 if diag else 2
    return [d2 for d2 in ((d + step) % 8, (d - step) % 8,
                          (d + 2 * step) % 8, (d - 2 * step) % 8)
            if d2 in headings and d2 != d]


def a_star(trav, start, goal, turn_cost, diag_penalty, allow_diagonal=True,
           cell_mult=None):
    """Turn-penalized A* over (cell, heading). Returns (N, 2) cell path or None.

    `trav` is a boolean (H, W) grid; start/goal are (row, col) tuples that must
    be traversable. All headings are free at the start; the goal is accepted in
    any heading.

    `cell_mult` is an optional (H, W) float array >= 1.0 that scales the cost of
    entering each cell, derived from the costmap's inflation gradient so the
    search prefers the corridor centreline over the geometric shortest route.

    The octile/Manhattan heuristic ignores turn cost, the diagonal penalty and
    cell_mult. All three only ADD cost (cell_mult >= 1), so the unit-step
    heuristic stays a lower bound and A* stays admissible.
    """
    H, W = trav.shape
    cells = np.argwhere(trav)
    n = len(cells)
    if n == 0:
        return None
    idx = np.full((H, W), -1, dtype=np.int64)
    idx[cells[:, 0], cells[:, 1]] = np.arange(n)

    sk = idx[start[0], start[1]]
    gk = idx[goal[0], goal[1]]
    if sk < 0 or gk < 0:
        return None

    diag = bool(allow_diagonal)
    headings = list(range(8)) if diag else [0, 2, 4, 6]

    cr, cc = cells[:, 0], cells[:, 1]

    def trav_at(r, c):
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        out = np.zeros(len(r), dtype=bool)
        out[ok] = trav[r[ok], c[ok]]
        return out

    # per-heading move table: move_k2[d][k] = compact target, -1 if illegal;
    # move_cost[d][k] = cost of that move (per-cell, so the inflation gradient
    # can make wall-hugging cells expensive)
    move_k2 = {}
    move_cost = {}
    for d in headings:
        dr, dc = DIRS8[d]
        r2, c2 = cr + dr, cc + dc
        ok = trav_at(r2, c2)
        if dr != 0 and dc != 0:  # no diagonal corner-cutting
            ok &= trav_at(cr + dr, cc) & trav_at(cr, cc + dc)
            base = math.sqrt(2.0) * (1.0 + diag_penalty)
        else:
            base = 1.0
        k2 = np.full(n, -1, dtype=np.int64)
        k2[ok] = idx[r2[ok], c2[ok]]
        step = np.full(n, np.inf)
        if cell_mult is None:
            step[ok] = base
        else:
            step[ok] = base * cell_mult[r2[ok], c2[ok]]
        move_k2[d] = k2
        move_cost[d] = step

    turns = {d: _turn_targets(d, headings, diag) for d in headings}

    goal_r, goal_c = cells[gk]
    h = np.array([_octile(r - goal_r, c - goal_c, diag) for r, c in cells])

    dist = {}
    parent = {}
    heap = []
    for i, d in enumerate(headings):
        st = d * n + sk
        dist[st] = 0.0
        parent[st] = -1
        heapq.heappush(heap, (float(h[sk]), 0.0, st))

    end = -1
    while heap:
        f, g, st = heapq.heappop(heap)
        if g > dist.get(st, math.inf):
            continue  # stale heap entry
        k = st % n
        if k == gk:
            end = st
            break
        d = st // n

        k2 = move_k2[d][k]
        if k2 >= 0:
            ns = d * n + int(k2)
            ng = g + float(move_cost[d][k])
            if ng < dist.get(ns, math.inf):
                dist[ns] = ng
                parent[ns] = st
                heapq.heappush(heap, (ng + float(h[k2]), ng, ns))

        for d2 in turns[d]:
            ns = d2 * n + k
            ng = g + turn_cost
            if ng < dist.get(ns, math.inf):
                dist[ns] = ng
                parent[ns] = st
                heapq.heappush(heap, (ng + float(h[k]), ng, ns))

    if end < 0:
        return None

    path = []
    st = end
    while st != -1:
        k = st % n
        if not path or path[-1] != k:
            path.append(k)
        st = parent[st]
    return cells[np.asarray(path[::-1], dtype=np.int64)]


def corners(path):
    """Keep only the start, the turn points and the goal of a cell path."""
    if len(path) < 3:
        return path
    step = np.diff(path, axis=0)
    turn = np.any(step[1:] != step[:-1], axis=1)
    return path[np.concatenate([[True], turn, [True]])]


# ---------------------------------------------------------------- node
class ManhattanPlanner(Node):
    def __init__(self):
        super().__init__('manhattan_planner')
        p = self.declare_parameter

        self.costmap_topic = p('costmap_topic', '/costmap_global').value
        self.closest_topic = p('closest_topic', '/nav/closest_frontier').value
        self.paths_topic = p('paths_topic', '/nav/manhattan_path').value
        self.path_topic = p('path_topic', '/nav/path').value
        self.global_frame = p('global_frame', 'map').value
        self.robot_frame = p('robot_frame', 'custom_x500_0').value

        self.min_interval = p('min_interval', 1.0).value
        self.move_threshold = p('move_threshold', 0.5).value
        self.line_width = p('line_width', 0.12).value
        self.path_z = p('path_z', 0.06).value
        self.path_colour = p('path_colour', 'green').value

        self.free_threshold = p('free_threshold', 99).value  # free: 0 <= v < this
        self.cost_weight = p('cost_weight', 3.0).value             # centreline preference
        self.start_snap_cells = p('start_snap_cells', 10).value
        self.goal_snap_cells = p('goal_snap_cells', 10).value
        self.turn_cost = p('turn_cost', 5.0).value
        self.diag_penalty = p('diag_penalty', 0.6).value
        self.allow_diagonal = p('allow_diagonal', True).value
        self.max_segment = p('max_segment', 0.1).value  # m, resample spacing
        # Only replan when the committed route is actually through a wall, not
        # merely because the costmap changed. Turn this OFF once local deviation
        # exists: at that point the local layer owns obstacles and the global
        # route genuinely should not move.
        self.replan_if_blocked = p('replan_if_blocked', True).value

        self._colour = named_rgba(self.path_colour)

        self._costmap = None
        self._goal = None        # latest closest-frontier (x, y) or None
        self._goal_fid = None    # its persistent frontier id
        self._planned_fid = None  # the id the cached path was planned to
        self._path_pts = np.empty((0, 2))   # the committed route, map frame
        self._dirty = False
        self._last_start = None

        self.create_subscription(OccupancyGrid, self.costmap_topic,
                                 self._costmap_cb, 1)
        self.create_subscription(PoseStamped, self.closest_topic,
                                 self._closest_cb, 1)
        self.pub_paths = self.create_publisher(MarkerArray, self.paths_topic, 1)
        self.pub_path = self.create_publisher(Path, self.path_topic, 1)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(self.min_interval, self._timer_cb)

        self.get_logger().info(
            f'manhattan_planner (turn-penalized A*): {self.costmap_topic} + '
            f'{self.closest_topic} -> {self.paths_topic}, '
            f'free_threshold={self.free_threshold} turn_cost={self.turn_cost} '
            f'diag_penalty={self.diag_penalty} allow_diagonal={self.allow_diagonal} '
            f'cost_weight={self.cost_weight}')

    # ---- inputs ----
    def _costmap_cb(self, msg):
        self._costmap = msg
        self._dirty = True

    def _closest_cb(self, msg):
        x, y = msg.pose.position.x, msg.pose.position.y
        if x == 0.0 and y == 0.0:
            self._goal = None  # global planner signalled "no reachable frontier"
            self._goal_fid = None
        else:
            self._goal = (float(x), float(y))
            # The frontier id, not the position, is what decides a replan. A
            # centroid drifts a little every cycle as the map grows, so keying
            # on xy would replan constantly -- which is the churn this avoids.
            self._goal_fid = int(round(msg.pose.orientation.z))
        self._dirty = True

    def _timer_cb(self):
        if self._costmap is None:
            return
        try:
            t = self.tf_buffer.lookup_transform(
                self.global_frame, self.robot_frame, rclpy.time.Time())
        except TransformException:
            return
        sx, sy = t.transform.translation.x, t.transform.translation.y
        self._dirty = False

        why = self._replan_reason(sx, sy)
        if why is not None:
            self._replan(sx, sy, why)

        # ALWAYS publish, whatever happened above. Returning without publishing
        # lets /nav/path go stale, path_follower reads that as NO_PATH, and the
        # drone holds position -- which is why it used to freeze the moment a
        # frontier disappeared. A committed route is flown to its end even with
        # no goal at all.
        if len(self._path_pts) >= 2:
            if self._goal is None:
                # Serving a committed route with nothing to aim at is correct
                # (fly it to the end) but it is also a dead end, and nothing
                # else says so out loud. The one time this happened the only
                # evidence was a WARN buried in another node's log, and the
                # drone looked like it was ignoring its commands.
                self.get_logger().warn(
                    'no active goal: flying the committed route to its end and then '
                    'holding. Check global_frontier_planner -- a forced frontier that '
                    'no longer exists, or no reachable frontier at all.',
                    throttle_duration_sec=10.0)
            self._publish_cached()
        else:
            self._publish_clear(self._costmap.header)

    def _replan_reason(self, sx, sy):
        """Why this tick needs a new route, or None to keep flying the old one."""
        if self._goal is None:
            return None                       # nothing to aim at; fly what we have
        if not len(self._path_pts) or self._goal_fid != self._planned_fid:
            return 'goal'
        if self.replan_if_blocked:
            moved = (self._last_start is None or
                     math.hypot(sx - self._last_start[0], sy - self._last_start[1])
                     > self.move_threshold)
            if moved:
                self._last_start = (sx, sy)
                if self._path_blocked():
                    return 'blocked'
        return None

    def _path_blocked(self):
        """Report whether the committed route now crosses an untraversable cell."""
        msg = self._costmap
        arr = array_from_grid(msg)
        rows, cols = world_to_cell_arr(msg.info, self._path_pts[:, 0], self._path_pts[:, 1])
        h, w = arr.shape
        inb = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        if not inb.all():
            return True
        v = arr[rows[inb], cols[inb]]
        return bool(((v < 0) | (v >= self.free_threshold)).any())

    # ---- planning ----
    def _replan(self, sx, sy, why='goal'):
        msg = self._costmap
        info = msg.info
        arr = array_from_grid(msg)

        trav = (arr >= 0) & (arr < self.free_threshold)
        # Entering a cell costs more the closer it is to an obstacle, so A*
        # prefers the corridor centreline. >= 1.0 everywhere, which keeps the
        # octile heuristic admissible.
        cell_mult = 1.0 + self.cost_weight * (arr.clip(0).astype(float) / 98.0)

        start_r, start_c = world_to_cell_arr(info, sx, sy)
        start = nearest_traversable_cell(trav, int(start_r), int(start_c),
                                         self.start_snap_cells)
        if start is None:
            self.get_logger().warn('no traversable cell near drone; keeping the '
                                   'committed route', throttle_duration_sec=5.0)
            return

        gx, gy = self._goal
        gr, gc = world_to_cell_arr(info, gx, gy)
        goal = nearest_traversable_cell(trav, int(gr), int(gc), self.goal_snap_cells)
        if goal is None:
            self.get_logger().warn('no traversable cell near closest frontier; '
                                   'keeping the committed route',
                                   throttle_duration_sec=5.0)
            return

        path = a_star(trav, start, goal, self.turn_cost, self.diag_penalty,
                      self.allow_diagonal, cell_mult)
        if path is None or len(path) < 2:
            self.get_logger().warn('A* found no path to closest frontier; keeping '
                                   'the committed route', throttle_duration_sec=5.0)
            return

        refined = corners(path)
        tx, ty = cell_to_world_arr(info, refined[:, 0], refined[:, 1])
        self._path_pts = densify(np.column_stack([tx, ty]), self.max_segment)
        self._planned_fid = self._goal_fid
        self.get_logger().info(
            f'replanned to frontier {self._goal_fid} ({why}): '
            f'{len(self._path_pts)} waypoints')

    def _publish_cached(self):
        """Republish the committed route unchanged.

        Called every tick. The route is computed once per frontier and then
        flown to the end; this only re-emits it so path_follower's path_timeout
        keeps being satisfied.
        """
        msg = self._costmap
        pts = self._path_pts
        markers = MarkerArray()

        start_m = Marker()
        start_m.header = msg.header
        start_m.ns = 'manhattan_start'
        start_m.id = 0
        start_m.type = Marker.SPHERE
        start_m.action = Marker.ADD
        start_m.pose.position.x = float(pts[0][0])
        start_m.pose.position.y = float(pts[0][1])
        start_m.pose.position.z = 0.08
        start_m.pose.orientation.w = 1.0
        start_m.scale.x = start_m.scale.y = start_m.scale.z = 0.12
        start_m.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        markers.markers.append(start_m)

        markers.markers.append(self._line(msg.header, pts, self.line_width,
                                          self._colour, self.path_z))
        self.pub_paths.publish(markers)
        self._publish_path(msg, pts)

    def _publish_path(self, msg, pts):
        """Publish the refined path as nav_msgs/Path for path_follower to chase.

        Path.poses is a sequence of geometry_msgs/PoseStamped (not Pose), so each
        element must be built as a PoseStamped. Appending a bare Pose aborts the
        process inside the rosidl C extension.
        """
        path = Path()
        stamp = msg.header.stamp
        path.header.frame_id = self.global_frame
        path.header.stamp = stamp
        for x, y in pts:
            pose = PoseStamped()
            pose.header.frame_id = self.global_frame
            pose.header.stamp = stamp
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.position.z = 0.0
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)
        self.pub_path.publish(path)

    def _publish_clear(self, header):
        """Remove only this node's markers.

        Marker.DELETEALL is global in RViz: it wipes markers from every other
        MarkerArray topic in the same display, which erased the other planner
        overlays once a second. Delete our own two ids by namespace instead.
        """
        markers = MarkerArray()
        for ns, mid in (('manhattan_start', 0), ('manhattan_path', 1)):
            m = Marker()
            m.header = header
            m.ns = ns
            m.id = mid
            m.action = Marker.DELETE
            markers.markers.append(m)
        self.pub_paths.publish(markers)

    @staticmethod
    def _line(header, pts, width, colour, z):
        m = Marker()
        m.header = header
        m.ns = 'manhattan_path'
        m.id = 1
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = width
        m.color = colour
        m.pose.orientation.w = 1.0
        m.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y in pts]
        return m


def main(args=None):
    rclpy.init(args=args)
    node = ManhattanPlanner()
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
