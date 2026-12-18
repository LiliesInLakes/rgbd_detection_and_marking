#!/usr/bin/env python3
"""Detour the committed global route around obstacles it does not know about.

    manhattan_planner --/nav/path--> local_planner --/nav/path_local--> path_follower
                                          ^
                                  /costmap (local, 4 Hz)

ONE JOB: dynamic obstacle avoidance. The global route is already good --
`global_costmap` runs its own fresh /scan obstacle layer and
`manhattan_planner` weights the corridor centreline -- so this node does not
try to improve it. It publishes `/nav/path` **verbatim** and only intervenes
when an obstacle is actually sitting on the committed route.

That is a deliberate narrowing. The first version tried to refine every path
inside the window and it was a disaster: it reshaped routes that were already
fine, its output changed several times a second, the drone stalled, and
`global_frontier_planner`'s latch then timed out and abandoned the frontier as
unreachable (19 times in one run). Rewriting a good path is not a feature.

FAIL OPEN, NOT CLOSED. Stale costmap, no TF, drone outside the window, no
detour available -- every one of those publishes the global route unchanged.
The previous version held position instead, and because releasing the hold
required a successful local plan while a stale costmap made one impossible, it
deadlocked permanently (965 consecutive `refusing to publish` warnings in one
run). Failing open is not unguarded: `global_costmap` fuses the live /scan
every cycle and `replan_if_blocked` reroutes the committed path, so falling
back means falling back to the 1 Hz guarantee, not to nothing.

UNKNOWN IS NOT AN OBSTACLE. This is what broke the first version outright.
`local_costmap` marks everything beyond /map as -1, and a route heading for a
frontier ends in unknown space **by definition** -- so treating -1 as
untraversable made the route's own endpoint unreachable on nearly every tick
(122 of 282 outcomes were `short of the window exit`). Only cost >= 99, the
inscribed plateau and lethal cells, counts as blocked here.
"""

import math

import numpy as np
from scipy.ndimage import distance_transform_edt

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
from px4_teleop.common.path import densify
from px4_teleop.common.colour import named_rgba
from px4_teleop.nav.manhattan_planner import a_star, corners

CLEAR = 'clear'          # route is fine, forwarding it verbatim
DETOUR = 'detour'        # obstacle on the route, flying around it
BLIND = 'blind'          # cannot judge (stale costmap / no TF): forwarding
STUCK = 'stuck'          # obstacle on the route and no detour found


def path_from_msg(msg):
    """nav_msgs/Path -> (N, 2) map-frame array."""
    return np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses],
                    dtype=float)


class LocalPlanner(Node):
    def __init__(self):
        super().__init__('local_planner')

        p = self.declare_parameter
        self.costmap_topic = p('costmap_topic', '/costmap').value
        self.path_topic = p('path_topic', '/nav/path').value
        self.out_topic = p('out_topic', '/nav/path_local').value
        self.marker_topic = p('marker_topic', '/nav/path_local_markers').value
        self.global_frame = p('global_frame', 'map').value
        self.robot_frame = p('robot_frame', 'custom_x500_0').value

        self.rate = p('rate', 4.0).value
        # Blocked means the inscribed plateau (99) or lethal (100). NOT unknown
        # (-1): the route ends in unexplored space by definition, so counting
        # unknown as an obstacle makes every route permanently "blocked".
        self.block_threshold = p('block_threshold', 99).value
        self.cost_weight = p('cost_weight', 3.0).value
        # How hard the detour is held to the original line, per metre of
        # deviation. This is the only thing keeping the detour local; it is not
        # a refinement term, since a clear route is never re-planned at all.
        self.corridor_weight = p('corridor_weight', 8.0).value
        # Endpoints of a detour are points ON the global route, so they need at
        # most a nudge out of the plateau (inscribed_radius / res ~= 4 cells).
        # Large snaps are what let the old version teleport across a wall.
        self.snap_cells = p('snap_cells', 5).value
        self.turn_cost = p('turn_cost', 5.0).value
        self.diag_penalty = p('diag_penalty', 0.6).value
        self.allow_diagonal = p('allow_diagonal', True).value
        self.max_segment = p('max_segment', 0.1).value
        self.costmap_timeout = p('costmap_timeout', 2.0).value
        # Hold a detour for this many clear ticks before dropping it, so it does
        # not blink in and out while the drone squeezes past the obstacle.
        self.clear_ticks = p('clear_ticks', 3).value

        self.line_width = p('line_width', 0.14).value
        self.path_z = p('path_z', 0.10).value
        self.path_colour = p('path_colour', 'cyan').value

        self.create_subscription(OccupancyGrid, self.costmap_topic,
                                 self._costmap_cb, 1)
        self.create_subscription(Path, self.path_topic, self._path_cb, 1)
        self.pub = self.create_publisher(Path, self.out_topic, 1)
        self.pub_markers = self.create_publisher(MarkerArray, self.marker_topic, 1)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self._colour = named_rgba(self.path_colour)
        self._costmap = None
        self._costmap_t = None
        self._path = None
        self._drone_xy = None
        self._state = CLEAR
        self._said = set()
        self._detour = None        # (N, 2) spliced route currently published
        self._clear_run = 0
        self._block_at = None      # obstacle position, for the marker

        self.create_timer(1.0 / self.rate, self._timer_cb)

        self.get_logger().info(
            f'local_planner: {self.path_topic} + {self.costmap_topic} -> '
            f'{self.out_topic} (+ {self.marker_topic}). Forwards the global route '
            f'VERBATIM and only detours around obstacles on it; every failure '
            f'forwards it unchanged. block_threshold={self.block_threshold} '
            f'(unknown is not an obstacle) corridor_weight={self.corridor_weight}')

    # ---- inputs ----
    def _costmap_cb(self, msg):
        self._costmap = msg
        self._costmap_t = self._now()

    def _path_cb(self, msg):
        self._path = msg

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _say(self, msg, level='warn'):
        """Say each distinct thing once per episode, cleared when clear again."""
        if msg in self._said:
            return
        self._said.add(msg)
        (self.get_logger().warn if level == 'warn'
         else self.get_logger().info)(msg)

    # ---- tick ----
    def _timer_cb(self):
        if self._path is None or len(self._path.poses) < 2:
            return

        pts = path_from_msg(self._path)
        grid = self._fresh_grid()

        if grid is None:
            # Cannot judge. Forward the global route: it is the 1 Hz answer and
            # it already accounts for the live scan.
            self._state = BLIND
            self._detour = None
            self.pub.publish(self._path)
            return self._publish_markers(pts)

        info, arr, trav, blocked = grid
        span = self._blocked_span(pts, info, blocked)

        if span is None:
            self._clear_run += 1
            self._block_at = None
            if self._detour is not None and self._clear_run < self.clear_ticks:
                # Keep the detour a moment longer so it does not blink out
                # while the drone is still squeezing past.
                self._state = DETOUR
                return self._publish(self._detour, pts)
            self._detour = None
            self._said.clear()
            self._state = CLEAR
            self.pub.publish(self._path)          # verbatim: the common case
            return self._publish_markers(pts)

        self._clear_run = 0
        lo, hi = span
        self._block_at = tuple(pts[lo])

        route = self._plan_detour(pts, lo, hi, info, arr, trav)
        if route is None:
            # No way around. Forward the global route and say so loudly: the
            # global layer sees the same obstacle and replan_if_blocked will
            # reroute. Holding here is what deadlocked the last version.
            self._say(f'obstacle on the route at ({pts[lo][0]:.2f}, {pts[lo][1]:.2f}) '
                      f'and no detour inside the window; forwarding the global route '
                      f'for manhattan_planner to reroute')
            self._state = STUCK
            self._detour = None
            self.pub.publish(self._path)
            return self._publish_markers(pts)

        self._say(f'obstacle on the route at ({pts[lo][0]:.2f}, {pts[lo][1]:.2f}); '
                  f'detouring around it and rejoining', level='info')
        self._state = DETOUR
        self._detour = route
        self._publish(route, pts)

    # ---- costmap ----
    def _fresh_grid(self):
        """(info, arr, trav, blocked) for a usable costmap, else None."""
        if self._costmap is None:
            self._say('no /costmap yet; forwarding the global route')
            return None
        age = self._now() - (self._costmap_t or 0.0)
        if age > self.costmap_timeout:
            self._say(f'/costmap is {age:.1f} s old (> {self.costmap_timeout} s); '
                      f'forwarding the global route. Is local_costmap publishing?')
            return None
        try:
            t = self.tf_buffer.lookup_transform(
                self.global_frame, self.robot_frame, rclpy.time.Time())
        except TransformException:
            self._say('no TF to the drone; forwarding the global route')
            return None
        self._drone_xy = (t.transform.translation.x, t.transform.translation.y)

        msg = self._costmap
        arr = array_from_grid(msg)
        # Blocked: the inscribed plateau and lethal only. Unknown (-1) is NOT an
        # obstacle -- see the module docstring; treating it as one made every
        # frontier-bound route unreachable.
        blocked = arr >= self.block_threshold
        # Traversable for the detour search: anything not blocked, unknown
        # included, because the route legitimately runs into unexplored space.
        trav = ~blocked
        return msg.info, arr, trav, blocked

    def _blocked_span(self, pts, info, blocked):
        """Index range of route points sitting on blocked cells, or None.

        Only points inside the window can be judged; anything outside it is
        somebody else's problem and is never touched.
        """
        rows, cols = world_to_cell_arr(info, pts[:, 0], pts[:, 1])
        h, w = blocked.shape
        inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        if not inside.any():
            return None
        hit = np.zeros(len(pts), dtype=bool)
        idx = np.flatnonzero(inside)
        hit[idx] = blocked[rows[idx], cols[idx]]
        if not hit.any():
            return None
        bad = np.flatnonzero(hit)
        return int(bad[0]), int(bad[-1])

    # ---- detour ----
    def _plan_detour(self, pts, lo, hi, info, arr, trav):
        """Route from the last clear point before the obstacle to the first after.

        Both anchors are points ON the global route, so the detour leaves and
        rejoins the committed path by construction -- it cannot wander off, and
        everything outside [a, b] is forwarded untouched.
        """
        rows, cols = world_to_cell_arr(info, pts[:, 0], pts[:, 1])
        h, w = trav.shape

        def usable(i):
            if not (0 <= i < len(pts)):
                return False
            r, c = int(rows[i]), int(cols[i])
            return 0 <= r < h and 0 <= c < w and bool(trav[r, c])

        a = lo - 1
        while a >= 0 and not usable(a):
            a -= 1
        b = hi + 1
        while b < len(pts) and not usable(b):
            b += 1
        if a < 0 or b >= len(pts):
            # The obstacle reaches the window edge, so there is no anchor on
            # one side. A detour would have to leave the window to exist.
            return None

        start = nearest_traversable_cell(trav, int(rows[a]), int(cols[a]),
                                         self.snap_cells)
        goal = nearest_traversable_cell(trav, int(rows[b]), int(cols[b]),
                                        self.snap_cells)
        if start is None or goal is None or start == goal:
            return None

        seg = pts[a:b + 1]
        route = a_star(trav, start, goal, self.turn_cost, self.diag_penalty,
                       self.allow_diagonal,
                       self._cell_mult(arr, seg, info, trav.shape))
        if route is None or len(route) < 2:
            return None

        refined = corners(route)
        lx, ly = cell_to_world_arr(info, refined[:, 0], refined[:, 1])
        local = np.column_stack([lx, ly])
        spliced = np.vstack([pts[:a], local, pts[b + 1:]])
        return densify(spliced, self.max_segment)

    def _cell_mult(self, arr, seg, info, shape):
        """Obstacle cost, plus a pull back toward the original route.

        One EDT of the rasterised route segment, so every cell knows how far it
        has strayed. The detour therefore hugs the committed line and takes the
        shortest way around whatever is on it.
        """
        mult = 1.0 + self.cost_weight * (arr.clip(0).astype(float) / 98.0)
        if self.corridor_weight <= 0.0 or len(seg) == 0:
            return mult
        rows, cols = world_to_cell_arr(info, seg[:, 0], seg[:, 1])
        h, w = shape
        inb = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        on_route = np.zeros(shape, dtype=bool)
        on_route[rows[inb], cols[inb]] = True
        if not on_route.any():
            return mult
        return mult + self.corridor_weight * (
            distance_transform_edt(~on_route) * info.resolution)

    # ---- outputs ----
    def _publish(self, pts, global_pts):
        out = Path()
        out.header.frame_id = self.global_frame
        out.header.stamp = self.get_clock().now().to_msg()
        for x, y in pts:
            ps = PoseStamped()
            ps.header = out.header
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.orientation.w = 1.0
            out.poses.append(ps)
        self.pub.publish(out)
        self._publish_markers(global_pts, pts)

    def _publish_markers(self, global_pts, shown=None):
        """Draw the detour, the window and the obstacle, plus the state as text.

        The first version published only a nav_msgs/Path, so a node failing on
        every single tick looked exactly like one that was working. Namespaced
        with targeted DELETE per ARCHITECTURE 4a -- never DELETEALL.
        """
        markers = MarkerArray()

        m = Marker()
        m.header.frame_id = self.global_frame
        m.ns, m.id = 'local_path', 0
        m.type = Marker.LINE_STRIP
        if shown is not None and len(shown) >= 2:
            m.action = Marker.ADD
            m.scale.x = self.line_width
            m.color = self._colour
            m.pose.orientation.w = 1.0
            m.points = [Point(x=float(x), y=float(y), z=self.path_z)
                        for x, y in shown]
        else:
            m.action = Marker.DELETE
        markers.markers.append(m)

        box = Marker()
        box.header.frame_id = self.global_frame
        box.ns, box.id = 'local_window', 0
        box.type = Marker.LINE_STRIP
        if self._costmap is not None:
            info = self._costmap.info
            x0, y0 = info.origin.position.x, info.origin.position.y
            x1 = x0 + info.width * info.resolution
            y1 = y0 + info.height * info.resolution
            box.action = Marker.ADD
            box.scale.x = 0.03
            box.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.5)
            box.pose.orientation.w = 1.0
            box.points = [Point(x=x, y=y, z=0.02) for x, y in
                          [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]]
        else:
            box.action = Marker.DELETE
        markers.markers.append(box)

        hit = Marker()
        hit.header.frame_id = self.global_frame
        hit.ns, hit.id = 'local_block', 0
        hit.type = Marker.SPHERE
        if self._block_at is not None:
            hit.action = Marker.ADD
            hit.pose.position.x, hit.pose.position.y = self._block_at
            hit.pose.position.z = self.path_z
            hit.pose.orientation.w = 1.0
            hit.scale.x = hit.scale.y = hit.scale.z = 0.25
            hit.color = ColorRGBA(r=1.0, g=0.1, b=0.0, a=1.0)
        else:
            hit.action = Marker.DELETE
        markers.markers.append(hit)

        txt = Marker()
        txt.header.frame_id = self.global_frame
        txt.ns, txt.id = 'local_state', 0
        txt.type = Marker.TEXT_VIEW_FACING
        if self._drone_xy is not None:
            txt.action = Marker.ADD
            txt.pose.position.x, txt.pose.position.y = self._drone_xy
            txt.pose.position.z = 0.9
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.22
            txt.color = self._colour
            txt.text = self._state
        else:
            txt.action = Marker.DELETE
        markers.markers.append(txt)

        self.pub_markers.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = LocalPlanner()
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
