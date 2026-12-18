#!/usr/bin/env python3
"""Multi-path frontier planner on the layered costmap (/costmap_global).

Cost scale (0..100): 0 free, 1..98 inflation gradient, 99 inscribed plateau,
100 obstacle, -1 unknown. Traversable = (cost >= 0) & (cost < free_threshold);
the default 99 therefore plans across free + gradient but never enters the
plateau / lethal / unknown. Safety margin comes from the costmap's own
inflation, so no planner-side clearance erosion is needed.

Per replan:
  1. traversable = costmap cells below free_threshold
  2. ONE Dijkstra flood (skimage MCP_Geometric, fully_connected) from the drone
     cell, unit cost per cell -> true 8-connected shortest paths
  3. per frontier: snap the goal to the nearest REACHED cell, trace back
  4. string-pull the trace with grid line-of-sight, then resample so consecutive
     waypoints are <= max_segment apart
  5. score each frontier as flood cost + retrace_weight * (cells of its trace
     that lie on the drone's own flown trail), and commit to the lowest
Every published segment is LOS-verified on the traversable grid.

Exploration is DEPTH-FIRST, and the retrace term in step 5 is the whole of it.
Plain cheapest-first reverses the moment a corridor ends, because the unexplored
scraps behind the drone are nearer than anything ahead; it then maps new ground
on the way back and reverses again. Charging for re-driving the trail makes going
deeper almost free and turning round expensive, so a branch is exhausted before
it is left -- and when a branch genuinely dies every candidate carries retrace,
so the cheapest total is the nearest unfinished junction, which is what popping a
DFS stack would have given. See ARCHITECTURE.md 6a.

Each refined path is published as a thin, semi-transparent overlay line
(ns 'frontier_paths'), the flown trail as one line (ns 'drone_trail'), and the
committed frontier alone on /nav/closest_frontier for manhattan_planner to
refine with A*. Visual planning only - not a controller.
"""

import math
import time

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import (QoSProfile, ReliabilityPolicy, DurabilityPolicy,
                       HistoryPolicy)
from tf2_ros import Buffer, TransformListener, TransformException

from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Point, PoseArray, PoseStamped, Quaternion
from std_msgs.msg import Bool, ColorRGBA, Int32
from visualization_msgs.msg import Marker, MarkerArray

from px4_teleop.common.occgrid import (array_from_grid, cell_to_world_arr,
                                        world_to_cell_arr,
                                        nearest_traversable_cell)
from px4_teleop.common.colour import hue_rgba_id
from px4_teleop.common.path import densify

# Retrace (in cells) above which a pick is reported as [backtrack] rather than
# [forward]. A label for the log and nothing else -- selection is continuous, so
# there is no threshold to tune and this is deliberately not a parameter. It is
# measured AFTER the trail_radius floor is subtracted (see _retrace_cells), so a
# pick that leaves the flown ground immediately really does score ~0.
_BACKTRACK_CELLS = 3


# ---------------------------------------------------------------- grid smooth
def los_clear(trav, a, b, step):
    """True if the straight line between cell centres a and b stays on trav.

    Cells are indexed so that cell (r, c) has its centre at (r, c); a sample
    point p therefore lies in cell rint(p). `step` is in cells (0.25 default)
    which is fine enough to catch diagonal corner-cutting in practice.
    Samples outside the grid count as not clear.
    """
    H, W = trav.shape
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    n = max(2, int(math.ceil(d / step)) + 1)
    rs = np.rint(np.linspace(a[0], b[0], n)).astype(np.int64)
    cs = np.rint(np.linspace(a[1], b[1], n)).astype(np.int64)
    inb = (rs >= 0) & (rs < H) & (cs >= 0) & (cs < W)
    if not inb.all():
        return False
    return bool(trav[rs, cs].all())


def string_pull(trav, cells, step):
    """Greedy forward string-pulling over a (N, 2) grid trace of cells.

    Extend from the current anchor while LOS holds; when it breaks, the last
    visible trace cell becomes the new anchor. Only trace cells are used, so the
    result is collision-free by construction.
    """
    n = len(cells)
    if n < 3:
        return cells
    out = [cells[0]]
    anchor = 0
    j = 2
    while j < n:
        if los_clear(trav, cells[anchor], cells[j], step):
            j += 1
        else:
            anchor = j - 1
            out.append(cells[anchor])
            j = anchor + 2
    out.append(cells[-1])
    return np.asarray(out)


# ---------------------------------------------------------------- node
class GlobalFrontierPlanner(Node):
    def __init__(self):
        super().__init__('global_frontier_planner')
        p = self.declare_parameter

        self.costmap_topic = p('costmap_topic', '/costmap_global').value
        self.frontiers_topic = p('frontiers_topic', '/nav/frontiers').value
        self.paths_topic = p('paths_topic', '/nav/frontier_paths').value
        self.closest_topic = p('closest_topic', '/nav/closest_frontier').value
        self.latch_topic = p('latch_topic', '/nav/latch_frontier').value
        self.global_frame = p('global_frame', 'map').value
        self.robot_frame = p('robot_frame', 'custom_x500_0').value

        self.min_interval = p('min_interval', 1.0).value
        self.move_threshold = p('move_threshold', 0.5).value
        self.line_width = p('line_width', 0.03).value
        self.line_alpha = p('line_alpha', 0.4).value
        self.path_z = p('path_z', 0.04).value

        self.free_threshold = p('free_threshold', 99).value  # free: 0 <= v < this
        self.cost_weight = p('cost_weight', 3.0).value             # centreline preference
        self.start_snap_cells = p('start_snap_cells', 10).value
        self.goal_snap_cells = p('goal_snap_cells', 10).value
        self.los_step = p('los_step', 0.25).value                  # cells
        self.max_segment = p('max_segment', 0.1).value             # m, resample spacing

        # Goal latching. Without it the min-cost frontier is re-chosen every
        # replan, so as the map grows the goal flips and the drone never commits.
        self.latch = p('latch', True).value
        self.arrival_radius = p('arrival_radius', 0.6).value
        # Re-acquire by POSITION when the id churns. frontier_explorer mints a
        # fresh id whenever a centroid moves more than its match_radius in one
        # cycle or a region splits, so latching on the id alone quietly drops
        # the commitment exactly while the map is growing fastest.
        self.relatch_radius = p('relatch_radius', 1.0).value
        self.latch_timeout = p('latch_timeout', 20.0).value
        self.progress_epsilon = p('progress_epsilon', 0.3).value
        self.abandon_cooldown = p('abandon_cooldown', 30.0).value
        # A DEBUG override must never be able to park the vehicle. When the
        # forced frontier is gone for longer than this, control returns to
        # automatic selection. Short, because the id-churn case is handled by
        # the centroid re-acquire below, so reaching the timeout means the
        # frontier is genuinely gone rather than merely renumbered.
        self.forced_timeout = p('forced_timeout', 5.0).value
        # Depth-first exploration. Charge for re-driving ground already flown,
        # so finishing the corridor you are in beats reversing for whatever is
        # nearest. Retrace is counted in CELLS and the flood cost is in
        # weighted-cell units (step cost 1.0 + cost_weight * arr/98), so the two
        # terms add directly with no metre conversion.
        #
        # This replaced a Euclidean branch_radius, which could not tell a
        # frontier further down this corridor from one the other side of a
        # 0.1 m maze wall. The retrace count is topological instead: it is read
        # off the Dijkstra traceback, which is computed anyway to draw the
        # frontier lines, so the whole rule costs one mask lookup per frontier
        # and NO second flood -- the 50-115 ms/replan that ruled an anchor flood
        # out on a board also running SLAM and the NPU.
        #
        # 0.0 reproduces plain cheapest-first exactly, which is both the A/B
        # switch in the sim and how the tests prove this is the only thing
        # changing selection. 3.0 makes turning round cost 4x its distance.
        self.retrace_weight = p('retrace_weight', 3.0).value
        # Breadcrumbs: sampled by DISTANCE, so hovering adds nothing and the
        # trail is bounded by the length of the flight, not its duration.
        self.trail_spacing = p('trail_spacing', 0.3).value
        # Half-width of the corridor stamped around each breadcrumb. At the
        # measured 0.10 m map resolution this is 4 cells, a little wider than
        # the 0.39 m inscribed radius, so a route down a corridor already flown
        # is recognised as retrace even when it is not the identical cell line.
        self.trail_radius = p('trail_radius', 0.4).value
        # Hard cap, oldest dropped. At trail_spacing 0.3 this is 6 km of flight.
        self.trail_max_points = p('trail_max_points', 20000).value
        # Consecutive replans with NO reachable frontier before exploration is
        # declared complete. Rides out abandon_cooldown and a momentary flood
        # failure rather than declaring the mission over on one bad tick.
        self.complete_ticks = p('complete_ticks', 5).value
        self.complete_topic = p('complete_topic', '/nav/exploration_complete').value

        self._costmap = None
        self._frontiers = []
        self._dirty = False
        self._last_start = None
        self._published_ids = set()   # frontier_paths ids currently on screen

        self._latched_id = None
        self._latched_xy = None       # last known centroid, for position re-latch
        self._latched_since = None
        self._best_dist = None        # closest the drone has got while latched
        # Cooldown is keyed on the PLACE, not the frontier id: frontier_explorer
        # remints ids constantly, so an id-keyed ban silently misses and the
        # drone re-targets the spot it has just left.
        self._abandoned = []          # (x, y, expiry) of places just left
        self._forced_id = None        # manual override, None = auto
        self._forced_xy = None        # its last known centroid, for re-acquire
        self._forced_missing_since = None   # None while it is reachable
        self._trail = []              # flown breadcrumbs (x, y), for retrace cost
        self._seen_any = False        # a reachable frontier has existed at least once
        self._empty_run = 0           # consecutive replans with nothing reachable
        self._complete = False

        self.create_subscription(OccupancyGrid, self.costmap_topic,
                                 self._costmap_cb, 1)
        self.create_subscription(PoseArray, self.frontiers_topic, self._frontiers_cb, 1)
        self.create_subscription(Int32, self.latch_topic, self._latch_cb, 1)
        self.pub_paths = self.create_publisher(MarkerArray, self.paths_topic, 1)
        self.pub_closest = self.create_publisher(PoseStamped, self.closest_topic, 1)
        # Latched: a GCS or RViz that joins late must still learn the mission
        # finished. TRANSIENT_LOCAL on both ends or late delivery never happens.
        self.pub_complete = self.create_publisher(
            Bool, self.complete_topic,
            QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       history=HistoryPolicy.KEEP_LAST, depth=1))

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(self.min_interval, self._timer_cb)

        self.get_logger().info(
            f'global_frontier_planner (layered costmap): {self.costmap_topic} + '
            f'{self.frontiers_topic} -> {self.paths_topic}, '
            f'closest -> {self.closest_topic}, '
            f'free_threshold={self.free_threshold} cost_weight={self.cost_weight} '
            f'latch={self.latch} retrace_weight={self.retrace_weight} '
            f'(0 = plain cheapest-first); force one with '
            f'`ros2 topic pub -1 {self.latch_topic} std_msgs/msg/Int32 "{{data: <id>}}"` '
            f'(-1 = auto)')

    # ---- inputs ----
    def _costmap_cb(self, msg):
        self._costmap = msg
        self._dirty = True

    def _frontiers_cb(self, msg):
        self._frontiers = list(msg.poses)
        self._dirty = True

    def _latch_cb(self, msg):
        """Manual override: -1 returns to automatic selection."""
        forced = None if msg.data < 0 else int(msg.data)
        if forced == self._forced_id:
            return
        self._forced_id = forced
        self._forced_xy = None
        self._forced_missing_since = None
        self._dirty = True
        self.get_logger().info('frontier override -> '
                               + ('auto' if forced is None else f'forced id {forced}'))

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _timer_cb(self):
        if self._costmap is None:
            return
        try:
            t = self.tf_buffer.lookup_transform(
                self.global_frame, self.robot_frame, rclpy.time.Time())
        except TransformException:
            return
        sx, sy = t.transform.translation.x, t.transform.translation.y
        # Before the early-outs: the trail is what the drone has flown, not what
        # it has flown on ticks that happened to replan.
        self._mark_trail(sx, sy)

        moved = (self._last_start is None or
                 math.hypot(sx - self._last_start[0], sy - self._last_start[1])
                 > self.move_threshold)
        if not (self._dirty or moved):
            return
        # Complete with no frontiers at all: nothing the flood could find, so
        # skip its ~80 ms. If frontiers DO exist we still flood, because their
        # reachability can change and completion is reversible.
        if self._complete and not self._frontiers:
            self._dirty = False
            return
        self._dirty = False
        self._last_start = (sx, sy)
        self._replan(sx, sy)

    # ---- planning ----
    def _replan(self, sx, sy):
        try:
            from skimage.graph import MCP_Geometric
        except ImportError:
            self.get_logger().error('scikit-image missing: apt install python3-skimage')
            return

        t0 = time.perf_counter()
        msg = self._costmap
        info = msg.info
        arr = array_from_grid(msg)

        # 1. traversable grid: free + inflation gradient, never plateau/lethal/unknown
        trav = (arr >= 0) & (arr < self.free_threshold)
        # Step cost RISES with the inflation gradient, so the flood prefers the
        # corridor centreline. Treating the costmap as a bare 0/1 mask (what this
        # did before) discards the inflation entirely and yields shortest-path
        # routes that hug walls - fatal when the drone is 0.77 m wide in a 0.92 m
        # corridor. Minimum step cost stays 1.0.
        costs = np.where(trav, 1.0 + self.cost_weight * (arr.clip(0) / 98.0), np.inf)

        # 2. one Dijkstra flood from the drone
        start_r, start_c = world_to_cell_arr(info, sx, sy)
        start = nearest_traversable_cell(trav, int(start_r), int(start_c),
                                         self.start_snap_cells)
        if start is None:
            self.get_logger().warn('no traversable cell near drone; skipping replan',
                                   throttle_duration_sec=5.0)
            self._publish_clear(msg.header)
            return
        mcp = MCP_Geometric(costs, fully_connected=True)
        cum, _ = mcp.find_costs([start])
        reached = np.isfinite(cum)
        n_trav, n_reach = int(trav.sum()), int(reached.sum())

        markers = MarkerArray()

        start_m = Marker()
        start_m.header = msg.header
        start_m.ns = 'drone_start'
        start_m.id = 0
        start_m.type = Marker.SPHERE
        start_m.action = Marker.ADD
        start_m.pose.position.x = sx
        start_m.pose.position.y = sy
        start_m.pose.position.z = 0.08
        start_m.pose.orientation.w = 1.0
        start_m.scale.x = start_m.scale.y = start_m.scale.z = 0.12
        start_m.color = ColorRGBA(r=0.0, g=0.6, b=1.0, a=1.0)
        markers.markers.append(start_m)

        # 3/4/5. per-frontier traceback + smoothing + retrace score
        stats = {'ok': 0, 'unreachable': 0, 'trivial': 0}
        live_ids = set()
        reach = {}          # fid -> (goal cell, flood cost, centroid xy)
        retrace = {}        # fid -> cells of its route that re-drive the trail
        trail = self._trail_mask(info, arr.shape)
        # Every route starts inside the trail disc stamped around the drone, so
        # even a purely forward pick scores that radius. Constant across
        # candidates, so it never changed the ranking -- but it made `retrace 0`
        # unreachable and mislabelled forward picks as [backtrack].
        trail_floor = (0 if trail is None
                       else int(math.ceil(self.trail_radius / info.resolution)))
        for pose in self._frontiers:
            fid = int(pose.orientation.z)
            gr, gc = world_to_cell_arr(info, pose.position.x, pose.position.y)
            goal = nearest_traversable_cell(reached, int(gr), int(gc), self.goal_snap_cells)
            if goal is None:
                stats['unreachable'] += 1
                continue
            reach[fid] = (goal, float(cum[goal]),
                          (float(pose.position.x), float(pose.position.y)))
            trace = np.asarray(mcp.traceback(goal), dtype=float)
            # Depth-first cost, read off the trace that is computed anyway for
            # the line below. BEFORE the trivial guard: a frontier the drone is
            # already standing on still has to be ranked.
            retrace[fid] = self._retrace_cells(trail, trace, trail_floor)
            if len(trace) < 2:
                stats['trivial'] += 1
                continue

            pulled = string_pull(trav, trace, self.los_step)
            tx, ty = cell_to_world_arr(info, pulled[:, 0], pulled[:, 1])
            pts = densify(np.column_stack([tx, ty]), self.max_segment)

            col = hue_rgba_id(fid)
            overlay = ColorRGBA(r=col.r, g=col.g, b=col.b, a=self.line_alpha)
            markers.markers.append(self._line(msg.header, 'frontier_paths', fid, pts,
                                              self.line_width, overlay, self.path_z))
            live_ids.add(fid)
            stats['ok'] += 1

        # Drop only our own frontier lines that no longer exist. DELETEALL would
        # be wrong here: RViz applies it to the whole display, wiping the other
        # planner nodes' markers on their separate topics.
        for fid in sorted(self._published_ids - live_ids):
            markers.markers.append(self._line(msg.header, 'frontier_paths', fid,
                                              np.empty((0, 2)), self.line_width,
                                              ColorRGBA(), self.path_z, Marker.DELETE))
        self._published_ids = live_ids
        markers.markers.append(self._trail_marker(msg.header))

        self._update_complete(reach)

        best_id, best_cell, best_cost, mode = self._select_goal(reach, sx, sy, retrace)
        if self._complete:
            mode = 'complete'
        markers.markers.extend(self._goal_markers(
            msg.header, best_id, reach.get(best_id, (None, None, None))[2], mode))

        self.pub_paths.publish(markers)
        self._publish_closest(msg, best_id, best_cell, best_cost)

        dt = (time.perf_counter() - t0) * 1e3
        closest = (f'goal=id{best_id}@{best_cost:.0f}+retrace{retrace.get(best_id, 0)} '
                   f'[{mode}]' if best_id is not None else f'goal=none [{mode}]')
        self.get_logger().info(
            f'replan {dt:.0f} ms | trav={n_trav} reached={n_reach} '
            f'({100.0 * n_reach / max(n_trav, 1):.0f}%) | frontiers={len(self._frontiers)} '
            f'ok={stats["ok"]} unreachable={stats["unreachable"]} '
            f'trivial={stats["trivial"]} | trail={len(self._trail)} | {closest}')
        if n_trav and n_reach < 0.2 * n_trav:
            self.get_logger().warn('flood reached <20% of free space: start may be in an '
                                   'isolated pocket', throttle_duration_sec=5.0)

    # ---- completion ----
    def _update_complete(self, reach):
        """Latch, and un-latch, "exploration complete".

        Keyed on `reach` being EMPTY -- no frontier is reachable -- not on the
        candidate set. When every frontier is merely inside abandon_cooldown the
        fallback still returns one, and that is not completion.

        `_seen_any` stops the node declaring victory on its first tick, before
        slam_toolbox has produced a map. `complete_ticks` rides out a momentary
        flood failure.

        REVERSIBLE on purpose. A one-way latch here would be the same mistake as
        the forced-frontier deadlock and the local_planner hold: a false
        positive would strand the vehicle for the rest of the flight. In
        practice it stays complete, because a stationary drone discovers
        nothing new.
        """
        if reach:
            self._seen_any = True
            self._empty_run = 0
            if self._complete:
                self._complete = False
                self.get_logger().warn(
                    f'exploration RESUMED: {len(reach)} frontier(s) reachable again')
                self.pub_complete.publish(Bool(data=False))
            return

        self._empty_run += 1
        if self._complete or not self._seen_any:
            return
        if self._empty_run < self.complete_ticks:
            return

        self._complete = True
        # "no frontiers at all" and "frontiers exist but none can be reached"
        # are different situations; a shared message would blur them.
        why = ('no frontiers remain' if not self._frontiers else
               f'{len(self._frontiers)} frontier(s) remain but none is reachable')
        self.get_logger().warn(
            f'EXPLORATION COMPLETE: {why}. Publishing no goal; the drone will fly '
            f'its committed route to the end and hold. Send '
            f'`ros2 topic pub -1 /waypoint/goto std_msgs/msg/String "{{data: home}}"` '
            f'to come back.')
        self.pub_complete.publish(Bool(data=True))

    # ---- goal selection ----
    def _select_goal(self, reach, sx, sy, retrace=None):
        """Choose the goal, holding one rather than re-picking every replan.

        `retrace` is fid -> cells of the route to it that re-drive the flown
        trail; omitting it scores no retrace at all, so selection falls back to
        plain cheapest-first and the mode reads `auto`.

        Returns (fid, cell, cost, mode); fid is None when there is no goal. The
        cost returned is the raw flood cost, NOT the retrace-penalised score, so
        the log line stays comparable across picks.
        """
        now = self._now()
        self._abandoned = [e for e in self._abandoned if e[2] > now]

        # 1. a manual override wins outright -- but it must never be able to
        #    deadlock the vehicle. A forced id that is simply GONE used to
        #    return no goal forever: the drone flew its committed path, parked
        #    at GOAL and ignored every reachable frontier until someone knew to
        #    publish -1. Two-stage recovery, mirroring the automatic latch.
        if self._forced_id is not None:
            if self._forced_id in reach:
                cell, cost, xy = reach[self._forced_id]
                self._forced_xy = xy
                self._forced_missing_since = None
                self._hold(self._forced_id, xy, sx, sy, now)
                return self._forced_id, cell, cost, 'forced'

            # 1a. the id churned but the PLACE is still there. frontier_explorer
            #     renumbers constantly, which is why _nearest_to exists; an
            #     override should survive that just as the latch does.
            moved = (self._nearest_to(reach, self._forced_xy)
                     if self._forced_xy is not None else None)
            if moved is not None:
                self.get_logger().info(
                    f'forced {self._forced_id} -> {moved}: same place, new id '
                    f'(centroid churn)')
                self._forced_id = moved
                cell, cost, xy = reach[moved]
                self._forced_xy = xy
                self._forced_missing_since = None
                self._hold(moved, xy, sx, sy, now)
                return moved, cell, cost, 'forced'

            # 1b. genuinely gone. Hold briefly -- a costmap flicker or a
            #     momentary isolated pocket should not throw the override away.
            if self._forced_missing_since is None:
                self._forced_missing_since = now
            if now - self._forced_missing_since <= self.forced_timeout:
                self.get_logger().warn(
                    f'forced frontier id {self._forced_id} is not reachable: publishing no '
                    f'goal. Reachable now: {sorted(reach)}',
                    throttle_duration_sec=5.0)
                self._release()
                return None, None, float('inf'), 'forced-missing'

            # 1c. past the grace period: hand back to automatic, loudly, and
            #     fall through so a goal is chosen on THIS tick, not the next.
            self.get_logger().warn(
                f'forced frontier id {self._forced_id} gone for '
                f'{self.forced_timeout:.0f} s: override RELEASED, returning to automatic '
                f'selection. Reachable now: {sorted(reach)}')
            self._forced_id = None
            self._forced_xy = None
            self._forced_missing_since = None
            self._release()

        if not self.latch:
            fid, cell, cost = self._best(reach, retrace)
            return fid, cell, cost, 'auto'

        # 2. keep the held frontier, re-acquiring it by position if its id churned
        fid = self._latched_id
        if fid is not None and fid not in reach and self._latched_xy is not None:
            moved = self._nearest_to(reach, self._latched_xy)
            if moved is not None:
                self.get_logger().info(
                    f'frontier {fid} -> {moved}: same place, new id (centroid churn)')
                fid = self._latched_id = moved

        if fid is not None and fid in reach:
            cell, cost, xy = reach[fid]
            d = math.hypot(xy[0] - sx, xy[1] - sy)
            if d <= self.arrival_radius:
                # Cool it down as well as releasing. A frontier we have arrived
                # at should have been explored away; if it is somehow still
                # here, re-picking it (it is usually still the cheapest) would
                # park the drone on it forever instead of moving on.
                self.get_logger().info(
                    f'frontier {fid} reached ({d:.2f} m); moving on')
                self._cool(xy, now)
                self._release()
            elif (self._latched_since is not None
                  and now - self._latched_since > self.latch_timeout):
                self.get_logger().warn(
                    f'frontier {fid}: {self.latch_timeout:.0f} s without closing '
                    f'{self.progress_epsilon:.2f} m (at {d:.2f} m); '
                    f'abandoning for {self.abandon_cooldown:.0f} s')
                self._cool(xy, now)
                self._release()
            else:
                self._hold(fid, xy, sx, sy, now)
                return fid, cell, cost, 'latched'

        # 3. nothing held. Rank by travel cost PLUS the cost of re-driving
        #    ground already flown, so the corridor the drone is in is exhausted
        #    before it is left. A frontier further down an unflown corridor has
        #    a route that leaves the trail at once, so it is effectively free; a
        #    frontier back at a junction is almost all retrace, so it loses. When
        #    the branch genuinely dies EVERY candidate carries retrace and the
        #    cheapest total is the nearest unfinished junction.
        #
        #    There is deliberately no junction stack. The retrace ordering gives
        #    what popping one would have given, and the trail that produces it is
        #    append-only with no release condition at all -- the two deadlocks
        #    this month (7c, 7f) both came from latched state whose release
        #    condition could not be met. The absence of a stack is the design.
        candidates = {f: v for f, v in reach.items() if not self._cooling(v[2])}
        if not candidates:
            candidates = reach                    # everything is cooling down

        fid, cell, cost = self._best(candidates, retrace)

        # `auto` means nothing beyond travel cost influenced the choice, so the
        # log never implies a depth-first decision that was not made.
        mode = 'auto'
        if fid is not None and retrace and self.retrace_weight > 0.0:
            r = retrace.get(fid, 0)
            if r > _BACKTRACK_CELLS:
                mode = 'backtrack'
                self.get_logger().info(
                    f'branch exhausted; backtracking to frontier {fid} over '
                    f'{r} cells already flown')
            else:
                mode = 'forward'

        if fid is not None:
            self._release()                       # start a fresh progress window
            self._hold(fid, reach[fid][2], sx, sy, now)
        return fid, cell, cost, mode

    def _best(self, reach, retrace=None):
        """Cheapest by flood cost PLUS retrace_weight * retrace cells.

        Retrace is in cells, `cum` is in weighted-cell units (step cost
        1.0 + cost_weight * arr/98), so the two terms add directly. The RAW
        flood cost is returned, not the score. retrace_weight 0, or no retrace
        at all, is plain cheapest-first exactly.
        """
        if not reach:
            return None, None, float('inf')
        r = retrace or {}
        w = self.retrace_weight
        fid = min(reach, key=lambda f: reach[f][1] + w * r.get(f, 0))
        return fid, reach[fid][0], reach[fid][1]

    def _cool(self, xy, now):
        """Put a PLACE, not a frontier id, into the abandon cooldown."""
        self._abandoned.append((float(xy[0]), float(xy[1]),
                                now + self.abandon_cooldown))

    def _cooling(self, xy):
        """Report whether this place is still inside its cooldown.

        Matched by position within relatch_radius, the same tolerance the latch
        re-acquires through, because frontier_explorer remints ids whenever a
        centroid moves past its match_radius or a region splits. An id-keyed ban
        (what this was) misses the moment that happens, and the drone re-targets
        the spot it has just left -- a second, independent cause of the
        back-and-forth the retrace term above fixes.
        """
        for ax, ay, _ in self._abandoned:
            if math.hypot(xy[0] - ax, xy[1] - ay) < self.relatch_radius:
                return True
        return False

    def _nearest_to(self, reach, xy):
        """Frontier closest to a remembered centroid, within relatch_radius."""
        best, best_d = None, self.relatch_radius
        for f, (_, _, c) in reach.items():
            d = math.hypot(c[0] - xy[0], c[1] - xy[1])
            if d < best_d:
                best, best_d = f, d
        return best

    # ---- flown trail (the depth-first memory) ----
    def _mark_trail(self, sx, sy):
        """Record where the drone has physically been.

        Sampled by distance, so hovering adds nothing and the trail is bounded by
        the length of the flight rather than its duration. Append-only on
        purpose: this is the only exploration memory the node keeps, and giving
        it a release condition is exactly how 7c and 7f deadlocked.
        """
        if self._trail:
            lx, ly = self._trail[-1]
            if math.hypot(sx - lx, sy - ly) < self.trail_spacing:
                return
        self._trail.append((float(sx), float(sy)))
        if len(self._trail) > self.trail_max_points:
            del self._trail[:len(self._trail) - self.trail_max_points]

    def _trail_mask(self, info, shape):
        """Rasterise the flown trail onto a grid aligned with THIS costmap.

        The trail is kept in world coordinates and re-projected every replan, so
        a /map that grows or whose origin shifts needs no fixups.

        Breadcrumb cells are de-duplicated and then stamped with a disc, which
        makes the work O(distinct cells visited) rather than O(breadcrumbs) and
        avoids dilating the whole grid on a board also running SLAM and the NPU.
        De-duplication is a unique() over a FLAT cell index: unique(axis=0) over
        (row, col) pairs measured 16 ms at the 20000-breadcrumb cap, which is a
        fifth of a replan for nothing.

        None when nothing has been flown yet, or when no breadcrumb falls inside
        this grid at all; callers then score no retrace.
        """
        if not self._trail:
            return None
        h, w = shape
        pts = np.asarray(self._trail, dtype=float)
        rows, cols = world_to_cell_arr(info, pts[:, 0], pts[:, 1])
        inb = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        if not inb.any():
            return None
        flat = np.unique(rows[inb].astype(np.int64) * w + cols[inb].astype(np.int64))
        rad = max(0, int(math.ceil(self.trail_radius / info.resolution)))
        dr, dc = np.mgrid[-rad:rad + 1, -rad:rad + 1]
        disc = (dr * dr + dc * dc) <= rad * rad
        dr, dc = dr[disc].ravel(), dc[disc].ravel()
        rr = ((flat // w)[:, None] + dr[None, :]).ravel()
        cc = ((flat % w)[:, None] + dc[None, :]).ravel()
        keep = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        mask = np.zeros((h, w), dtype=bool)
        mask[rr[keep], cc[keep]] = True
        return mask

    @staticmethod
    def _retrace_cells(trail, trace, floor=0):
        """How many cells of this route re-drive ground the drone has flown.

        `floor` discounts the trail disc the drone is standing in, which every
        route crosses on its way out. Subtracting it does not reorder anything --
        it is the same for every candidate -- but it is what makes a forward pick
        score ~0 instead of trail_radius/resolution, so the number in the log and
        the [forward]/[backtrack] label mean what they say.
        """
        if trail is None or len(trace) == 0:
            return 0
        h, w = trail.shape
        rows = np.asarray(trace)[:, 0].astype(np.int64)
        cols = np.asarray(trace)[:, 1].astype(np.int64)
        inb = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        if not inb.any():
            return 0
        return max(0, int(trail[rows[inb], cols[inb]].sum()) - int(floor))

    def _hold(self, fid, xy, sx, sy, now):
        """Keep the latch, and restart the patience clock whenever we close ground.

        The clock is reset by PROGRESS, not merely by being closer than last
        tick -- comparing the current distance against a best-so-far that was
        just updated with that same distance can never detect a stall, which is
        what an earlier version of this did.
        """
        d = math.hypot(xy[0] - sx, xy[1] - sy)
        if fid != self._latched_id or self._best_dist is None:
            self._latched_since, self._best_dist = now, d
        elif d < self._best_dist - self.progress_epsilon:
            self._latched_since, self._best_dist = now, d
        self._latched_id, self._latched_xy = fid, xy

    def _release(self):
        self._latched_id = None
        self._latched_xy = None
        self._latched_since = None
        self._best_dist = None

    # ---- markers ----
    _GOAL_NS = ('latched_goal',)
    _TRAIL_NS = 'drone_trail'

    def _trail_marker(self, header):
        """Draw the flown trail, so the retrace cost is visible, not guessed.

        Its own namespace, one id, targeted DELETE while it is too short to draw
        -- never DELETEALL, which RViz would apply to the whole display and wipe
        the other planners' markers (ARCHITECTURE 4a).
        """
        if len(self._trail) < 2:
            return self._delete(header, self._TRAIL_NS)
        return self._line(header, self._TRAIL_NS, 0, self._trail, self.line_width,
                          ColorRGBA(r=0.7, g=0.7, b=0.7, a=0.7), self.path_z)

    def _goal_markers(self, header, fid, xy, mode):
        """Show which frontier is committed to.

        A sphere only, tinted with the frontier's own hue_rgba_id. No text:
        frontier_explorer already labels every centroid with its bare id, and a
        second label here landed on top of it. The mode (auto/latched/forced) is
        in the replan log line, and the id is on closest_topic in orientation.z.
        """
        if fid is None or xy is None:
            return [self._delete(header, ns) for ns in self._GOAL_NS]
        col = hue_rgba_id(fid)
        out = []
        m = Marker()
        m.header = header
        m.ns, m.id = 'latched_goal', 0
        m.type, m.action = Marker.SPHERE, Marker.ADD
        m.pose.position.x, m.pose.position.y = float(xy[0]), float(xy[1])
        m.pose.position.z = self.path_z
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.35
        m.color = ColorRGBA(r=col.r, g=col.g, b=col.b, a=0.55)
        out.append(m)
        return out

    @staticmethod
    def _delete(header, ns):
        m = Marker()
        m.header = header
        m.ns, m.id = ns, 0
        m.action = Marker.DELETE
        return m

    def _publish_clear(self, header):
        """Remove only this node's markers (never DELETEALL - see _replan)."""
        markers = MarkerArray()
        start_m = Marker()
        start_m.header = header
        start_m.ns = 'drone_start'
        start_m.id = 0
        start_m.action = Marker.DELETE
        markers.markers.append(start_m)
        for fid in sorted(self._published_ids):
            markers.markers.append(self._line(header, 'frontier_paths', fid,
                                              np.empty((0, 2)), self.line_width,
                                              ColorRGBA(), self.path_z, Marker.DELETE))
        self._published_ids = set()
        for ns in self._GOAL_NS + (self._TRAIL_NS,):
            markers.markers.append(self._delete(header, ns))
        self.pub_paths.publish(markers)

    def _publish_closest(self, msg, fid, cell, cost):
        """Publish the min-cost frontier on /nav/closest_frontier for manhattan_planner."""
        ps = PoseStamped()
        ps.header = msg.header
        if fid is None or cell is None:
            # no reachable frontier: publish an empty pose (position 0,0)
            self.pub_closest.publish(ps)
            return
        gx, gy = cell_to_world_arr(msg.info, cell[0], cell[1])
        ps.pose.position.x = float(gx)
        ps.pose.position.y = float(gy)
        ps.pose.position.z = self.path_z
        ps.pose.orientation = Quaternion(w=1.0, z=float(fid))
        self.pub_closest.publish(ps)

    @staticmethod
    def _line(header, ns, mid, pts, width, colour, z, action=None):
        m = Marker()
        m.header = header
        m.ns = ns
        m.id = mid
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD if action is None else action
        m.scale.x = width
        m.color = colour
        m.pose.orientation.w = 1.0
        m.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y in pts]
        return m


def main(args=None):
    rclpy.init(args=args)
    node = GlobalFrontierPlanner()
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