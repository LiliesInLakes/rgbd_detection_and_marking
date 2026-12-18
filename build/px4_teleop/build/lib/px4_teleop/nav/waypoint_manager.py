#!/usr/bin/env python3
"""Named waypoints, and a go-home that routes around walls.

This node is a GOAL MUX. It sits between global_frontier_planner and
manhattan_planner:

    global_frontier_planner --/nav/closest_frontier--> waypoint_manager
                                --/nav/goal--> manhattan_planner --> path_follower

Idle, it republishes the frontier goal verbatim, sentinel and all, so the
exploration stack behaves exactly as if this node were not here. With an
override active it substitutes a stored waypoint instead. Being a mux rather
than a second publisher matters: two nodes writing goals onto one topic is the
failure that cost a debugging session when duplicate frontier_explorer
processes both wrote to /nav/frontier_markers.

Why not PX4's RTL (VEHICLE_CMD_NAV_RETURN_TO_LAUNCH): it drops Offboard and
hands the vehicle to PX4's navigator, which climbs to RTL_RETURN_ALT and flies
a STRAIGHT LINE home. PX4 holds no map, so in a 1.38 m maze corridor that is a
wall strike, and it also takes the drone out from under collision_guard. Going
home through manhattan_planner's A* keeps both the map and the reflex gate.

Waypoint ids are published NEGATIVE. frontier_explorer mints ids from 1 upward,
so a waypoint uid N published as fid = -(N + 1) can never be mistaken for a
frontier. manhattan_planner keys its replan on that id and needs no change:
switching from frontier 64 to home (-1) is just an id change.

Arrival holds. The override stays latched and the goal keeps being published,
so manhattan_planner keeps the committed route and path_follower settles at its
end reporting GOAL. Dropping the goal on arrival would reintroduce the freeze
that the committed-path work removed.
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from tf2_ros import Buffer, TransformListener, TransformException

from geometry_msgs.msg import PoseStamped, Quaternion
from sensor_msgs.msg import Joy
from std_msgs.msg import String, Empty
from visualization_msgs.msg import Marker, MarkerArray

from px4_teleop.common.colour import hue_rgba_id
from px4_teleop.common.transforms import get_euler_from_quaternion

HOME_UID = 0
HOME_NAME = 'home'


def waypoint_fid(uid):
    """Map a waypoint uid into the negative id space manhattan_planner reads.

    frontier_explorer's ids start at 1 (`_next_id = 0` then pre-increment), so
    negatives are free and a waypoint goal can never collide with a frontier.
    """
    return -(int(uid) + 1)


class WaypointManager(Node):
    def __init__(self):
        super().__init__('waypoint_manager')

        p = self.declare_parameter
        self.global_frame = p('global_frame', 'map').value
        self.robot_frame = p('robot_frame', 'custom_x500_0').value
        self.frontier_topic = p('frontier_topic', '/nav/closest_frontier').value
        self.goal_topic = p('goal_topic', '/nav/goal').value
        self.mode_request_topic = p('mode_request_topic', '/mode/request').value
        self.min_interval = p('min_interval', 1.0).value
        self.arrival_radius = p('arrival_radius', 0.6).value
        self.marker_z = p('marker_z', 0.35).value
        self.button_home = p('button_home', 8).value
        self.button_manual = p('button_manual', 7).value

        # /waypoint/list latches: the list changes rarely and `ros2 topic echo
        # --once` must work at any time, not only just after a save.
        latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)

        self.pub_goal = self.create_publisher(PoseStamped, self.goal_topic, 1)
        self.pub_list = self.create_publisher(String, '/waypoint/list', latched)
        self.pub_markers = self.create_publisher(MarkerArray, '/waypoint/markers', 1)
        self.pub_mode = self.create_publisher(String, self.mode_request_topic, 1)

        self.create_subscription(PoseStamped, self.frontier_topic,
                                 self._frontier_cb, 1)
        self.create_subscription(String, '/waypoint/save', self._save_cb, 10)
        self.create_subscription(String, '/waypoint/goto', self._goto_cb, 10)
        self.create_subscription(String, '/waypoint/delete', self._delete_cb, 10)
        self.create_subscription(Empty, '/waypoint/clear', self._clear_cb, 10)
        self.create_subscription(Joy, 'joy', self._joy_cb, 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self._wps = {}                # uid -> dict(name, x, y, z, yaw)
        self._next_uid = HOME_UID + 1
        self._active = None           # uid of the override, None = passthrough
        self._arrived = False         # so arrival logs once, not every tick
        self._frontier = None         # last message from the frontier planner
        self._prev_buttons = None
        self._joy_len_warned = False

        self.create_timer(self.min_interval, self._timer_cb)

        self.get_logger().info(
            f'waypoint_manager: {self.frontier_topic} -> {self.goal_topic} '
            f'(mux); button {self.button_home} = go home; '
            f'`ros2 topic pub -1 /waypoint/goto std_msgs/msg/String "{{data: home}}"`')

    # ---- pose ----
    def _drone_pose(self):
        """(x, y, z, yaw) of the drone in the global frame, or None."""
        try:
            t = self.tf_buffer.lookup_transform(
                self.global_frame, self.robot_frame, rclpy.time.Time())
        except TransformException:
            return None
        tr, q = t.transform.translation, t.transform.rotation
        _, _, yaw = get_euler_from_quaternion(q.w, q.x, q.y, q.z)
        return float(tr.x), float(tr.y), float(tr.z), float(yaw)

    def _capture_home(self):
        """Store the spawn pose as uid 0, once, on the first TF fix.

        Deliberately NOT hardcoded to (0, 0): the map frame originates wherever
        slam_toolbox converged, which need not be where the drone is standing
        when this node comes up.
        """
        if HOME_UID in self._wps:
            return
        pose = self._drone_pose()
        if pose is None:
            return
        x, y, z, yaw = pose
        self._wps[HOME_UID] = {'name': HOME_NAME, 'x': x, 'y': y, 'z': z, 'yaw': yaw}
        self.get_logger().info(
            f'home captured as uid {HOME_UID} at ({x:.2f}, {y:.2f}, {z:.2f})')
        self._publish_list()

    # ---- lookup ----
    def _resolve(self, key):
        """Find a waypoint by uid or by name. Returns the uid, or None."""
        key = key.strip()
        if not key:
            return None
        try:
            uid = int(key)
        except ValueError:
            for uid, wp in self._wps.items():
                if wp['name'] == key:
                    return uid
            return None
        return uid if uid in self._wps else None

    # ---- commands ----
    def _save_cb(self, msg):
        pose = self._drone_pose()
        if pose is None:
            self.get_logger().warn(
                f'cannot save: no transform {self.global_frame} -> {self.robot_frame}')
            return
        name = msg.data.strip()
        if name == HOME_NAME or self._resolve(name) == HOME_UID:
            self.get_logger().warn(f'refusing to overwrite uid {HOME_UID} ({HOME_NAME})')
            return

        uid = self._next_uid
        self._next_uid += 1
        x, y, z, yaw = pose
        self._wps[uid] = {'name': name or f'wp{uid}', 'x': x, 'y': y,
                          'z': z, 'yaw': yaw}
        # A topic cannot return the uid, so the log is the only way to learn it.
        self.get_logger().info(
            f"saved waypoint uid {uid} '{self._wps[uid]['name']}' at "
            f'({x:.2f}, {y:.2f}, {z:.2f})')
        self._publish_list()

    def _goto_cb(self, msg):
        uid = self._resolve(msg.data)
        if uid is None:
            self.get_logger().warn(
                f"no waypoint '{msg.data.strip()}'; known: {self._known()}")
            return
        self._activate(uid, f"goto '{msg.data.strip()}'")

    def _delete_cb(self, msg):
        uid = self._resolve(msg.data)
        if uid is None:
            self.get_logger().warn(f"no waypoint '{msg.data.strip()}'")
            return
        if uid == HOME_UID:
            self.get_logger().warn(f'refusing to delete uid {HOME_UID} ({HOME_NAME})')
            return
        name = self._wps.pop(uid)['name']
        if self._active == uid:
            self._release(f"waypoint '{name}' deleted")
        self.get_logger().info(f"deleted waypoint uid {uid} '{name}'")
        self._publish_list()

    def _clear_cb(self, _msg):
        if self._active is None:
            return
        self._release('cleared')

    def _activate(self, uid, why):
        if self._active == uid:
            return
        self._active = uid
        self._arrived = False
        wp = self._wps[uid]
        self.get_logger().info(
            f"override -> uid {uid} '{wp['name']}' ({wp['x']:.2f}, {wp['y']:.2f}) [{why}]")
        # Nothing flies unless path_follower is the forwarded source.
        self._request_mode('AUTO')

    def _release(self, why):
        self._active = None
        self._arrived = False
        self.get_logger().info(f'override released ({why}); frontier goals pass through')

    def _request_mode(self, mode):
        self.pub_mode.publish(String(data=mode))

    def _known(self):
        return sorted((uid, wp['name']) for uid, wp in self._wps.items())

    # ---- joystick ----
    def _joy_cb(self, msg):
        buttons = list(msg.buttons)
        prev, self._prev_buttons = self._prev_buttons, buttons

        if not self._joy_len_warned and len(buttons) <= self.button_home:
            self._joy_len_warned = True
            # Silently doing nothing forever is the worst failure mode for a
            # safety control, so say it out loud the first time we see the pad.
            self.get_logger().warn(
                f'joystick reports {len(buttons)} buttons, so index '
                f'{self.button_home} can never fire: the go-home button is DEAD '
                f'on this pad. Set button_home to a valid index.')

        def pressed(idx):
            if idx < 0 or idx >= len(buttons):
                return False
            now = buttons[idx] > 0.5
            was = prev is not None and idx < len(prev) and prev[idx] > 0.5
            return now and not was

        # One-way on purpose: a second press of a go-home button must never
        # cancel the go-home.
        if pressed(self.button_home):
            if HOME_UID in self._wps:
                self._activate(HOME_UID, f'button {self.button_home}')
            else:
                self.get_logger().warn(
                    'go-home pressed but home is not captured yet (no TF)')
        # Taking manual control and handing back with AUTO should resume
        # exploring, not silently fly home again.
        if pressed(self.button_manual) and self._active is not None:
            self._release(f'button {self.button_manual} (MANUAL)')

    # ---- mux ----
    def _frontier_cb(self, msg):
        self._frontier = msg

    def _timer_cb(self):
        self._capture_home()

        if self._active is not None and self._active in self._wps:
            self._publish_waypoint_goal()
        elif self._frontier is not None:
            # Verbatim, sentinel included: idle behaviour must be identical to
            # having no mux at all.
            self.pub_goal.publish(self._frontier)

        self._publish_markers()

    def _publish_waypoint_goal(self):
        wp = self._wps[self._active]
        ps = PoseStamped()
        ps.header.frame_id = self.global_frame
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = wp['x']
        ps.pose.position.y = wp['y']
        ps.pose.position.z = wp['z']
        # Same channel manhattan_planner already reads: the id rides in z.
        ps.pose.orientation = Quaternion(w=1.0, z=float(waypoint_fid(self._active)))
        self.pub_goal.publish(ps)

        pose = self._drone_pose()
        if pose is not None and not self._arrived:
            if math.hypot(pose[0] - wp['x'], pose[1] - wp['y']) <= self.arrival_radius:
                self._arrived = True
                self.get_logger().info(
                    f"reached waypoint uid {self._active} '{wp['name']}'; holding "
                    f'(publish /waypoint/clear to resume exploring)')

    # ---- outputs ----
    def _publish_list(self):
        lines = [f"{uid} {wp['name']} {wp['x']:.3f} {wp['y']:.3f} {wp['z']:.3f}"
                 for uid, wp in sorted(self._wps.items())]
        self.pub_list.publish(String(data='\n'.join(lines)))

    def _publish_markers(self):
        markers = MarkerArray()
        for uid, wp in sorted(self._wps.items()):
            col = hue_rgba_id(uid)
            active = (uid == self._active)

            m = Marker()
            m.header.frame_id = self.global_frame
            m.ns, m.id = 'waypoints', uid
            m.type, m.action = Marker.SPHERE, Marker.ADD
            m.pose.position.x = wp['x']
            m.pose.position.y = wp['y']
            m.pose.position.z = self.marker_z
            m.pose.orientation.w = 1.0
            s = 0.35 if active else 0.20
            m.scale.x = m.scale.y = m.scale.z = s
            m.color = col
            m.color.a = 1.0 if active else 0.5
            markers.markers.append(m)

            t = Marker()
            t.header.frame_id = self.global_frame
            t.ns, t.id = 'waypoint_labels', uid
            t.type = Marker.TEXT_VIEW_FACING
            t.action = Marker.ADD
            t.pose.position.x = wp['x']
            t.pose.position.y = wp['y']
            t.pose.position.z = self.marker_z + 0.3
            t.pose.orientation.w = 1.0
            t.scale.z = 0.22
            t.color = col
            t.color.a = 1.0
            t.text = wp['name']
            markers.markers.append(t)

        if markers.markers:
            self.pub_markers.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = WaypointManager()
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
