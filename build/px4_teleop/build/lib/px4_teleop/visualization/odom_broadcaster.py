"""Publish PX4's EKF2 estimate as TF/pose/path, re-origined to the launch pose.

Also publishes the ONE static transform that lets other nodes get from the SLAM
`map` frame into PX4's own NED frame: `odom -> px4_local_enu`.

`odom` is this node's re-origined frame: p_odom = Rz(-yaw0) * (p_enu - pos0),
where pos0/yaw0 are the first EKF2 sample. `px4_local_enu` is PX4's EKF origin
expressed in ENU axes, so a consumer can look up `px4_local_enu <- map` in one
shot and swap ENU->NED (N=y, E=x, D=-z) to get a PX4-frame setpoint, instead of
reconstructing the same transform per tick by differencing two independent
estimators' yaw. The constants only exist inside this node, which is why the
transform has to be published from here.

DIRECTION MATTERS, and it is not free to choose. `slam_toolbox` publishes
`map -> odom`, so `odom`'s parent is already taken. A frame has exactly one
parent in tf2, so publishing `px4_local_enu -> odom` does not add a link - it
forks the tree into two unconnected halves and every `px4_local_enu <-> map`
lookup fails with "Tf has two or more unconnected trees". `px4_local_enu` must
therefore hang off `odom` as a CHILD. Lookups work in either direction, so
nothing downstream cares; the tree topology does.
"""

import rclpy
import math
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
from px4_msgs.msg import VehicleOdometry
from nav_msgs.msg import Path
from rclpy.executors import ExternalShutdownException
from px4_teleop.common.transforms import get_euler_from_quaternion, get_quaternion_from_euler


PX4_ENU_FRAME = 'px4_local_enu'


class OdomBroadcaster(Node):
    def __init__(self):
        super().__init__('odom_broadcaster')
        
        self.sub = self.create_subscription(
            VehicleOdometry,
            '/fmu/out/vehicle_odometry',
            self.odom_callback,
            rclpy.qos.qos_profile_sensor_data
        )
        
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)

        self.pose_pub = self.create_publisher(
        	PoseStamped, 
        	'/drone_pose', 
        	10
        )

        self.path_pub = self.create_publisher(
            Path,
            '/drone_path',
            10
        )
        self.path_msg = Path()
        
        self.initial_pos = None
        self.initial_yaw = None
        self.reset_counter = None

    def _publish_origin_tf(self):
        """Static `odom -> px4_local_enu` (a CHILD of odom - see the module docstring).

        This node's re-origin is p_odom = Rz(-yaw0)*(p_enu - pos0), i.e. the
        transform odom->px4_local_enu is Rz(yaw0) with translation pos0. Since
        `odom` is spoken for, we publish that relation inverted:
            R' = Rz(-yaw0)      t' = -Rz(-yaw0) * pos0
        """
        c, s = math.cos(-self.initial_yaw), math.sin(-self.initial_yaw)
        px, py, pz = self.initial_pos

        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'odom'
        t.child_frame_id = PX4_ENU_FRAME
        t.transform.translation.x = float(-(c * px - s * py))
        t.transform.translation.y = float(-(s * px + c * py))
        t.transform.translation.z = float(-pz)
        q_w, q_x, q_y, q_z = get_quaternion_from_euler(0.0, 0.0, -self.initial_yaw)
        t.transform.rotation.w = float(q_w)
        t.transform.rotation.x = float(q_x)
        t.transform.rotation.y = float(q_y)
        t.transform.rotation.z = float(q_z)
        self.static_tf_broadcaster.sendTransform(t)
        self.get_logger().info(
            f'odom -> {PX4_ENU_FRAME} published (EKF origin at odom pos0={self.initial_pos} '
            f'yaw0={self.initial_yaw:.3f} rad)')

    def odom_callback(self, msg):
        if math.isnan(msg.position[0]) or math.isnan(msg.q[0]):
            return

        # An EKF2 origin reset moves the NED frame under us, which silently
        # invalidates both the re-origin and the static transform above (and so
        # every position setpoint derived from it). Re-latch and say so loudly.
        if self.reset_counter is None:
            self.reset_counter = msg.reset_counter
        elif msg.reset_counter != self.reset_counter:
            self.get_logger().warn(
                f'EKF2 reset_counter {self.reset_counter} -> {msg.reset_counter}: '
                f're-latching the odom origin; /drone_path before this point is in a '
                f'different frame')
            self.reset_counter = msg.reset_counter
            self.initial_pos = None
            self.initial_yaw = None
            self.path_msg.poses.clear()

        current_time = self.get_clock().now().to_msg()
        
        # Quaternion NED -> ENU conversion
        roll_ned, pitch_ned, yaw_ned = get_euler_from_quaternion(msg.q[0], msg.q[1], msg.q[2], msg.q[3])
        yaw_enu = -yaw_ned + math.pi/2.0
        
        # Raw ENU position
        raw_x = float(msg.position[1])   # East
        raw_y = float(msg.position[0])   # North
        raw_z = float(-msg.position[2])  # Up
        
        if self.initial_pos is None:
            self.initial_pos = (raw_x, raw_y, raw_z)
            self.initial_yaw = yaw_enu
            self._publish_origin_tf()
            
        # 1. Translate relative to start
        rel_x = raw_x - self.initial_pos[0]
        rel_y = raw_y - self.initial_pos[1]
        rel_z = raw_z - self.initial_pos[2]
        
        # 2. Rotate position by -initial_yaw
        theta = -self.initial_yaw
        rot_x = rel_x * math.cos(theta) - rel_y * math.sin(theta)
        rot_y = rel_x * math.sin(theta) + rel_y * math.cos(theta)
        rot_z = rel_z
        
        # 3. Apply yaw offset
        yaw_enu_corrected = yaw_enu - self.initial_yaw
        roll_enu = roll_ned
        pitch_enu = -pitch_ned
        
        q_w, q_x, q_y, q_z = get_quaternion_from_euler(roll_enu, pitch_enu, yaw_enu_corrected)
        
        # === 1. BROADCAST THE TF (odom -> custom_x500_0) ===
        # Reverted back to Stage 1: EKF2 directly provides the odom frame for SLAM.
        # Since xy_feeder only feeds upon SLAM update, the loop is heavily damped.
        t = TransformStamped()
        t.header.stamp = current_time
        t.header.frame_id = 'odom'
        t.child_frame_id = 'custom_x500_0'
        
        t.transform.translation.x = rot_x
        t.transform.translation.y = rot_y
        t.transform.translation.z = rot_z
        
        t.transform.rotation.w = float(q_w)
        t.transform.rotation.x = float(q_x)
        t.transform.rotation.y = float(q_y)
        t.transform.rotation.z = float(q_z)
        
        self.tf_broadcaster.sendTransform(t)

        # === 2. PUBLISH THE POSE (For the RViz Path display) ===
        pose = PoseStamped()
        pose.header.stamp = current_time
        pose.header.frame_id = 'odom'
        
        pose.pose.position.x = rot_x
        pose.pose.position.y = rot_y
        pose.pose.position.z = rot_z
        
        pose.pose.orientation.w = float(q_w)
        pose.pose.orientation.x = float(q_x)
        pose.pose.orientation.y = float(q_y)
        pose.pose.orientation.z = float(q_z)
        
        self.pose_pub.publish(pose)


        self.path_msg.header.stamp = current_time
        self.path_msg.header.frame_id = 'odom'
        self.path_msg.poses.append(pose)

        if len(self.path_msg.poses) > 1000:
        	self.path_msg.poses.pop(0)

        self.path_pub.publish(self.path_msg)

def main(args=None):
    rclpy.init(args=args)
    broad_node = OdomBroadcaster()

    try:
        rclpy.spin(broad_node)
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