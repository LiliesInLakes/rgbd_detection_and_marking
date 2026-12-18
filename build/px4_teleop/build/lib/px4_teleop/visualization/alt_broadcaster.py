import rclpy
import math
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_ros import TransformBroadcaster
from px4_msgs.msg import VehicleOdometry
from nav_msgs.msg import Path
from rclpy.executors import ExternalShutdownException
from px4_teleop.common.transforms import get_euler_from_quaternion, get_quaternion_from_euler
class AltBroadcaster(Node):
    def __init__(self):
        super().__init__('alt_broadcaster')
        
        self.sub = self.create_subscription(
            VehicleOdometry,
            '/fmu/out/true_vehicle_odometry',
            self.odom_callback,
            rclpy.qos.qos_profile_sensor_data
        )
        
        self.tf_broadcaster = TransformBroadcaster(self)

        self.pose_pub = self.create_publisher(
            PoseStamped, 
            '/gt_drone_pose', 
            10
        )

        self.path_pub = self.create_publisher(
            Path,
            '/gt_drone_path',
            10
        )
        self.path_msg = Path()
        
        self.initial_pos = None
        self.initial_yaw = None

    def odom_callback(self, msg):
        if math.isnan(msg.position[0]) or math.isnan(msg.q[0]):
            return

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
        
        # === 1. BROADCAST THE TF (odom -> gt_custom_x500_0) ===
        t = TransformStamped()
        t.header.stamp = current_time
        t.header.frame_id = 'odom'
        t.child_frame_id = 'gt_custom_x500_0'
        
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
    alt_node = AltBroadcaster()

    try:
        rclpy.spin(alt_node)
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
