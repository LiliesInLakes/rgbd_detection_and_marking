#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from geometry_msgs.msg import PoseWithCovarianceStamped
from px4_teleop.common.transforms import get_euler_from_quaternion, get_quaternion_from_euler
class SlamPoseAdapter(Node):
    def __init__(self):
        super().__init__('slam_pose_adapter')
        
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # Subscribe to SLAM Toolbox's native /pose topic to get dynamic covariance
        self.pose_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            '/pose',
            self.pose_callback,
            10
        )
        
        self.pub = self.create_publisher(
            PoseWithCovarianceStamped,
            '/rbl/slam_pose',
            10
        )
        
        self.received_pose_topic = False
        self.timer = self.create_timer(0.05, self.timer_callback) # Fallback 20Hz TF poller

    def pose_callback(self, msg):
        self.received_pose_topic = True
        
        out_msg = PoseWithCovarianceStamped()
        out_msg.header.stamp = msg.header.stamp
        # Must be in odom frame for robot_localization EKF
        out_msg.header.frame_id = 'odom'
        
        out_msg.pose.pose.position = msg.pose.pose.position
        out_msg.pose.pose.position.z = 0.0 # Ignore Z from SLAM
        
        # Flatten quaternion to pure Yaw (strip Roll/Pitch)
        q = msg.pose.pose.orientation
        _, _, yaw = get_euler_from_quaternion(q.w, q.x, q.y, q.z)
        w, x, y, z = get_quaternion_from_euler(0.0, 0.0, yaw)
        
        out_msg.pose.pose.orientation.w = w
        out_msg.pose.pose.orientation.x = x
        out_msg.pose.pose.orientation.y = y
        out_msg.pose.pose.orientation.z = z
        
        # Copy dynamic covariance from SLAM Toolbox, but mask out Z, Roll, Pitch
        cov = list(msg.pose.covariance)
        # Ensure Z, Roll, Pitch variance are untrusted (high)
        cov[14] = 9999.0  # Z
        cov[21] = 9999.0  # Roll
        cov[28] = 9999.0  # Pitch
        
        out_msg.pose.covariance = cov
        self.pub.publish(out_msg)

    def timer_callback(self):
        # Only use TF lookup fallback if /pose topic is not being published
        if self.received_pose_topic:
            return
            
        try:
            t = self.tf_buffer.lookup_transform(
                'map',
                'custom_x500_0',
                rclpy.time.Time()
            )
        except TransformException:
            return
            
        pose_msg = PoseWithCovarianceStamped()
        pose_msg.header.stamp = t.header.stamp
        pose_msg.header.frame_id = 'odom'
        
        pose_msg.pose.pose.position.x = t.transform.translation.x
        pose_msg.pose.pose.position.y = t.transform.translation.y
        pose_msg.pose.pose.position.z = 0.0
        
        # Flatten TF quaternion to pure Yaw
        q = t.transform.rotation
        _, _, yaw = get_euler_from_quaternion(q.w, q.x, q.y, q.z)
        w, x, y, z = get_quaternion_from_euler(0.0, 0.0, yaw)
        
        pose_msg.pose.pose.orientation.w = w
        pose_msg.pose.pose.orientation.x = x
        pose_msg.pose.pose.orientation.y = y
        pose_msg.pose.pose.orientation.z = z
        
        cov = [0.0] * 36
        cov[0] = 0.0025  # X fallback
        cov[7] = 0.0025  # Y fallback
        cov[14] = 9999.0  # Z
        cov[21] = 9999.0  # Roll
        cov[28] = 9999.0  # Pitch
        cov[35] = 0.0025 # Yaw fallback
        
        pose_msg.pose.covariance = cov
        self.pub.publish(pose_msg)

def main(args=None):
    rclpy.init(args=args)
    node = SlamPoseAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
