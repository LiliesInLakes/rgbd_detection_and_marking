#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PoseWithCovarianceStamped

class TofAdapter(Node):
    def __init__(self):
        super().__init__('tof_adapter')
        
        self.sub = self.create_subscription(
            LaserScan,
            '/tof_scan',
            self.scan_callback,
            rclpy.qos.qos_profile_sensor_data
        )
        
        self.pub = self.create_publisher(
            PoseWithCovarianceStamped,
            '/rbl/tof_pose',
            10
        )
        
        # Variance calculated from model.sdf (0.01m stddev -> 0.0001 variance)
        self.z_variance = 0.0001

    def scan_callback(self, msg):
        if not msg.ranges:
            return
            
        distance = msg.ranges[0]
        if distance < msg.range_min or distance > msg.range_max:
            return
            
        pose_msg = PoseWithCovarianceStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = 'odom'
        
        pose_msg.pose.pose.position.z = distance
        
        # We only provide Z data, so we leave X and Y variance very high (untrusted), and Z with our researched variance
        cov = [0.0] * 36
        cov[0] = 9999.0  # X variance
        cov[7] = 9999.0  # Y variance
        cov[14] = self.z_variance  # Z variance
        
        pose_msg.pose.covariance = cov
        
        self.pub.publish(pose_msg)

def main(args=None):
    rclpy.init(args=args)
    node = TofAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
