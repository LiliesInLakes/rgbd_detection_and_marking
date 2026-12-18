#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import FluidPressure
from geometry_msgs.msg import PoseWithCovarianceStamped
import math

class BaroAdapter(Node):
    def __init__(self):
        super().__init__('baro_adapter')
        
        self.sub = self.create_subscription(
            FluidPressure,
            '/air_pressure',
            self.pressure_callback,
            rclpy.qos.qos_profile_sensor_data
        )
        
        self.pub = self.create_publisher(
            PoseWithCovarianceStamped,
            '/rbl/baro_pose',
            10
        )
        
        self.p0 = None
        
        # Variance calculated from model.sdf (0.25m stddev -> 0.0625 variance)
        self.z_variance = 0.0625

    def pressure_callback(self, msg):
        pressure = msg.fluid_pressure
        
        if self.p0 is None:
            self.p0 = pressure
            self.get_logger().info(f"Initialized Ground Pressure: {self.p0} Pa")
            return
            
        # Standard barometric formula relative to start
        # h = 44330 * (1 - (P/P0)^(1/5.255))
        altitude = 44330.0 * (1.0 - math.pow((pressure / self.p0), (1.0 / 5.255)))
        
        pose_msg = PoseWithCovarianceStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = 'odom'
        
        pose_msg.pose.pose.position.z = altitude
        
        # We only provide Z data, so we leave X and Y variance very high (untrusted), and Z with our researched variance
        cov = [0.0] * 36
        cov[0] = 9999.0  # X variance
        cov[7] = 9999.0  # Y variance
        cov[14] = self.z_variance  # Z variance
        
        pose_msg.pose.covariance = cov
        
        self.pub.publish(pose_msg)

def main(args=None):
    rclpy.init(args=args)
    node = BaroAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
