import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from tf2_msgs.msg import TFMessage
from px4_msgs.msg import VehicleOdometry
from rclpy.executors import ExternalShutdownException
import math
from px4_teleop.common.transforms import get_euler_from_quaternion, get_quaternion_from_euler
class GtAdapter(Node):
    def __init__(self):
        super().__init__('gt_adapter')
        
        self.sub = self.create_subscription(
            TFMessage,
            '/gz_poses',
            self.pose_callback,
            10
        )
        
        # PX4's XRCE-DDS subscriptions use Best Effort QoS — must match
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.pub = self.create_publisher(
            VehicleOdometry,
            '/fmu/out/true_vehicle_odometry',
            qos
        )

    def pose_callback(self, msg):
        # Guard clause if the array is empty
        if not msg.transforms:
            return
            
        # Index 0 is always the root chassis (custom_x500_0)
        transform = msg.transforms[0]
        
        px4_msg = VehicleOdometry()
        
        # Set to 0: PX4's XRCE-DDS bridge stamps with hrt_absolute_time()
        px4_msg.timestamp = 0
        px4_msg.timestamp_sample = 0
        
        # Set coordinate frame flags (1 = POSE_FRAME_NED)
        px4_msg.pose_frame = VehicleOdometry.POSE_FRAME_NED
        px4_msg.velocity_frame = VehicleOdometry.VELOCITY_FRAME_NED
        
        # EKF2 KALMAN FILTER VARIANCES
        # The EKF2 will reject the data if uncertainty is exactly 0.0
        px4_msg.position_variance = [0.01, 0.01, 0.01]
        px4_msg.orientation_variance = [0.01, 0.01, 0.01]
        px4_msg.velocity_variance = [0.01, 0.01, 0.01]

        # Quality indicator (0-100) — helps EKF2 weight the data
        px4_msg.quality = 100
        
        # Convert Gazebo ENU -> PX4 NED
        # Gazebo ENU: x=East, y=North, z=Up
        # PX4 NED:    x=North, y=East, z=Down
        px4_msg.position[0] = float(transform.transform.translation.y)   # North = Y_enu
        px4_msg.position[1] = float(transform.transform.translation.x)   # East  = X_enu
        px4_msg.position[2] = float(-transform.transform.translation.z)  # Down  = -Z_enu
        
        # Quaternion ENU -> NED conversion [w, x, y, z]
        roll_enu, pitch_enu, yaw_enu = get_euler_from_quaternion(
            transform.transform.rotation.w,
            transform.transform.rotation.x,
            transform.transform.rotation.y,
            transform.transform.rotation.z
        )
        
        yaw_ned = -yaw_enu + math.pi/2.0
        roll_ned = roll_enu
        pitch_ned = -pitch_enu
        
        q_w, q_x, q_y, q_z = get_quaternion_from_euler(roll_ned, pitch_ned, yaw_ned)
        
        px4_msg.q[0] = float(q_w)
        px4_msg.q[1] = float(q_x)
        px4_msg.q[2] = float(q_y)
        px4_msg.q[3] = float(q_z)
        
        self.pub.publish(px4_msg)

def main(args=None):
    rclpy.init(args=args)
    adapter_node = GtAdapter()

    try:
        rclpy.spin(adapter_node)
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