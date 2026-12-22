#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

class ExoMotionNode(Node):
    def __init__(self):
        super().__init__('exo_motion_node')

        # Subscribes to Right-Hand Data from Camera Node
        self.hand_sub = self.create_subscription(
            Float64MultiArray, '/right_hand/data', self.hand_callback, 10)

        # Publishes 5-DOF Joint Targets to Gravity-Compensated PD Controller
        self.cmd_pub = self.create_publisher(
            Float64MultiArray, '/exo_gravity_pd_controller/commands', 10)

        self.get_logger().info('Exo Motion Node Ready. Subscribed to /right_hand/data...')

    def hand_callback(self, msg):
        if len(msg.data) < 3:
            self.get_logger().warn('Invalid /right_hand/data message length.')
            return

        palm_x, palm_y, openness = msg.data[0], msg.data[1], msg.data[2]

        # Map right-hand data to 5 exoskeleton joints (radians)
        abduction = (palm_x - 0.5) * 1.2          # Left/Right swing
        shoulder_flex = (1.0 - palm_y) * 1.0      # Up/Down shoulder lift
        elbow_flex = (1.0 - palm_y) * 1.2         # Up/Down elbow bend
        forearm_rot = 0.0
        wrist_flex = 0.5 if openness < 0.25 else 0.0  # Fist -> flex wrist

        cmd = Float64MultiArray()
        cmd.data = [
            round(abduction, 3),
            round(shoulder_flex, 3),
            round(elbow_flex, 3),
            forearm_rot,
            wrist_flex
        ]

        self.cmd_pub.publish(cmd)
        self.get_logger().info(f'Commanding Gazebo Exo: {cmd.data}')

def main(args=None):
    rclpy.init(args=args)
    node = ExoMotionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
