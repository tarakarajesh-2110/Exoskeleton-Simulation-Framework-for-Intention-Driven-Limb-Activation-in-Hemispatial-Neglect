#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float64MultiArray
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import mediapipe as mp

class WebcamEegNode(Node):
    def __init__(self):
        super().__init__('webcam_eeg_node')
        self.bridge = CvBridge()
        self.triggered = False

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.6
        )

        self.eeg_sub = self.create_subscription(
            Bool, '/eeg/intent', self.eeg_callback, 10)

        self.exo_pub = self.create_publisher(
            Float64MultiArray, '/exo_gravity_pd_controller/commands', 10)

        self.debug_img_pub = self.create_publisher(
            Image, '/webcam/triggered_image', 10)

        self.get_logger().info('Right-Hand EEG Node Ready. Waiting for /eeg/intent (True)...')

    def eeg_callback(self, msg):
        if msg.data and not self.triggered:
            self.triggered = True
            self.get_logger().info('EEG Intent Received! Scanning PC webcam for RIGHT hand...')
            self.capture_and_command()
        elif not msg.data:
            self.triggered = False

    def capture_and_command(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.get_logger().error('Could not open PC webcam (/dev/video0)!')
            return

        ret, frame = False, None
        for _ in range(5):
            ret, frame = cap.read()
        cap.release()

        if not ret or frame is None:
            self.get_logger().error('Failed to capture webcam frame.')
            return

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        right_hand_landmarks = None
        if results.multi_hand_landmarks and results.multi_handedness:
            for landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                if handedness.classification[0].label == 'Right':
                    right_hand_landmarks = landmarks
                    break

        if right_hand_landmarks is None:
            self.get_logger().warn('No RIGHT hand detected (ignoring left hand if present). Holding pose.')
            self.debug_img_pub.publish(self.bridge.cv2_to_imgmsg(frame, encoding='bgr8'))
            return

        palm = right_hand_landmarks.landmark[9]
        self.mp_draw.draw_landmarks(frame, right_hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
        self.debug_img_pub.publish(self.bridge.cv2_to_imgmsg(frame, encoding='bgr8'))

        abduction = (palm.x - 0.5) * 1.2
        shoulder_flex = (1.0 - palm.y) * 1.0
        elbow_flex = (1.0 - palm.y) * 1.2
        forearm_rot = 0.0
        wrist_flex = 0.0

        target_joints = [
            round(abduction, 3),
            round(shoulder_flex, 3),
            round(elbow_flex, 3),
            forearm_rot,
            wrist_flex
        ]

        cmd = Float64MultiArray()
        cmd.data = target_joints
        self.exo_pub.publish(cmd)
        self.get_logger().info(f'Right hand at ({palm.x:.2f}, {palm.y:.2f}) -> Moving Exo: {target_joints}')

def main(args=None):
    rclpy.init(args=args)
    node = WebcamEegNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
