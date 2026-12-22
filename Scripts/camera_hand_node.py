#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float64MultiArray
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import mediapipe as mp
import math

class CameraHandNode(Node):
    def __init__(self):
        super().__init__('camera_hand_node')
        self.bridge = CvBridge()
        self.triggered = False

        # MediaPipe Right-Hand Detector
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.6
        )

        # Subscribes to EEG Intent Trigger
        self.eeg_sub = self.create_subscription(
            Bool, '/eeg/intent', self.eeg_callback, 10)

        # Publishes Right-Hand Data [palm_x, palm_y, openness]
        self.hand_pub = self.create_publisher(
            Float64MultiArray, '/right_hand/data', 10)

        # Publishes Annotated Image for Visualization
        self.img_pub = self.create_publisher(
            Image, '/webcam/triggered_image', 10)

        self.get_logger().info('Camera Hand Node Ready. Waiting for /eeg/intent (True)...')

    def eeg_callback(self, msg):
        if msg.data and not self.triggered:
            self.triggered = True
            self.get_logger().info('EEG Trigger Received -> Capturing PC Webcam...')
            self.process_webcam()
        elif not msg.data:
            self.triggered = False

    def process_webcam(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.get_logger().error('Failed to open PC webcam (/dev/video0).')
            return

        ret, frame = False, None
        for _ in range(5):
            ret, frame = cap.read()
        cap.release()

        if not ret or frame is None:
            self.get_logger().error('Failed to read frame from webcam.')
            return

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        right_hand = None
        if results.multi_hand_landmarks and results.multi_handedness:
            for landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                if handedness.classification[0].label == 'Right':
                    right_hand = landmarks
                    break

        if right_hand is None:
            self.get_logger().warn('No RIGHT hand detected in frame.')
            self.img_pub.publish(self.bridge.cv2_to_imgmsg(frame, encoding='bgr8'))
            return

        # Draw landmarks & publish debug image
        self.mp_draw.draw_landmarks(frame, right_hand, self.mp_hands.HAND_CONNECTIONS)
        self.img_pub.publish(self.bridge.cv2_to_imgmsg(frame, encoding='bgr8'))

        # Extract palm position (Landmark 9) and openness (Wrist [0] to Index Tip)
        palm = right_hand.landmark[9]
        wrist = right_hand.landmark[0]
        index_tip = right_hand.landmark[8]
        openness = math.hypot(index_tip.x - wrist.x, index_tip.y - wrist.y)

        # Publish [palm_x, palm_y, openness] to /right_hand/data
        hand_msg = Float64MultiArray()
        hand_msg.data = [round(palm.x, 4), round(palm.y, 4), round(openness, 4)]
        self.hand_pub.publish(hand_msg)
        self.get_logger().info(f'Published /right_hand/data: {hand_msg.data}')

def main(args=None):
    rclpy.init(args=args)
    node = CameraHandNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
