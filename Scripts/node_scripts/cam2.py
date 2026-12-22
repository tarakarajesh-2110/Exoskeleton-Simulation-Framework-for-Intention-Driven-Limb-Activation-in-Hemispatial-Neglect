#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float64MultiArray

import cv2
import numpy as np
import mediapipe as mp

class RightArmFusionNode(Node):
    def __init__(self):
        super().__init__('right_arm_fusion_node')
        
        self.cmd_pub = self.create_publisher(
            Float64MultiArray, '/exo_gravity_pd_controller/commands', 10)
        
        self.eeg_sub = self.create_subscription(
            Bool, '/eeg/intent', self.eeg_callback, 10)
        self.eeg_active = False
        
        self.timer = self.create_timer(0.033, self.timer_callback)

        # Open Laptop Webcam (0) and USB Webcam (2) with V4L2 + MJPG for dual-stream stability
        self.camA = cv2.VideoCapture(0, cv2.CAP_V4L2)
        self.camB = cv2.VideoCapture(2, cv2.CAP_V4L2)
        for name, cam in [("Cam A (Laptop)", self.camA), ("Cam B (USB)", self.camB)]:
            if cam.isOpened():
                cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.get_logger().info(f"{name} opened successfully!")
            else:
                self.get_logger().warn(f"{name} failed to open!")

        self.mp_holistic = mp.solutions.holistic
        self.mp_draw = mp.solutions.drawing_utils
        self.tracker_A = self.mp_holistic.Holistic(
            model_complexity=1, min_detection_confidence=0.6, min_tracking_confidence=0.6)
        self.tracker_B = self.mp_holistic.Holistic(
            model_complexity=1, min_detection_confidence=0.6, min_tracking_confidence=0.6) if self.camB.isOpened() else None

        # Exact URDF limits: [abduction_adduction, flexion_extension, el_flexion_extension, forearm, wrist]
        self.URDF_MIN = [-1.49, -0.85, -0.10, -1.20, -0.47]
        self.URDF_MAX = [ 0.42,  0.45,  1.52,  0.01,  1.27]

        # Low-pass filter & deadband
        self.ALPHA = 0.18
        self.DEADBAND = 0.015
        self.smoothed_rad = [-1.45, 0.0, 0.0, 0.0, 0.0]
        self.last_published = [-1.45, 0.0, 0.0, 0.0, 0.0]
        
        self.get_logger().info("Direct Anatomical Right-Arm Node Ready! Waiting for /eeg/intent (True)...")

    def eeg_callback(self, msg):
        if msg.data and not self.eeg_active:
            self.get_logger().info("EEG Intent ON -> Exoskeleton duplicating your exact arm pose!")
        elif not msg.data and self.eeg_active:
            self.get_logger().info("EEG Intent OFF -> Holding current Exoskeleton pose.")
        self.eeg_active = msg.data

    def calculate_angle_3d(self, v1, v2):
        dot = np.dot(v1, v2)
        norm = np.linalg.norm(v1) * np.linalg.norm(v2)
        if norm < 1e-6:
            return 0.0
        return np.degrees(np.arccos(np.clip(dot / norm, -1.0, 1.0)))

    def extract_right_side_metrics(self, results):
        if not results.pose_world_landmarks:
            return None, 0.0
            
        p_lm = results.pose_world_landmarks.landmark
        sh_vis = p_lm[self.mp_holistic.PoseLandmark.RIGHT_SHOULDER].visibility
        el_vis = p_lm[self.mp_holistic.PoseLandmark.RIGHT_ELBOW].visibility
        wr_vis = p_lm[self.mp_holistic.PoseLandmark.RIGHT_WRIST].visibility
        avg_visibility = (sh_vis + el_vis + wr_vis) / 3.0

        if el_vis < 0.65:
            return {"sh_abd": 0.0, "sh_flex": 0.0, "el_flex": 0.0, "fore_rot": 0.0, "wr_flex": 0.0}, 0.6

        shldr   = np.array([p_lm[self.mp_holistic.PoseLandmark.RIGHT_SHOULDER].x, p_lm[self.mp_holistic.PoseLandmark.RIGHT_SHOULDER].y, p_lm[self.mp_holistic.PoseLandmark.RIGHT_SHOULDER].z])
        elbw    = np.array([p_lm[self.mp_holistic.PoseLandmark.RIGHT_ELBOW].x,  p_lm[self.mp_holistic.PoseLandmark.RIGHT_ELBOW].y,  p_lm[self.mp_holistic.PoseLandmark.RIGHT_ELBOW].z])
        wrst    = np.array([p_lm[self.mp_holistic.PoseLandmark.RIGHT_WRIST].x,  p_lm[self.mp_holistic.PoseLandmark.RIGHT_WRIST].y,  p_lm[self.mp_holistic.PoseLandmark.RIGHT_WRIST].z])
        l_shldr = np.array([p_lm[self.mp_holistic.PoseLandmark.LEFT_SHOULDER].x, p_lm[self.mp_holistic.PoseLandmark.LEFT_SHOULDER].y, p_lm[self.mp_holistic.PoseLandmark.LEFT_SHOULDER].z])

        y_down  = np.array([0.0, 1.0, 0.0])
        x_right = shldr - l_shldr
        x_right[1] = 0.0
        if np.linalg.norm(x_right) > 1e-5:
            x_right = x_right / np.linalg.norm(x_right)
        else:
            x_right = np.array([-1.0, 0.0, 0.0])
        z_front = np.cross(x_right, y_down)

        upper_arm = elbw - shldr
        forearm   = wrst - elbw

        down_comp  = np.dot(upper_arm, y_down)
        side_comp  = np.dot(upper_arm, x_right)
        front_comp = np.dot(upper_arm, z_front)

        sh_abd  = np.degrees(np.arctan2(side_comp, down_comp))
        sh_flex = np.degrees(np.arctan2(front_comp, down_comp))
        el_flex = max(0.0, 180.0 - self.calculate_angle_3d(-upper_arm, forearm))

        fore_rot, wr_flex = 0.0, 0.0
        if results.right_hand_landmarks and wr_vis > 0.65:
            h_lm = results.right_hand_landmarks.landmark
            h_wrist  = np.array([h_lm[0].x, h_lm[0].y, h_lm[0].z])
            idx_base = np.array([h_lm[5].x, h_lm[5].y, h_lm[5].z])
            pnk_base = np.array([h_lm[17].x, h_lm[17].y, h_lm[17].z])
            
            palm_width_vec  = idx_base - pnk_base
            palm_length_vec = idx_base - h_wrist
            
            forearm_normal = np.cross(forearm, y_down)
            if np.linalg.norm(forearm_normal) > 1e-4:
                fore_rot = self.calculate_angle_3d(palm_width_vec, forearm_normal) - 90.0
            wr_flex = self.calculate_angle_3d(forearm, palm_length_vec)
            avg_visibility += 0.2

        return {"sh_abd": sh_abd, "sh_flex": sh_flex, "el_flex": el_flex, "fore_rot": fore_rot, "wr_flex": wr_flex}, avg_visibility

    def timer_callback(self):
        retA, frameA = self.camA.read() if self.camA.isOpened() else (False, None)
        retB, frameB = self.camB.read() if self.camB.isOpened() else (False, None)

        metrics_A, vis_A = None, 0.0
        metrics_B, vis_B = None, 0.0

        def draw_right_arm_and_hand(frame, res):
            # 1. Draw Right Shoulder (12) -> Right Elbow (14) -> Right Wrist (16)
            if res.pose_landmarks:
                h, w, _ = frame.shape
                lm = res.pose_landmarks.landmark
                arm_indices = [12, 14, 16]
                pts = []
                for idx in arm_indices:
                    if lm[idx].visibility > 0.5:
                        pt = (int(lm[idx].x * w), int(lm[idx].y * h))
                        pts.append(pt)
                        cv2.circle(frame, pt, 8, (0, 0, 255), -1)  # Yellow dot
                for i in range(len(pts) - 1):
                    cv2.line(frame, pts[i], pts[i + 1], (255, 255, 255), 3)  # Green arm bone

            # 2. Draw Right Palm & Fingers
            if res.right_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame, res.right_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS)

        if retA:
            resA = self.tracker_A.process(cv2.cvtColor(frameA, cv2.COLOR_BGR2RGB))
            metrics_A, vis_A = self.extract_right_side_metrics(resA)
            draw_right_arm_and_hand(frameA, resA)
            cv2.imshow('PC Webcam - Direct Right Arm Mirror', frameA)

        if retB and self.tracker_B:
            resB = self.tracker_B.process(cv2.cvtColor(frameB, cv2.COLOR_BGR2RGB))
            metrics_B, vis_B = self.extract_right_side_metrics(resB)
            draw_right_arm_and_hand(frameB, resB)
            cv2.imshow('Side Cam B', frameB)

        cv2.waitKey(1)


        if self.eeg_active and (metrics_A or metrics_B):
            m_A = metrics_A if metrics_A else {k: 0.0 for k in ['sh_abd', 'sh_flex', 'el_flex', 'fore_rot', 'wr_flex']}
            m_B = metrics_B if metrics_B else {k: 0.0 for k in ['sh_flex', 'sh_abd', 'el_flex', 'fore_rot', 'wr_flex']}
            total_vis = vis_A + vis_B
            if total_vis <= 0:
                return

            deg = {
                k: (m_A[k] * vis_A + m_B[k] * vis_B) / total_vis
                for k in ['sh_abd', 'sh_flex', 'el_flex', 'fore_rot', 'wr_flex']
            }

            urdf_abd  = -1.45 + np.radians(deg['sh_abd'])
            urdf_flex = -np.radians(deg['sh_flex'])
            urdf_el   = np.radians(deg['el_flex'])
            urdf_fore = -np.radians(deg['fore_rot'])
            urdf_wr   = np.radians(deg['wr_flex'])

            raw_rad = [urdf_abd, urdf_flex, urdf_el, urdf_fore, urdf_wr]

            for i in range(5):
                clamped = float(np.clip(raw_rad[i], self.URDF_MIN[i], self.URDF_MAX[i]))
                self.smoothed_rad[i] = self.ALPHA * clamped + (1.0 - self.ALPHA) * self.smoothed_rad[i]

            max_diff = max(abs(self.smoothed_rad[i] - self.last_published[i]) for i in range(5))
            if max_diff > self.DEADBAND:
                self.last_published = list(self.smoothed_rad)
                cmd = Float64MultiArray()
                cmd.data = [round(val, 4) for val in self.smoothed_rad]
                self.cmd_pub.publish(cmd)

    def destroy_node(self):
        self.camA.release()
        if self.camB.isOpened():
            self.camB.release()
        cv2.destroyAllWindows()
        self.tracker_A.close()
        if self.tracker_B:
            self.tracker_B.close()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = RightArmFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()


