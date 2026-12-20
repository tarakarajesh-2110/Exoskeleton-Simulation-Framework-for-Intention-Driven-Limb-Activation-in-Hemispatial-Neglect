#!/usr/bin/env python3
import argparse
import os
import sys
import numpy as np
import mne
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool

# ==============================================================================
# DEFAULT SETTINGS (Left Hand = True, All Others = False by default)
# ==============================================================================
DEFAULT_DATA_DIR = os.path.expanduser("~/ros2_ws/BCICIV_2a_gdf")
INTENT_PUB_TOPIC = "/eeg/intent"
CAMERA_SUB_TOPIC = "/camera/ready"

TARGET_CODE = "769"                       # Left Hand -> True
OTHER_CODES = ["770", "771", "772"]       # Right, Feet, Tongue -> False

SFREQ = 250                               # Dataset 2a sampling rate (Hz)
WIN_SEC = 1.0                             # 1.0s sliding window
STEP_SEC = 0.05                           # 0.05s step (20 Hz publish rate)
# ==============================================================================

CUE_NAMES = {
    "769": "LEFT HAND (769)",
    "770": "RIGHT HAND (770)",
    "771": "FEET (771)",
    "772": "TONGUE (772)",
}

def load_and_filter_raw(gdf_path):
    raw = mne.io.read_raw_gdf(
        gdf_path, eog=["EOG-left", "EOG-central", "EOG-right"], preload=True, verbose=False
    )
    raw.pick_types(eeg=True)
    raw.filter(8.0, 30.0, fir_design="firwin", verbose=False)
    return raw

def prepare_subject_data(train_gdf_path):
    """Trains balanced CSP+LDA with Left Hand (769)=True and all other classes=False."""
    print(f"[BCI] Loading {train_gdf_path} | LEFT HAND (769) = True | Others = False")
    raw = load_and_filter_raw(train_gdf_path)

    events, event_id = mne.events_from_annotations(raw, verbose=False)
    reject_id = event_id.get("1023", None)
    all_codes = [TARGET_CODE] + OTHER_CODES

    clean_events = []
    for ev in events:
        matched_code = next(
            (c for c in all_codes if c in event_id and ev[2] == event_id[c]), None
        )
        if matched_code is not None:
            is_rejected = False
            if reject_id is not None:
                is_rejected = any(
                    (e[2] == reject_id) and (0 <= (ev[0] - e[0]) <= int(2.5 * SFREQ))
                    for e in events
                )
            if not is_rejected:
                clean_events.append((ev, matched_code))

    X_train, y_train = [], []
    all_trials = []
    left_only_trials = []

    win_samples = int(WIN_SEC * SFREQ)
    step_samples = int(0.25 * SFREQ)
    data = raw.get_data()

    for ev, code_str in clean_events:
        cue_sample = ev[0]
        is_left_hand = (code_str == TARGET_CODE)
        label = 1 if is_left_hand else 0

        if (cue_sample + 4 * SFREQ) < data.shape[1]:
            trial_4s = data[:, cue_sample : cue_sample + 4 * SFREQ]
            cue_label = CUE_NAMES[code_str]
            entry = (trial_4s, cue_label, is_left_hand)
            all_trials.append(entry)
            if is_left_hand:
                left_only_trials.append(entry)

        start_imagery = cue_sample + int(0.5 * SFREQ)
        end_imagery = cue_sample + int(3.5 * SFREQ)
        for s in range(start_imagery, end_imagery - win_samples, step_samples):
            X_train.append(data[:, s : s + win_samples])
            y_train.append(label)

    # Balanced priors=[0.5, 0.5] prevents the 3 negative classes from suppressing Left Hand prob
    clf = make_pipeline(
        CSP(n_components=6, reg=None, log=True, norm_trace=False),
        LinearDiscriminantAnalysis(priors=[0.5, 0.5]),
    )
    clf.fit(np.array(X_train), np.array(y_train))

    print(
        f"[BCI] Ready! {len(all_trials)} total clean trials | "
        f"{len(left_only_trials)} LEFT HAND (769) trials."
    )
    return clf, all_trials, left_only_trials

class EEGIntentNode(Node):
    def __init__(self, clf, trials_pool, subject_id, thresh=0.55, left_only=False):
        super().__init__("eeg_intent_node")
        self.clf = clf
        self.trials_pool = trials_pool
        self.subject_id = subject_id
        self.thresh = thresh

        self.trial_idx = 0
        self.is_replaying = False
        self.current_trial = None
        self.current_cue_name = ""
        self.sample_cursor = 0
        self.win_samples = int(WIN_SEC * SFREQ)
        self.step_samples = int(STEP_SEC * SFREQ)

        self.intent_pub = self.create_publisher(Bool, INTENT_PUB_TOPIC, 10)
        self.camera_sub = self.create_subscription(
            Bool, CAMERA_SUB_TOPIC, self.camera_callback, 10
        )

        self.timer = self.create_timer(STEP_SEC, self.timer_callback)
        mode_str = "LEFT HAND ONLY LOOP (769)" if left_only else "ALL 4 CLASSES STREAM"
        self.get_logger().info(
            f"Streaming Subject {self.subject_id} | Mode: {mode_str} | Threshold: {self.thresh:.2f}"
        )

    def start_next_trial(self):
        if self.is_replaying or len(self.trials_pool) == 0:
            return
        trial_data, cue_name, is_left = self.trials_pool[self.trial_idx]
        self.current_trial = trial_data
        self.current_cue_name = cue_name
        self.sample_cursor = 0
        self.is_replaying = True

        status = "TARGET: TRUE" if is_left else "OTHER CLASS: FALSE"
        self.get_logger().info(
            f"\n--------------------------------------------------------------------\n"
            f" SUBJECT {self.subject_id} | TRIAL #{self.trial_idx + 1}/{len(self.trials_pool)} | THRESHOLD: {self.thresh:.2f}\n"
            f" RUNNING CLASS CUE : {cue_name}  -->  [{status}]\n"
            f"--------------------------------------------------------------------"
        )
        self.trial_idx = (self.trial_idx + 1) % len(self.trials_pool)

    def camera_callback(self, msg: Bool):
        pass

    def timer_callback(self):
        if not self.is_replaying:
            self.start_next_trial()

        msg = Bool()
        if self.is_replaying and self.current_trial is not None:
            end_idx = self.sample_cursor + self.win_samples
            if end_idx <= self.current_trial.shape[1]:
                window = self.current_trial[np.newaxis, :, self.sample_cursor : end_idx]
                prob_left = self.clf.predict_proba(window)[0][1]
                pred = bool(prob_left >= self.thresh)
                msg.data = pred

                if self.sample_cursor % int(0.5 * SFREQ) == 0:
                    t_sec = self.sample_cursor / SFREQ
                    self.get_logger().info(
                        f"  [t={t_sec:.1f}s] Cue: {self.current_cue_name:<17} | "
                        f"LeftProb={prob_left:.2f} (Thresh={self.thresh:.2f}) | Published={pred}"
                    )
                self.sample_cursor += self.step_samples
            else:
                self.is_replaying = False
                msg.data = False
        else:
            msg.data = False

        self.intent_pub.publish(msg)

def main():
    parser = argparse.ArgumentParser(description="BCI IV 2a Left-Hand Intent Streamer")
    parser.add_argument("--subject", default="A01", help="Subject ID: A01 to A09")
    parser.add_argument("--thresh", type=float, default=0.55, help="Confidence threshold (0.5 - 0.95)")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Path to .gdf folder")
    parser.add_argument(
        "--left-only", action="store_true",
        help="Loop ONLY the LEFT HAND (769) trials back-to-back"
    )
    args = parser.parse_args()

    train_gdf = os.path.join(args.data_dir, f"{args.subject}T.gdf")
    if not os.path.exists(train_gdf):
        print(f"ERROR: File not found: {train_gdf}")
        sys.exit(1)

    clf, all_trials, left_only_trials = prepare_subject_data(train_gdf)
    trials_pool = left_only_trials if args.left_only else all_trials

    rclpy.init()
    node = EEGIntentNode(clf, trials_pool, args.subject, thresh=args.thresh, left_only=args.left_only)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()

