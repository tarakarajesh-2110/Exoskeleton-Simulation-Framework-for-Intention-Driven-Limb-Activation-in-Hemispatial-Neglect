#!/usr/bin/env python3
"""
inactivity_cue.py - stand-alone inactivity cue for the upper-limb exoskeleton (ROS 2 / Gazebo)

Runs next to cam2.py (MediaPipe arm tracking) and intent2.py (BCI IV 2a EEG intent).
It is OFF at start-up; switch it on/off from another terminal:

    ros2 topic pub --once /inactivity_cue/enable std_msgs/msg/Bool "{data: true}"
    ros2 topic pub --once /inactivity_cue/enable std_msgs/msg/Bool "{data: false}"
  or
    ros2 param set /inactivity_cue enabled true

Behaviour (cue -> pause -> cue, like a limb activation device):
    WAIT   After enabling, and after every cue, the node waits `wait_s` (15 s).
           A cue is then started if, for those 15 s,
             * no camera command arrived (= the arm did not move), or
             * the EEG intent stayed False / no intent messages arrived.
           (cam2.py only publishes when intent is True AND the arm moved, so every
            camera command on the controller topic counts as activity.)
    CUE    The exo holds its last pose and moves the elbow slowly up and down by
           +/- `jitter_amplitude_deg` (3 deg, 4 s period) for `cue_duration_s` (6 s).
           The amplitude ramps in and out over `ramp_s` (1 s), so there is no jerk.
    STOP   The cue ends by itself after `cue_duration_s`, and the 15 s wait starts again.
           It ends earlier if the patient moves (camera takes over at once), if the
           intent comes back True (smooth ramp-out), or if the cue is disabled.

Own commands carry the label "inactivity_cue" in msg.layout, so the node can tell
them apart from cam2.py's commands on the same topic.

Topics
    sub  /eeg/intent                          std_msgs/Bool
    sub  /exo_gravity_pd_controller/commands  std_msgs/Float64MultiArray (cam2.py commands)
    sub  /inactivity_cue/enable               std_msgs/Bool
    pub  /exo_gravity_pd_controller/commands  std_msgs/Float64MultiArray (5 joints, rad)
    pub  /inactivity_cue/active               std_msgs/Bool   (True while the cue moves the exo)
    pub  /inactivity_cue/state                std_msgs/String (state + reason, for logging)
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

JOINTS = ['abduction_adduction', 'flexion_extension', 'el_flexion_extension', 'forearm', 'wrist']
URDF_MIN = [-1.49, -0.85, -0.10, -1.20, -0.47]
URDF_MAX = [0.42, 0.45, 1.52, 0.01, 1.27]
HOME = [-1.45, 0.0, 0.0, 0.0, 0.0]          # same start pose as cam2.py
CUE_LABEL = 'inactivity_cue'

OFF, WATCH, CUE, RAMP_OUT = 'OFF', 'WATCHING', 'CUE', 'RAMP_OUT'


@dataclass
class CueConfig:
    wait_s: float = 15.0                    # inactivity / intent-off time before a cue
    cue_duration_s: float = 6.0             # motion stops by itself after this (0 = until activity)
    jitter_amplitude_deg: float = 3.0
    jitter_period_s: float = 4.0
    jitter_joints: List[int] = field(default_factory=lambda: [2])   # 2 = el_flexion_extension
    ramp_s: float = 1.0
    lower: List[float] = field(default_factory=lambda: list(URDF_MIN))
    upper: List[float] = field(default_factory=lambda: list(URDF_MAX))
    home: List[float] = field(default_factory=lambda: list(HOME))


class CueLogic:
    """ROS-free state machine (times in s, angles in rad)."""

    def __init__(self, cfg: CueConfig, enabled: bool = False, t0: float = 0.0):
        self.cfg = cfg
        self.enabled = enabled
        self.state = WATCH if enabled else OFF
        self.reason = 'enabled' if enabled else 'disabled'
        self.pose = list(cfg.home)            # last known exo command
        self.last_activity = t0               # last camera command or intent rising edge
        self.watch_start = t0                 # start of the current 15 s wait
        self.intent: Optional[bool] = None
        self.intent_t = -math.inf
        self.intent_false_since: Optional[float] = t0
        self.cue_t = self.ramp_t = 0.0
        self.ramp_from = 0.0
        self.center = list(cfg.home)
        self.cause = ''
        self.amp = math.radians(cfg.jitter_amplitude_deg)

    # ---------- inputs ----------
    def set_enabled(self, t: float, on: bool) -> None:
        if on and not self.enabled:
            self.enabled, self.state, self.reason = True, WATCH, 'enabled - waiting 15 s'
            self.last_activity = self.watch_start = t
        elif not on and self.enabled:
            self.enabled = False
            if self.state == CUE:
                self._start_ramp_out(t, 'disabled')
            elif self.state != RAMP_OUT:
                self.state, self.reason = OFF, 'disabled'

    def on_camera_command(self, t: float, pose: List[float]) -> None:
        """A command from cam2.py = the patient moved with intent ON."""
        self.pose = list(pose)
        self.last_activity = self.watch_start = t
        if self.state in (CUE, RAMP_OUT):                 # patient takes over at once
            self.state = WATCH if self.enabled else OFF
            self.reason = 'patient moved - camera control'

    def on_intent(self, t: float, value: bool) -> None:
        rising = value and self.intent is not True
        self.intent, self.intent_t = bool(value), t
        if value:
            self.intent_false_since = None
            if rising:
                self.last_activity = t                   # new intent: fresh 15 s window
                if self.state == CUE and self.cause == 'intent':
                    self._start_ramp_out(t, 'eeg intent back')
        elif self.intent_false_since is None:
            self.intent_false_since = t

    # ---------- helpers ----------
    def _cue_reason(self, t: float) -> Optional[Tuple[str, str]]:
        w = self.cfg.wait_s
        if t - self.watch_start < w:
            return None                                  # always wait the full 15 s
        if t - self.intent_t >= w:
            return 'intent', f'no /eeg/intent messages for {w:.0f} s'
        if self.intent_false_since is not None and t - self.intent_false_since >= w:
            return 'intent', f'eeg intent false for {w:.0f} s'
        if t - self.last_activity >= w:
            return 'inactivity', f'no movement for {w:.0f} s'
        return None

    def _start_cue(self, t: float, cause: str, reason: str) -> None:
        self.state, self.cause, self.reason, self.cue_t = CUE, cause, reason, t
        self.center = list(self.pose)
        for j in self.cfg.jitter_joints:                 # keep the full +/- amplitude inside the limits
            self.center[j] = min(max(self.center[j], self.cfg.lower[j] + self.amp), self.cfg.upper[j] - self.amp)

    def _offset(self, t: float) -> float:
        dt = t - self.cue_t
        ramp = min(1.0, dt / self.cfg.ramp_s) if self.cfg.ramp_s > 0 else 1.0
        return ramp * self.amp * math.sin(2 * math.pi * dt / self.cfg.jitter_period_s)

    def _start_ramp_out(self, t: float, reason: str) -> None:
        self.ramp_from = self._offset(t)
        self.state, self.reason, self.ramp_t = RAMP_OUT, reason, t

    # ---------- main ----------
    def step(self, t: float) -> Tuple[Optional[List[float]], str, str]:
        """Returns (command in rad or None = do not publish, state, reason)."""
        if self.state == WATCH:
            r = self._cue_reason(t)
            if r:
                self._start_cue(t, *r)

        off = 0.0
        if self.state == CUE:
            if self.cfg.cue_duration_s > 0 and t - self.cue_t >= self.cfg.cue_duration_s:
                self._start_ramp_out(t, f'cue finished after {self.cfg.cue_duration_s:.0f} s - waiting 15 s')
            else:
                off = self._offset(t)
        if self.state == RAMP_OUT:
            w = min(1.0, (t - self.ramp_t) / self.cfg.ramp_s) if self.cfg.ramp_s > 0 else 1.0
            off = (1 - w) * self.ramp_from
            if w >= 1.0:
                self.pose = list(self.center)
                self.state = WATCH if self.enabled else OFF
                self.last_activity = self.watch_start = t   # 15 s pause before the next cue
                return list(self.center), self.state, self.reason
        if self.state not in (CUE, RAMP_OUT):
            return None, self.state, self.reason

        cmd = list(self.center)
        for j in self.cfg.jitter_joints:
            cmd[j] = min(max(self.center[j] + off, self.cfg.lower[j]), self.cfg.upper[j])
        self.pose = cmd
        return cmd, self.state, self.reason


# ================================ ROS 2 node ================================
def main(args=None):
    import rclpy
    from rclpy.node import Node
    from rcl_interfaces.msg import SetParametersResult
    from std_msgs.msg import Bool, Float64MultiArray, MultiArrayDimension, String

    class InactivityCueNode(Node):
        def __init__(self):
            super().__init__('inactivity_cue')
            d = CueConfig()
            p = lambda n, v: self.declare_parameter(n, v).value
            enabled = p('enabled', False)
            cfg = CueConfig(
                wait_s=p('wait_s', d.wait_s),
                cue_duration_s=p('cue_duration_s', d.cue_duration_s),
                jitter_amplitude_deg=p('jitter_amplitude_deg', d.jitter_amplitude_deg),
                jitter_period_s=p('jitter_period_s', d.jitter_period_s),
                jitter_joints=list(p('jitter_joints', d.jitter_joints)),
                ramp_s=p('ramp_s', d.ramp_s))
            cmd_topic = p('command_topic', '/exo_gravity_pd_controller/commands')
            rate = p('rate_hz', 30.0)

            self.logic = CueLogic(cfg, enabled=enabled, t0=self.now())
            self.pub = self.create_publisher(Float64MultiArray, cmd_topic, 10)
            self.pub_active = self.create_publisher(Bool, '/inactivity_cue/active', 10)
            self.pub_state = self.create_publisher(String, '/inactivity_cue/state', 10)
            self.create_subscription(Float64MultiArray, cmd_topic, self.on_command, 10)
            self.create_subscription(Bool, p('intent_topic', '/eeg/intent'), self.on_intent, 10)
            self.create_subscription(Bool, '/inactivity_cue/enable', self.on_enable, 10)
            self.add_on_set_parameters_callback(self.on_params)
            self.create_timer(1.0 / rate, self.on_timer)
            self.last_state = None
            names = ', '.join(JOINTS[j] for j in cfg.jitter_joints)
            self.get_logger().info(
                f'Inactivity cue ready ({"ENABLED" if enabled else "DISABLED"}): wait {cfg.wait_s:.0f} s -> '
                f'+/-{cfg.jitter_amplitude_deg:.1f} deg on {names} for {cfg.cue_duration_s:.0f} s. '
                'Enable: ros2 topic pub --once /inactivity_cue/enable std_msgs/msg/Bool "{data: true}"')

        def now(self) -> float:
            return self.get_clock().now().nanoseconds * 1e-9

        def on_command(self, msg):
            if msg.layout.dim and msg.layout.dim[0].label == CUE_LABEL:
                return                                    # our own command echoed back
            if len(msg.data) == len(JOINTS):
                self.logic.on_camera_command(self.now(), list(msg.data))

        def on_intent(self, msg):
            self.logic.on_intent(self.now(), msg.data)

        def on_enable(self, msg):
            self.logic.set_enabled(self.now(), msg.data)
            self.get_logger().info(f'Inactivity cue {"ENABLED" if msg.data else "DISABLED"}')

        def on_params(self, params):
            for prm in params:
                if prm.name == 'enabled':
                    self.logic.set_enabled(self.now(), bool(prm.value))
                    self.get_logger().info(f'Inactivity cue {"ENABLED" if prm.value else "DISABLED"}')
            return SetParametersResult(successful=True)

        def on_timer(self):
            cmd, state, reason = self.logic.step(self.now())
            if state != self.last_state:
                self.get_logger().info(f'[{state}] {reason}')
                self.last_state = state
            self.pub_active.publish(Bool(data=state in (CUE, RAMP_OUT)))
            self.pub_state.publish(String(data=f'{state}: {reason}'))
            if cmd is not None:
                m = Float64MultiArray()
                m.layout.dim = [MultiArrayDimension(label=CUE_LABEL, size=len(cmd), stride=len(cmd))]
                m.data = [round(v, 4) for v in cmd]
                self.pub.publish(m)

    rclpy.init(args=args)
    node = InactivityCueNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
