# # Copyright (c) 2025-2026, Junjie Zhu.
# #
# # Licensed under the Apache License, Version 2.0 (the "License");
# # you may not use this file except in compliance with the License.
# # You may obtain a copy of the License at
# #
# #     http://www.apache.org/licenses/LICENSE-2.0
# #
# # Unless required by applicable law or agreed to in writing, software
# # distributed under the License is distributed on an "AS IS" BASIS,
# # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# # See the License for the specific language governing permissions and
# # limitations under the License.

# """
# XboxController — Xbox-gamepad teleoperation controller.
# Same interface as KeyboardController: controls a legged robot (velocity
# commands) and an arm (end-effector pose commands) from one device.

# Dependencies:
#     pip install pygame scipy

# Note on axis/button indices:
#     SDL (which pygame uses) does NOT guarantee the same axis/button numbering
#     across OSes and drivers. The numbers below are typical for a wired/XInput
#     Xbox controller, but if something feels backwards or inert on your
#     machine, run:

#         python xbox_controller.py --calibrate

#     and watch which index changes as you move each stick/trigger/button,
#     then edit the ControllerMapping block below.
# """

# import math
# import os
# import sys
# import time
# import threading
# from dataclasses import dataclass, field
# from typing import List, Optional

# # pygame needs a video backend to pump events even though we never open a
# # window; "dummy" lets this run headless (e.g. over SSH, in a container).
# os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

# import pygame  # noqa: E402
# from scipy.spatial.transform import Rotation  # noqa: E402


# # ---------------------------------------------------------------------------
# # Configuration dataclasses (identical to KeyboardController)
# # ---------------------------------------------------------------------------

# @dataclass
# class LegConfig:
#     """Leg velocity limits."""
#     vel_x_max: float = 1.0    # forward/backward  (m/s)
#     vel_y_max: float = 1.0    # left/right       (m/s)
#     vel_yaw_max: float = 1.0  # rotation         (rad/s)
#     accel: float = 0.5        # velocity increment slope (units/s)


# @dataclass
# class ArmConfig:
#     """Arm end-effector position limits."""
#     x_range: List[float] = field(default_factory=lambda: [0.4, 0.8])
#     y_range: List[float] = field(default_factory=lambda: [-0.35, 0.35])
#     z_range: List[float] = field(default_factory=lambda: [0.05, 1.0])
#     mount_z_offset: float = 0.45  # end-effector mount point Z offset from base
#     accel: float = 0.5            # position increment slope (m/s)


# @dataclass
# class RPYConfig:
#     """End-effector orientation (Euler angle) limits, in degrees."""
#     roll_range: List[float] = field(default_factory=lambda: [-30.0, 30.0])
#     pitch_range: List[float] = field(default_factory=lambda: [-45.0, 45.0])
#     yaw_range: List[float] = field(default_factory=lambda: [0.0, 0.0])
#     step: float = 5.0  # increment/decrement per press-and-release (°)


# # ---------------------------------------------------------------------------
# # Controller mapping — EDIT THESE if --calibrate shows different indices
# # ---------------------------------------------------------------------------

# @dataclass
# class ControllerMapping:
#     # Axes
#     axis_left_x:  int = 0
#     axis_left_y:  int = 1
#     axis_right_x: int = 3   # now drives Go2 yaw (left stick handles vx/vy)
#     axis_right_y: int = 4   # unused
#     axis_lt:      int = 2   # unused (free for future use)
#     axis_rt:      int = 5   # unused (free for future use)

#     # Buttons (standard XInput layout via SDL on most platforms)
#     btn_a:      int = 0
#     btn_b:      int = 1
#     btn_x:      int = 2
#     btn_y:      int = 3
#     btn_lb:     int = 4
#     btn_rb:     int = 5
#     btn_back:   int = 6
#     btn_start:  int = 7
#     btn_l3:     int = 8   # left-stick click — index varies more by platform,
#     btn_r3:     int = 9   # right-stick click — verify with --calibrate

#     # Behavior tuning
#     stick_deadzone: float = 0.15
#     trigger_threshold: float = 0.4  # unused now; kept for future trigger use


# HELP_TEXT = """
# ══════════════════════════════════
#   Xbox Controller Teleoperation
# ══════════════════════════════════
#   [Leg]
#     Left Stick       Forward/Back, Strafe L/R
#     Right Stick X    Turn Left / Turn Right

#   [Arm End-Effector Position]
#     Y / A            Arm Forward / Backward
#     D-Pad L/R        Arm Left / Right
#     D-Pad Up/Down    Arm Up (Z+) / Down (Z-)

#   [End-Effector Orientation]
#     X / B            Roll-  / Roll+
#     LB / RB          Pitch- / Pitch+
#     L3 / R3          Yaw-   / Yaw+  (stick clicks)

#   [Other]
#     Start            Stop all motion
#     Back             Exit
# ══════════════════════════════════
# """


# # ---------------------------------------------------------------------------
# # Terminal display (reused as-is)
# # ---------------------------------------------------------------------------

# def print_state(velocity: List[float], pos: List[float],
#                 rpy_deg: List[float]) -> None:
#     """Clear screen and print status panel."""
#     vx, vy, vyaw = velocity
#     x, y, z = pos[0], pos[1], pos[2]
#     roll, pitch, yaw = rpy_deg

#     lines = [
#         "┌─────────── Command ───────────┐",
#         f"│ vel : {vx:+.3f}  {vy:+.3f}  {vyaw:+.3f}     │",
#         f"│ pos : {x:.3f}  {y:+.3f}  {z:.3f}     │",
#         f"│ rpy : {roll:+.1f}°  {pitch:+.1f}°  {yaw:+.1f}°     │",
#         "└───────────────────────────────┘",
#     ]

#     sys.stdout.write("\033[2J\033[H")
#     sys.stdout.write("\n".join(lines) + "\n")
#     sys.stdout.flush()


# # ---------------------------------------------------------------------------
# # Main controller
# # ---------------------------------------------------------------------------

# class XboxController:
#     """
#     Xbox-gamepad teleoperation controller.

#     Call get_command() each frame to retrieve the latest command dict:
#         {
#             "velocity": [vx, vy, vyaw],              # leg velocities
#             "pos":      [x, y, z, qw, qx, qy, qz],  # arm end-effector pose
#         }

#     Unlike KeyboardController (which uses an event-driven listener),
#     the joystick is polled once per get_command() call — call it at your
#     control loop's rate (e.g. 50-200 Hz).

#     Optional: call start_display(fps) to launch a background thread that
#     continuously refreshes the terminal status panel.
#     """

#     def __init__(
#         self,
#         leg_cfg: LegConfig = LegConfig(),
#         arm_cfg: ArmConfig = ArmConfig(),
#         rpy_cfg: RPYConfig = RPYConfig(),
#         mapping: ControllerMapping = ControllerMapping(),
#         joystick_index: int = 0,
#     ):
#         self.leg_cfg = leg_cfg
#         self.arm_cfg = arm_cfg
#         self.rpy_cfg = rpy_cfg
#         self.map     = mapping

#         # State variables
#         self._velocity: List[float] = [0.0, 0.0, 0.0]
#         self._pos:      List[float] = [0.5, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]
#         self._rpy_deg:  List[float] = [0.0, 0.0, 0.0]

#         # Discrete "one step per press" tracking, same pattern as
#         # KeyboardController's _discrete_consumed but keyed by our own tags
#         # since there's no natural "char" for a d-pad direction or button.
#         self._discrete_consumed: set = set()

#         self._lock = threading.Lock()
#         self._last_time: float = time.time()
#         self.running: bool = True

#         self._display_thread: Optional[threading.Thread] = None

#         self._init_joystick(joystick_index)
#         print(HELP_TEXT)

#     # ------------------------------------------------------------------
#     # Public interface
#     # ------------------------------------------------------------------

#     def get_command(self) -> dict:
#         """Called each frame in the main loop; polls the gamepad and returns
#         the latest command."""
#         self._update()
#         with self._lock:
#             return {
#                 "velocity": self._velocity.copy(),
#                 "pos":      self._pos.copy(),
#             }

#     def start_display(self, fps: float = 10.0) -> None:
#         """Start a background thread that refreshes the terminal status
#         panel at the given fps. Call close() to stop."""
#         if self._display_thread is not None:
#             return
#         self._display_thread = threading.Thread(
#             target=self._display_loop, args=(fps,), daemon=True
#         )
#         self._display_thread.start()

#     def stop_motion(self) -> None:
#         """Reset all motion state to initial values."""
#         with self._lock:
#             self._velocity = [0.0, 0.0, 0.0]
#             self._pos      = [0.5, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]
#             self._rpy_deg  = [0.0, 0.0, 0.0]

#     def close(self) -> None:
#         """Release joystick resources."""
#         self.running = False
#         try:
#             if self._joystick is not None:
#                 self._joystick.quit()
#             pygame.joystick.quit()
#             pygame.quit()
#         except Exception:
#             pass

#     # ------------------------------------------------------------------
#     # Internal implementation
#     # ------------------------------------------------------------------

#     def _init_joystick(self, index: int) -> None:
#         pygame.init()
#         pygame.joystick.init()
#         count = pygame.joystick.get_count()
#         if count == 0:
#             print("[XboxController] No joystick detected. Plug in / pair "
#                   "your controller and restart.")
#             self._joystick = None
#             return
#         self._joystick = pygame.joystick.Joystick(index)
#         self._joystick.init()
#         print(f"[XboxController] Connected: {self._joystick.get_name()}")

#     def _deadzone(self, v: float) -> float:
#         return 0.0 if abs(v) < self.map.stick_deadzone else v

#     def _safe_axis(self, idx: int) -> float:
#         try:
#             return self._joystick.get_axis(idx)
#         except Exception:
#             return 0.0

#     def _safe_button(self, idx: int) -> bool:
#         try:
#             return bool(self._joystick.get_button(idx))
#         except Exception:
#             return False

#     def _safe_hat(self) -> tuple:
#         try:
#             return self._joystick.get_hat(0)  # (x, y): x in {-1,0,1}, y in {-1,0,1}
#         except Exception:
#             return (0, 0)

#     # ---- Main update ---------------------------------------------------

#     def _update(self) -> None:
#         now = time.time()
#         dt  = now - self._last_time
#         self._last_time = now

#         pygame.event.pump()  # required for pygame to refresh joystick state

#         if self._joystick is None:
#             return

#         self._update_leg(dt)
#         self._update_arm_pos(dt)
#         self._update_discrete()
#         self._update_arm_quat()

#     # ---- Continuous updates --------------------------------------------

#     def _update_leg(self, dt: float) -> None:
#         m = self.leg_cfg
#         inc = m.accel * dt

#         lx = self._deadzone(self._safe_axis(self.map.axis_left_x))
#         ly = self._deadzone(self._safe_axis(self.map.axis_left_y))
#         rx = self._deadzone(self._safe_axis(self.map.axis_right_x))

#         with self._lock:
#             vx, vy, vyaw = self._velocity

#         # Stick pushed forward (up) is typically negative on the Y axis.
#         target_vx = -ly * m.vel_x_max
#         target_vy = -lx * m.vel_y_max
#         target_vyaw = -rx * m.vel_yaw_max  # push right stick right -> turn right
#         vx = self._approach(vx, target_vx, inc)
#         vy = self._approach(vy, target_vy, inc)
#         vyaw = self._approach(vyaw, target_vyaw, inc, -m.vel_yaw_max, m.vel_yaw_max)

#         with self._lock:
#             self._velocity = [vx, vy, vyaw]

#     def _update_arm_pos(self, dt: float) -> None:
#         a = self.arm_cfg
#         inc = a.accel * dt

#         hat_x, hat_y = self._safe_hat()
#         y_pressed = self._safe_button(self.map.btn_y)   # arm forward
#         a_pressed = self._safe_button(self.map.btn_a)   # arm backward

#         with self._lock:
#             x, y, z = self._pos[0], self._pos[1], self._pos[2]

#         # Y/A -> arm forward/backward; D-pad left/right -> arm left/right;
#         # D-pad up/down -> arm up/down (Z)
#         x = self._ramp(x, y_pressed, a_pressed, inc, a.x_range[1], a.x_range[0])
#         y = self._ramp(y, hat_x < 0, hat_x > 0, inc, a.y_range[1], a.y_range[0])
#         z = self._ramp(z, hat_y > 0, hat_y < 0, inc, a.z_range[1], a.z_range[0])

#         with self._lock:
#             self._pos[0], self._pos[1], self._pos[2] = x, y, z

#     # ---- Discrete step updates -----------------------------------------

#     def _update_discrete(self) -> None:
#         """Each press triggers exactly one step; must release before it can
#         trigger again — same pattern as KeyboardController._update_discrete."""
#         x_pressed     = self._safe_button(self.map.btn_x)      # roll-
#         b_pressed     = self._safe_button(self.map.btn_b)      # roll+
#         lb_pressed    = self._safe_button(self.map.btn_lb)     # pitch-
#         rb_pressed    = self._safe_button(self.map.btn_rb)     # pitch+
#         l3_pressed    = self._safe_button(self.map.btn_l3)     # yaw-
#         r3_pressed    = self._safe_button(self.map.btn_r3)     # yaw+
#         start_pressed = self._safe_button(self.map.btn_start)  # stop
#         back_pressed  = self._safe_button(self.map.btn_back)   # exit

#         with self._lock:
#             r_deg, p_deg, y_deg = self._rpy_deg[:]
#             consumed = set(self._discrete_consumed)

#         rc = pc = yc = self.rpy_cfg
#         step = self.rpy_cfg.step

#         pressed_now = {
#             "roll_neg":  x_pressed,
#             "roll_pos":  b_pressed,
#             "pitch_neg": lb_pressed,
#             "pitch_pos": rb_pressed,
#             "yaw_neg":   l3_pressed,
#             "yaw_pos":   r3_pressed,
#             "stop":      start_pressed,
#             "exit":      back_pressed,
#         }

#         actions = {
#             "roll_neg":  lambda: self._set_rpy(roll=max(rc.roll_range[0], r_deg - step)),
#             "roll_pos":  lambda: self._set_rpy(roll=min(rc.roll_range[1], r_deg + step)),
#             "pitch_neg": lambda: self._set_rpy(pitch=max(pc.pitch_range[0], p_deg - step)),
#             "pitch_pos": lambda: self._set_rpy(pitch=min(pc.pitch_range[1], p_deg + step)),
#             "yaw_neg":   lambda: self._set_rpy(yaw=max(yc.yaw_range[0], y_deg - step)),
#             "yaw_pos":   lambda: self._set_rpy(yaw=min(yc.yaw_range[1], y_deg + step)),
#             "stop":      self.stop_motion,
#             "exit":      lambda: setattr(self, "running", False),
#         }

#         newly_consumed = set()
#         for tag, is_down in pressed_now.items():
#             if is_down and tag not in consumed:
#                 actions[tag]()
#                 newly_consumed.add(tag)
#             elif not is_down and tag in consumed:
#                 pass  # will be cleared below
#         # Recompute consumed: keep only tags still held down
#         with self._lock:
#             self._discrete_consumed = {t for t, down in pressed_now.items() if down}
#             # ensure a just-triggered tag counts as consumed even if the
#             # dict above already reflects "down" (it does, so this is a no-op
#             # safeguard for clarity)
#             self._discrete_consumed |= newly_consumed

#     # ---- Quaternion computation (identical to KeyboardController) ------

#     def _update_arm_quat(self) -> None:
#         with self._lock:
#             r_deg, p_deg, y_deg = self._rpy_deg[:]
#             x, y_pos, z = self._pos[0], self._pos[1], self._pos[2]

#         r = math.radians(r_deg)
#         p = math.radians(p_deg)
#         y = math.radians(y_deg)

#         dz      = z - self.arm_cfg.mount_z_offset
#         dist_xy = math.hypot(x, y_pos)
#         p -= math.atan2(dz, dist_xy)
#         y += math.atan2(y_pos, x)

#         xyzw = Rotation.from_euler("xyz", [r, p, y]).as_quat()
#         qw, qx, qy, qz = xyzw[3], xyzw[0], xyzw[1], xyzw[2]

#         with self._lock:
#             self._pos[3:] = [qw, qx, qy, qz]

#     # ---- Display thread ------------------------------------------------

#     def _display_loop(self, fps: float) -> None:
#         interval = 1.0 / max(fps, 1.0)
#         while self.running:
#             with self._lock:
#                 vel     = self._velocity[:]
#                 pos     = self._pos[:]
#                 rpy_deg = self._rpy_deg[:]
#             print_state(vel, pos, rpy_deg)
#             time.sleep(interval)

#     # ---- Utility methods ----------------------------------------------

#     @staticmethod
#     def _ramp(val: float, pos_key: bool, neg_key: bool,
#               inc: float, upper: float, lower: float = None) -> float:
#         """Bidirectional ramp with upper/lower bounds (same as
#         KeyboardController._ramp)."""
#         if lower is None:
#             lower = -upper
#         if pos_key and not neg_key:
#             return min(upper, val + inc)
#         if neg_key and not pos_key:
#             return max(lower, val - inc)
#         return val

#     @staticmethod
#     def _approach(val: float, target: float, inc: float,
#                   lower: float = None, upper: float = None) -> float:
#         """Move val toward target by at most inc per call (rate-limited
#         proportional control for analog sticks)."""
#         if target > val:
#             val = min(target, val + inc)
#         elif target < val:
#             val = max(target, val - inc)
#         if lower is not None:
#             val = max(lower, val)
#         if upper is not None:
#             val = min(upper, val)
#         return val

#     @staticmethod
#     def _axis_to_range(axis_val: float, rng: List[float]) -> float:
#         """Map a [-1, 1] stick axis to the midpoint-centered target within
#         rng, scaled by the half-width of rng."""
#         mid = (rng[0] + rng[1]) / 2.0
#         half = (rng[1] - rng[0]) / 2.0
#         return mid + axis_val * half

#     def _set_rpy(self, roll: float = None, pitch: float = None, yaw: float = None) -> None:
#         with self._lock:
#             if roll  is not None: self._rpy_deg[0] = roll
#             if pitch is not None: self._rpy_deg[1] = pitch
#             if yaw   is not None: self._rpy_deg[2] = yaw


# # ---------------------------------------------------------------------------
# # Calibration helper — run `python xbox_controller.py --calibrate`
# # ---------------------------------------------------------------------------

# def _calibrate() -> None:
#     pygame.init()
#     pygame.joystick.init()
#     if pygame.joystick.get_count() == 0:
#         print("No joystick detected.")
#         return
#     js = pygame.joystick.Joystick(0)
#     js.init()
#     print(f"Connected: {js.get_name()}")
#     print("Move sticks / triggers / press buttons / press d-pad.")
#     print("Watch which index changes, then edit ControllerMapping. Ctrl+C to quit.\n")
#     try:
#         while True:
#             pygame.event.pump()
#             axes = [round(js.get_axis(i), 2) for i in range(js.get_numaxes())]
#             btns = [js.get_button(i) for i in range(js.get_numbuttons())]
#             hat  = js.get_hat(0) if js.get_numhats() > 0 else (0, 0)
#             sys.stdout.write("\033[2J\033[H")
#             print(f"Axes ({len(axes)}):   {axes}")
#             print(f"Buttons ({len(btns)}): {btns}")
#             print(f"Hat/D-pad:      {hat}")
#             time.sleep(0.05)
#     except KeyboardInterrupt:
#         pass


# # ---------------------------------------------------------------------------
# # Example usage
# # ---------------------------------------------------------------------------

# if __name__ == "__main__":
#     if "--calibrate" in sys.argv:
#         _calibrate()
#         sys.exit(0)

#     controller = XboxController()
#     controller.start_display(fps=10)
#     try:
#         while controller.running:
#             cmd = controller.get_command()
#             # Send cmd["velocity"] / cmd["pos"] to your robot / arm driver here.
#             time.sleep(0.02)  # ~50 Hz control loop
#     except KeyboardInterrupt:
#         pass
#     finally:
#         controller.close()

















# Copyright (c) 2025-2026, Junjie Zhu.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
XboxController — Xbox-gamepad teleoperation controller.
Same interface as KeyboardController: controls a legged robot (velocity
commands) and an arm (end-effector pose commands) from one device.

Dependencies:
    pip install pygame scipy

Note on axis/button indices:
    SDL (which pygame uses) does NOT guarantee the same axis/button numbering
    across OSes and drivers. The numbers below are typical for a wired/XInput
    Xbox controller, but if something feels backwards or inert on your
    machine, run:

        python xbox_controller.py --calibrate

    and watch which index changes as you move each stick/trigger/button,
    then edit the ControllerMapping block below.
"""

import math
import os
import sys
import time
import threading
from dataclasses import dataclass, field
from typing import List, Optional

# pygame needs a video backend to pump events even though we never open a
# window; "dummy" lets this run headless (e.g. over SSH, in a container).
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np  # noqa: E402
import pygame  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402


# ---------------------------------------------------------------------------
# Configuration dataclasses (identical to KeyboardController)
# ---------------------------------------------------------------------------

@dataclass
class LegConfig:
    """Leg velocity limits."""
    vel_x_max: float = 1.0    # forward/backward  (m/s)
    vel_y_max: float = 0.8    # left/right       (m/s)
    vel_yaw_max: float = 0.8  # rotation         (rad/s)
    accel: float = 0.5        # velocity increment slope (units/s)


@dataclass
class ArmConfig:
    """Arm end-effector position limits."""
    x_range: List[float] = field(default_factory=lambda: [0.4, 0.8])
    y_range: List[float] = field(default_factory=lambda: [-0.35, 0.35])
    z_range: List[float] = field(default_factory=lambda: [0.05, 1.0])
    mount_z_offset: float = 0.45  # end-effector mount point Z offset from base
    accel: float = 0.5            # position increment slope (m/s)


@dataclass
class RPYConfig:
    """End-effector orientation (Euler angle) limits, in degrees."""
    roll_range: List[float] = field(default_factory=lambda: [-30.0, 30.0])
    pitch_range: List[float] = field(default_factory=lambda: [-45.0, 45.0])
    yaw_range: List[float] = field(default_factory=lambda: [0.0, 0.0])
    step: float = 5.0  # increment/decrement per press-and-release (°)


@dataclass
class GripperConfig:
    """Gripper open/close limits (normalized 0=closed .. 1=open by default)."""
    range: List[float] = field(default_factory=lambda: [0.0, 1.0])
    accel: float = 2.0  # open/close speed (units/s)


# ---------------------------------------------------------------------------
# Controller mapping — EDIT THESE if --calibrate shows different indices
# ---------------------------------------------------------------------------

@dataclass
class ControllerMapping:
    # Axes
    axis_left_x:  int = 0
    axis_left_y:  int = 1
    axis_right_x: int = 3   # now drives Go2 yaw (left stick handles vx/vy)
    axis_right_y: int = 4   # unused
    axis_lt:      int = 2   # gripper close
    axis_rt:      int = 5   # gripper open

    # Buttons (standard XInput layout via SDL on most platforms)
    btn_a:      int = 0
    btn_b:      int = 1
    btn_x:      int = 2
    btn_y:      int = 3
    btn_lb:     int = 4
    btn_rb:     int = 5
    btn_back:   int = 6
    btn_start:  int = 7
    btn_l3:     int = 8   # left-stick click — index varies more by platform,
    btn_r3:     int = 9   # right-stick click — verify with --calibrate

    # Behavior tuning
    stick_deadzone: float = 0.15
    trigger_threshold: float = 0.4  # treat LT/RT as "pressed" past this


HELP_TEXT = """
══════════════════════════════════
  Xbox Controller Teleoperation
══════════════════════════════════
  [Leg]
    Left Stick       Forward/Back, Strafe L/R
    Right Stick X    Turn Left / Turn Right

  [Arm End-Effector Position]
    Y / A            Arm Forward / Backward
    D-Pad L/R        Arm Left / Right
    D-Pad Up/Down    Arm Up (Z+) / Down (Z-)

  [End-Effector Orientation]
    X / B            Roll-  / Roll+
    LB / RB          Pitch- / Pitch+
    L3 / R3          Yaw-   / Yaw+  (stick clicks)

  [Gripper]
    RT / LT          Open / Close

  [Other]
    Start            Stop all motion
    Back             Exit
══════════════════════════════════
"""


# ---------------------------------------------------------------------------
# Terminal display (reused as-is)
# ---------------------------------------------------------------------------

def print_state(velocity: List[float], pos: List[float],
                rpy_deg: List[float]) -> None:
    """Clear screen and print status panel."""
    vx, vy, vyaw = velocity
    x, y, z = pos[0], pos[1], pos[2]
    roll, pitch, yaw = rpy_deg

    lines = [
        "┌─────────── Command ───────────┐",
        f"│ vel : {vx:+.3f}  {vy:+.3f}  {vyaw:+.3f}     │",
        f"│ pos : {x:.3f}  {y:+.3f}  {z:.3f}     │",
        f"│ rpy : {roll:+.1f}°  {pitch:+.1f}°  {yaw:+.1f}°     │",
        "└───────────────────────────────┘",
    ]

    sys.stdout.write("\033[2J\033[H")
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Main controller
# ---------------------------------------------------------------------------

class XboxController:
    """
    Xbox-gamepad teleoperation controller.

    Call get_command() each frame to retrieve the latest command dict:
        {
            "velocity": [vx, vy, vyaw],              # leg velocities
            "pos":      [x, y, z, qw, qx, qy, qz],  # arm end-effector pose
        }

    Unlike KeyboardController (which uses an event-driven listener),
    the joystick is polled once per get_command() call — call it at your
    control loop's rate (e.g. 50-200 Hz).

    Optional: call start_display(fps) to launch a background thread that
    continuously refreshes the terminal status panel.
    """

    def __init__(
        self,
        leg_cfg: LegConfig = LegConfig(),
        arm_cfg: ArmConfig = ArmConfig(),
        rpy_cfg: RPYConfig = RPYConfig(),
        gripper_cfg: GripperConfig = GripperConfig(),
        mapping: ControllerMapping = ControllerMapping(),
        joystick_index: int = 0,
        init_pos: Optional[List[float]] = None,
        init_rpy_deg: Optional[List[float]] = None,
        sideways_5dof: bool = False,
    ):
        self.leg_cfg     = leg_cfg
        self.arm_cfg     = arm_cfg
        self.rpy_cfg     = rpy_cfg
        self.gripper_cfg = gripper_cfg
        self.map         = mapping
        self.sideways_5dof = sideways_5dof

        self._init_xyz = list(init_pos) if init_pos is not None else [0.5, 0.0, 0.4]
        self._init_rpy_deg = list(init_rpy_deg) if init_rpy_deg is not None else [0.0, 0.0, 0.0]

        # State variables
        self._velocity: List[float] = [0.0, 0.0, 0.0]
        self._pos:      List[float] = [*self._init_xyz, 1.0, 0.0, 0.0, 0.0]
        self._rpy_deg:  List[float] = self._init_rpy_deg.copy()
        self._gripper:  float = gripper_cfg.range[1]  # start open

        # Discrete "one step per press" tracking, same pattern as
        # KeyboardController's _discrete_consumed but keyed by our own tags
        # since there's no natural "char" for a d-pad direction or button.
        self._discrete_consumed: set = set()

        self._lock = threading.Lock()
        self._last_time: float = time.time()
        self.running: bool = True

        self._display_thread: Optional[threading.Thread] = None

        self._update_arm_quat()
        self._init_joystick(joystick_index)
        print(HELP_TEXT)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_command(self) -> dict:
        """Called each frame in the main loop; polls the gamepad and returns
        the latest command."""
        self._update()
        with self._lock:
            return {
                "velocity": self._velocity.copy(),
                "pos":      self._pos.copy(),
                "gripper":  self._gripper,
            }

    def start_display(self, fps: float = 10.0) -> None:
        """Start a background thread that refreshes the terminal status
        panel at the given fps. Call close() to stop."""
        if self._display_thread is not None:
            return
        self._display_thread = threading.Thread(
            target=self._display_loop, args=(fps,), daemon=True
        )
        self._display_thread.start()

    def stop_motion(self) -> None:
        """Reset all motion state to initial values."""
        with self._lock:
            self._velocity = [0.0, 0.0, 0.0]
            self._pos      = [*self._init_xyz, 1.0, 0.0, 0.0, 0.0]
            self._rpy_deg  = self._init_rpy_deg.copy()
        self._update_arm_quat()

    def close(self) -> None:
        """Release joystick resources."""
        self.running = False
        try:
            if self._joystick is not None:
                self._joystick.quit()
            pygame.joystick.quit()
            pygame.quit()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Internal implementation
    # ------------------------------------------------------------------

    def _init_joystick(self, index: int) -> None:
        # Init only what we need (dummy video for event.pump + joystick);
        # pygame.init() would also bring up audio and other SDL subsystems.
        pygame.display.init()
        pygame.joystick.init()
        count = pygame.joystick.get_count()
        if count == 0:
            print("[XboxController] No joystick detected. Plug in / pair "
                  "your controller and restart.")
            self._joystick = None
            return
        self._joystick = pygame.joystick.Joystick(index)
        self._joystick.init()
        print(f"[XboxController] Connected: {self._joystick.get_name()}")

    def _deadzone(self, v: float) -> float:
        return 0.0 if abs(v) < self.map.stick_deadzone else v

    def _safe_axis(self, idx: int) -> float:
        try:
            return self._joystick.get_axis(idx)
        except Exception:
            return 0.0

    def _safe_button(self, idx: int) -> bool:
        try:
            return bool(self._joystick.get_button(idx))
        except Exception:
            return False

    def _safe_hat(self) -> tuple:
        try:
            return self._joystick.get_hat(0)  # (x, y): x in {-1,0,1}, y in {-1,0,1}
        except Exception:
            return (0, 0)

    # ---- Main update ---------------------------------------------------

    def _update(self) -> None:
        now = time.time()
        dt  = now - self._last_time
        self._last_time = now

        pygame.event.pump()  # required for pygame to refresh joystick state

        if self._joystick is None:
            return

        self._update_leg(dt)
        self._update_arm_pos(dt)
        self._update_discrete()
        self._update_arm_quat()
        self._update_gripper(dt)

    # ---- Continuous updates --------------------------------------------

    def _update_leg(self, dt: float) -> None:
        m = self.leg_cfg
        inc = m.accel * dt

        lx = self._deadzone(self._safe_axis(self.map.axis_left_x))
        ly = self._deadzone(self._safe_axis(self.map.axis_left_y))
        rx = self._deadzone(self._safe_axis(self.map.axis_right_x))

        with self._lock:
            vx, vy, vyaw = self._velocity

        # Stick pushed forward (up) is typically negative on the Y axis.
        target_vx = -ly * m.vel_x_max
        target_vy = -lx * m.vel_y_max
        target_vyaw = -rx * m.vel_yaw_max  # push right stick right -> turn right
        vx = self._approach(vx, target_vx, inc)
        vy = self._approach(vy, target_vy, inc)
        vyaw = self._approach(vyaw, target_vyaw, inc, -m.vel_yaw_max, m.vel_yaw_max)

        with self._lock:
            self._velocity = [vx, vy, vyaw]

    def _update_arm_pos(self, dt: float) -> None:
        a = self.arm_cfg
        inc = a.accel * dt

        hat_x, hat_y = self._safe_hat()
        y_pressed = self._safe_button(self.map.btn_y)   # arm forward
        a_pressed = self._safe_button(self.map.btn_a)   # arm backward

        with self._lock:
            x, y, z = self._pos[0], self._pos[1], self._pos[2]

        # When sideways_5dof is active (arm mounted facing -Y right side),
        # keep the exact intuitive button feel from the front-facing layout:
        #   Y / A         -> stretch arm outward (-Y) / pull arm inward (+Y)
        #   D-Pad L / R   -> rotate/sweep arm left (+X) / right (-X)
        #   D-Pad Up/Down -> arm up (+Z) / down (-Z)
        if self.sideways_5dof:
            x = self._ramp(x, hat_x < 0, hat_x > 0, inc, a.x_range[1], a.x_range[0])
            y = self._ramp(y, a_pressed, y_pressed, inc, a.y_range[1], a.y_range[0])
        else:
            x = self._ramp(x, y_pressed, a_pressed, inc, a.x_range[1], a.x_range[0])
            y = self._ramp(y, hat_x < 0, hat_x > 0, inc, a.y_range[1], a.y_range[0])
        z = self._ramp(z, hat_y > 0, hat_y < 0, inc, a.z_range[1], a.z_range[0])

        with self._lock:
            self._pos[0], self._pos[1], self._pos[2] = x, y, z

    # ---- Discrete step updates -----------------------------------------

    def _update_discrete(self) -> None:
        """Each press triggers exactly one step; must release before it can
        trigger again — same pattern as KeyboardController._update_discrete."""
        x_pressed     = self._safe_button(self.map.btn_x)      # roll-
        b_pressed     = self._safe_button(self.map.btn_b)      # roll+
        lb_pressed    = self._safe_button(self.map.btn_lb)     # pitch-
        rb_pressed    = self._safe_button(self.map.btn_rb)     # pitch+
        l3_pressed    = self._safe_button(self.map.btn_l3)     # yaw-
        r3_pressed    = self._safe_button(self.map.btn_r3)     # yaw+
        start_pressed = self._safe_button(self.map.btn_start)  # stop
        back_pressed  = self._safe_button(self.map.btn_back)   # exit

        with self._lock:
            r_deg, p_deg, y_deg = self._rpy_deg[:]
            consumed = set(self._discrete_consumed)

        rc = pc = yc = self.rpy_cfg
        step = self.rpy_cfg.step

        pressed_now = {
            "roll_neg":  x_pressed,
            "roll_pos":  b_pressed,
            "pitch_neg": lb_pressed,
            "pitch_pos": rb_pressed,
            "yaw_neg":   l3_pressed,
            "yaw_pos":   r3_pressed,
            "stop":      start_pressed,
            "exit":      back_pressed,
        }

        actions = {
            "roll_neg":  lambda: self._set_rpy(roll=max(rc.roll_range[0], r_deg - step)),
            "roll_pos":  lambda: self._set_rpy(roll=min(rc.roll_range[1], r_deg + step)),
            "pitch_neg": lambda: self._set_rpy(pitch=max(pc.pitch_range[0], p_deg - step)),
            "pitch_pos": lambda: self._set_rpy(pitch=min(pc.pitch_range[1], p_deg + step)),
            "yaw_neg":   lambda: self._set_rpy(yaw=max(yc.yaw_range[0], y_deg - step)),
            "yaw_pos":   lambda: self._set_rpy(yaw=min(yc.yaw_range[1], y_deg + step)),
            "stop":      self.stop_motion,
            "exit":      lambda: setattr(self, "running", False),
        }

        newly_consumed = set()
        for tag, is_down in pressed_now.items():
            if is_down and tag not in consumed:
                actions[tag]()
                newly_consumed.add(tag)
            elif not is_down and tag in consumed:
                pass  # will be cleared below
        # Recompute consumed: keep only tags still held down
        with self._lock:
            self._discrete_consumed = {t for t, down in pressed_now.items() if down}
            # ensure a just-triggered tag counts as consumed even if the
            # dict above already reflects "down" (it does, so this is a no-op
            # safeguard for clarity)
            self._discrete_consumed |= newly_consumed

    # ---- Quaternion computation (identical to KeyboardController) ------

    def _update_arm_quat(self) -> None:
        with self._lock:
            r_deg, p_deg, y_deg = self._rpy_deg[:]
            x, y_pos, z = self._pos[0], self._pos[1], self._pos[2]

        r = math.radians(r_deg)
        p = math.radians(p_deg)
        y = math.radians(y_deg)

        if self.sideways_5dof:
            # Build gravity-leveled 5-DOF end-effector quaternion
            dx = x - 0.0208
            dy = y_pos - (-0.0231)
            psi = math.atan2(dy, dx)
            cp, sp = math.cos(p), math.sin(p)
            a = np.array([cp * math.cos(psi), cp * math.sin(psi), sp], dtype=np.float64)
            z_g = -a
            v0 = np.cross(z_g, np.array([0.0, 0.0, 1.0]))
            v0 /= max(float(np.linalg.norm(v0)), 1e-6)
            u0 = np.cross(v0, z_g)
            u0 /= max(float(np.linalg.norm(u0)), 1e-6)
            x_g = math.cos(r) * u0 + math.sin(r) * v0
            y_g = -math.sin(r) * u0 + math.cos(r) * v0
            rot_mat = np.column_stack([x_g, y_g, z_g])
            xyzw = Rotation.from_matrix(rot_mat).as_quat()
            qw, qx, qy, qz = float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])
            if qw < 0.0:
                qw, qx, qy, qz = -qw, -qx, -qy, -qz
        else:
            dz      = z - self.arm_cfg.mount_z_offset
            dist_xy = math.hypot(x, y_pos)
            p -= math.atan2(dz, dist_xy)
            y += math.atan2(y_pos, x)

            xyzw = Rotation.from_euler("xyz", [r, p, y]).as_quat()
            qw, qx, qy, qz = xyzw[3], xyzw[0], xyzw[1], xyzw[2]

        with self._lock:
            self._pos[3:] = [qw, qx, qy, qz]

    def _update_gripper(self, dt: float) -> None:
        """RT opens, LT closes; holds position when neither is pressed."""
        g = self.gripper_cfg
        inc = g.accel * dt

        rt_pressed = self._safe_axis(self.map.axis_rt) > (self.map.trigger_threshold * 2 - 1)
        lt_pressed = self._safe_axis(self.map.axis_lt) > (self.map.trigger_threshold * 2 - 1)

        with self._lock:
            gripper = self._gripper

        gripper = self._ramp(gripper, rt_pressed, lt_pressed, inc, g.range[1], g.range[0])

        with self._lock:
            self._gripper = gripper

    # ---- Display thread ------------------------------------------------

    def _display_loop(self, fps: float) -> None:
        interval = 1.0 / max(fps, 1.0)
        while self.running:
            with self._lock:
                vel     = self._velocity[:]
                pos     = self._pos[:]
                rpy_deg = self._rpy_deg[:]
            print_state(vel, pos, rpy_deg)
            time.sleep(interval)

    # ---- Utility methods ----------------------------------------------

    @staticmethod
    def _ramp(val: float, pos_key: bool, neg_key: bool,
              inc: float, upper: float, lower: float = None) -> float:
        """Bidirectional ramp with upper/lower bounds (same as
        KeyboardController._ramp)."""
        if lower is None:
            lower = -upper
        if pos_key and not neg_key:
            return min(upper, val + inc)
        if neg_key and not pos_key:
            return max(lower, val - inc)
        return val

    @staticmethod
    def _approach(val: float, target: float, inc: float,
                  lower: float = None, upper: float = None) -> float:
        """Move val toward target by at most inc per call (rate-limited
        proportional control for analog sticks)."""
        if target > val:
            val = min(target, val + inc)
        elif target < val:
            val = max(target, val - inc)
        if lower is not None:
            val = max(lower, val)
        if upper is not None:
            val = min(upper, val)
        return val

    @staticmethod
    def _axis_to_range(axis_val: float, rng: List[float]) -> float:
        """Map a [-1, 1] stick axis to the midpoint-centered target within
        rng, scaled by the half-width of rng."""
        mid = (rng[0] + rng[1]) / 2.0
        half = (rng[1] - rng[0]) / 2.0
        return mid + axis_val * half

    def _set_rpy(self, roll: float = None, pitch: float = None, yaw: float = None) -> None:
        with self._lock:
            if roll  is not None: self._rpy_deg[0] = roll
            if pitch is not None: self._rpy_deg[1] = pitch
            if yaw   is not None: self._rpy_deg[2] = yaw


# ---------------------------------------------------------------------------
# Calibration helper — run `python xbox_controller.py --calibrate`
# ---------------------------------------------------------------------------

def _calibrate() -> None:
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("No joystick detected.")
        return
    js = pygame.joystick.Joystick(0)
    js.init()
    print(f"Connected: {js.get_name()}")
    print("Move sticks / triggers / press buttons / press d-pad.")
    print("Watch which index changes, then edit ControllerMapping. Ctrl+C to quit.\n")
    try:
        while True:
            pygame.event.pump()
            axes = [round(js.get_axis(i), 2) for i in range(js.get_numaxes())]
            btns = [js.get_button(i) for i in range(js.get_numbuttons())]
            hat  = js.get_hat(0) if js.get_numhats() > 0 else (0, 0)
            sys.stdout.write("\033[2J\033[H")
            print(f"Axes ({len(axes)}):   {axes}")
            print(f"Buttons ({len(btns)}): {btns}")
            print(f"Hat/D-pad:      {hat}")
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if "--calibrate" in sys.argv:
        _calibrate()
        sys.exit(0)

    controller = XboxController()
    controller.start_display(fps=10)
    try:
        while controller.running:
            cmd = controller.get_command()
            # Send cmd["velocity"] / cmd["pos"] to your robot / arm driver here.
            time.sleep(0.02)  # ~50 Hz control loop
    except KeyboardInterrupt:
        pass
    finally:
        controller.close()