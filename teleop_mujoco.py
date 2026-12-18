# Copyright (c) 2025-2026, Muhammad Suleman (https://github.com/sallu-786).
# Licensed under the Apache License, Version 2.0.

"""Interactive MuJoCo deployment for Go2 + Sideways SO-101 17-DOF Whole-Body Control.

Supports Xbox controller or automatic Keyboard fallback (W/A/S/D, I/K/J/L/U/O, 1-6, C/Z).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("__GL_THREADED_OPTIMIZATIONS", "0")
os.environ.setdefault("__GL_SYNC_TO_VBLANK", "0")

import mujoco
import mujoco.viewer
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from controllers.keyboard_controller import (  # noqa: E402
    ArmConfig as KbArmConfig,
    KeyboardController,
    LegConfig as KbLegConfig,
    RPYConfig as KbRPYConfig,
)
from controllers.xbox_controller import (  # noqa: E402
    ArmConfig,
    LegConfig,
    RPYConfig,
    XboxController,
)

# Joint ordering map between policy indices and MuJoCo leg actuators
POLICY_TO_MUJOCO: list[int] = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
POLICY_TO_MUJOCO = POLICY_TO_MUJOCO

NUM_LEG_JOINTS = 12
NUM_ARM_POLICY_JOINTS = 5  # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll
NUM_POLICY_JOINTS = NUM_LEG_JOINTS + NUM_ARM_POLICY_JOINTS  # 17
GRIPPER_ACTUATOR_IDX = 17  # 6th SO-101 joint (jaw), controlled independently


def get_gravity_orientation(quaternion: torch.Tensor) -> torch.Tensor:
    """Return projected gravity vector in body frame from (qw, qx, qy, qz)."""
    qw, qx, qy, qz = quaternion
    return torch.tensor([
        2.0 * (-qz * qx + qw * qy),
        -2.0 * (qz * qy + qw * qx),
        1.0 - 2.0 * (qw * qw + qz * qz),
    ], dtype=torch.float32)


def pd_control(
    target_q: torch.Tensor,
    q: torch.Tensor,
    kp: torch.Tensor,
    target_dq: torch.Tensor,
    dq: torch.Tensor,
    kd: torch.Tensor,
) -> torch.Tensor:
    return (target_q - q) * kp + (target_dq - dq) * kd


def _roll_append(buf: torch.Tensor, new: torch.Tensor, chunk: int) -> torch.Tensor:
    return torch.cat([buf, new], dim=-1)[:, chunk:]


def setup_tracking_camera(
    viewer: mujoco.viewer.Handle,
    model: mujoco.MjModel,
    body_name: str = "base_link",
) -> None:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id == -1:
        print(f"[Warning] Body '{body_name}' not found — camera tracking disabled.")
        return
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = body_id
    viewer.cam.distance = 1.6
    viewer.cam.elevation = -12
    w, x, y, z = model.body_quat[body_id]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    viewer.cam.azimuth = np.degrees(yaw) - 125.0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive MuJoCo deployment for Go2 + Sideways SO-101 17-DOF WBC."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/wbc_kitchen.yaml",
        help="Path to YAML config file (default: config/wbc_kitchen.yaml).",
    )
    parser.add_argument(
        "--keyboard",
        action="store_true",
        default=False,
        help="Use keyboard teleoperation (auto-enabled if no Xbox gamepad is connected).",
    )
    return parser


def load_config(config_path: Path) -> dict:
    with config_path.open("r") as f:
        return yaml.safe_load(f)


def resolve_path(p: str) -> str:
    path = Path(p)
    return str(path if path.is_absolute() else (REPO_ROOT / path))


def main() -> None:
    args = build_arg_parser().parse_args()
    config_path = Path(resolve_path(args.config))
    cfg = load_config(config_path)

    policy_path = resolve_path(cfg["policy_path"])
    xml_path = resolve_path(cfg["xml_path"])

    simulation_duration = float(cfg["simulation_duration"])
    simulation_dt = float(cfg["simulation_dt"])
    control_decimation = int(cfg["control_decimation"])
    policy_dt = simulation_dt * control_decimation

    kps = torch.tensor(cfg["kps"][:NUM_LEG_JOINTS], dtype=torch.float32)
    kds = torch.tensor(cfg["kds"][:NUM_LEG_JOINTS], dtype=torch.float32)
    num_actions = int(cfg["num_actions"])
    default_angles = torch.tensor(cfg["default_angles"][:num_actions], dtype=torch.float32)
    action_scale = torch.tensor(cfg["action_scale"][:num_actions], dtype=torch.float32)

    num_hist = int(cfg["num_hist"])
    num_env = int(cfg["num_env"])
    base_ang_vel_scale = float(cfg["base_ang_vel_scale"])
    joint_vel_scale = float(cfg["joint_vel_scale"])
    action_clip = float(cfg.get("action_clip", 6.0))
    gripper_closed_rad = float(cfg.get("gripper_closed_rad", -0.10))
    gripper_open_rad = float(cfg.get("gripper_open_rad", 1.35))
    ee_slew_rate = float(cfg.get("ee_slew_rate_mps", 0.35))

    policy = torch.jit.load(policy_path)
    policy.eval()
    action = torch.zeros(num_env, num_actions, dtype=torch.float32)
    target_dof_pos = default_angles.clone()

    # Observation history buffers (17-DOF policy joints)
    base_ang_vel_obs = torch.zeros(num_env, 3 * num_hist)
    projected_gravity_obs = torch.zeros(num_env, 3 * num_hist)
    joint_pos_obs = torch.zeros(num_env, num_actions * num_hist)
    joint_vel_obs = torch.zeros(num_env, num_actions * num_hist)
    actions_obs = torch.zeros(num_env, num_actions * num_hist)
    vel_command_obs = torch.zeros(num_env, 3 * num_hist)
    pos_command_obs = torch.zeros(num_env, 7 * num_hist)

    # Load MuJoCo scene and reset ONLY the robot's 25 qpos values from `home`
    # keyframe so freejoint props (cups/blocks/tools) stay on their tables!
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    model.opt.timestep = simulation_dt
    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home_id >= 0:
        robot_nq = 7 + NUM_LEG_JOINTS + 6  # 25 (freejoint + 12 legs + 6 arm joints)
        data.qpos[:robot_nq] = model.key_qpos[home_id][:robot_nq]
    mujoco.mj_forward(model, data)

    # Teleop controller: use KeyboardController if --keyboard or if no Xbox gamepad is attached
    use_keyboard = args.keyboard
    if not use_keyboard:
        xbox_controller = XboxController(
            leg_cfg=LegConfig(vel_x_max=0.85, vel_y_max=0.55, vel_yaw_max=0.85, accel=0.6),
            arm_cfg=ArmConfig(
                x_range=[-0.28, 0.32],
                y_range=[-0.50, -0.15],
                z_range=[0.03, 0.85],
                mount_z_offset=0.42,
                accel=0.35,
            ),
            rpy_cfg=RPYConfig(
                roll_range=[0.0, 150.0],
                pitch_range=[-80.0, 45.0],
                yaw_range=[0.0, 0.0],
                step=5.0,
            ),
            init_pos=[0.013, -0.308, 0.52],
            init_rpy_deg=[90.0, 0.0, 0.0],
            sideways_5dof=True,
        )
        if xbox_controller._joystick is None:
            print("[go2_so101] No gamepad found — automatically switching to KeyboardController!")
            xbox_controller.close()
            use_keyboard = True

    if use_keyboard:
        xbox_controller = KeyboardController(
            leg_cfg=KbLegConfig(vel_x_max=0.85, vel_y_max=0.55, vel_yaw_max=0.85, accel=0.8),
            arm_cfg=KbArmConfig(
                x_range=[-0.28, 0.32],
                y_range=[-0.50, -0.15],
                z_range=[0.03, 0.85],
                mount_z_offset=0.42,
                accel=0.35,
            ),
            rpy_cfg=KbRPYConfig(
                roll_range=[0.0, 150.0],
                pitch_range=[-80.0, 45.0],
                yaw_range=[0.0, 0.0],
                step=5.0,
            ),
            init_pos=[0.013, -0.308, 0.52],
            init_rpy_deg=[90.0, 0.0, 0.0],
            sideways_5dof=True,
        )
    xbox_controller.start_display(fps=10.0)

    # Filtered EE position for jerk-free object transport
    filtered_ee_xyz = torch.tensor([0.013, -0.308, 0.52], dtype=torch.float32)

    step_counter = 0
    gripper_norm = xbox_controller.get_command()["gripper"]
    policy_warmup_steps = int(1.0 / simulation_dt)  # 1.0 s settle at home pose before policy engages

    with mujoco.viewer.launch_passive(model, data) as viewer:
        setup_tracking_camera(viewer, model)
        sim_start = time.time()

        while viewer.is_running() and (time.time() - sim_start) < simulation_duration:
            step_start = time.time()

            # 12 leg motor torques (PD control)
            leg_tau = pd_control(
                target_dof_pos[:NUM_LEG_JOINTS],
                torch.tensor(data.qpos[7 : 7 + NUM_LEG_JOINTS], dtype=torch.float32),
                kps,
                torch.zeros_like(kds),
                torch.tensor(data.qvel[6 : 6 + NUM_LEG_JOINTS], dtype=torch.float32),
                kds,
            )
            data.ctrl[:NUM_LEG_JOINTS] = leg_tau.numpy()

            # 5 arm policy joints (position actuators)
            data.ctrl[NUM_LEG_JOINTS : NUM_LEG_JOINTS + NUM_ARM_POLICY_JOINTS] = (
                target_dof_pos[NUM_LEG_JOINTS:NUM_POLICY_JOINTS].numpy()
            )

            # Independent 6th arm joint (jaw gripper — compliant pinch hold)
            jaw_target = gripper_closed_rad + gripper_norm * (gripper_open_rad - gripper_closed_rad)
            data.ctrl[GRIPPER_ACTUATOR_IDX] = jaw_target

            mujoco.mj_step(model, data)
            step_counter += 1

            if step_counter % control_decimation == 0:
                qj = torch.tensor(data.qpos[7 : 7 + num_actions], dtype=torch.float32).unsqueeze(0)
                dqj = torch.tensor(data.qvel[6 : 6 + num_actions], dtype=torch.float32).unsqueeze(0) * joint_vel_scale
                quat = torch.tensor(data.qpos[3:7], dtype=torch.float32)
                omega = torch.tensor(data.qvel[3:6], dtype=torch.float32).unsqueeze(0) * base_ang_vel_scale

                xbox_cmd = xbox_controller.get_command()
                vel_command = torch.tensor([xbox_cmd["velocity"][:3]], dtype=torch.float32)
                raw_pos = xbox_cmd["pos"]
                raw_xyz = torch.tensor(raw_pos[:3], dtype=torch.float32)
                delta = raw_xyz - filtered_ee_xyz
                max_step = ee_slew_rate * policy_dt
                dist = float(torch.norm(delta))
                if dist > max_step:
                    filtered_ee_xyz = filtered_ee_xyz + delta * (max_step / dist)
                else:
                    filtered_ee_xyz = raw_xyz
                pos_command = torch.cat(
                    [filtered_ee_xyz, torch.tensor(raw_pos[3:7], dtype=torch.float32)], dim=0
                ).unsqueeze(0)
                gripper_norm = float(xbox_cmd["gripper"])

                qj_rel = qj - default_angles
                gravity_vec = get_gravity_orientation(quat).unsqueeze(0)

                leg_pos_reordered = qj_rel[:, :NUM_LEG_JOINTS][:, POLICY_TO_MUJOCO]
                leg_vel_reordered = dqj[:, :NUM_LEG_JOINTS][:, POLICY_TO_MUJOCO]

                base_ang_vel_obs = _roll_append(base_ang_vel_obs, omega, 3)
                projected_gravity_obs = _roll_append(projected_gravity_obs, gravity_vec, 3)
                joint_pos_obs = _roll_append(
                    joint_pos_obs,
                    torch.cat([leg_pos_reordered, qj_rel[:, NUM_LEG_JOINTS:]], dim=-1),
                    num_actions,
                )
                joint_vel_obs = _roll_append(
                    joint_vel_obs,
                    torch.cat([leg_vel_reordered, dqj[:, NUM_LEG_JOINTS:]], dim=-1),
                    num_actions,
                )
                actions_obs = _roll_append(actions_obs, action, num_actions)
                vel_command_obs = _roll_append(vel_command_obs, vel_command, 3)
                pos_command_obs = _roll_append(pos_command_obs, pos_command, 7)

                hist_obs = torch.cat(
                    [
                        base_ang_vel_obs,
                        projected_gravity_obs,
                        joint_pos_obs,
                        joint_vel_obs,
                        actions_obs,
                        vel_command_obs,
                        pos_command_obs,
                    ],
                    dim=-1,
                ).float().clamp(-100.0, 100.0)

                if step_counter >= policy_warmup_steps:
                    with torch.no_grad():
                        action = policy(hist_obs).clamp(-action_clip, action_clip)

                    leg_action = action[:, :NUM_LEG_JOINTS][:, POLICY_TO_MUJOCO]
                    arm_action = action[:, NUM_LEG_JOINTS:]
                    action_out = torch.cat([leg_action, arm_action], dim=-1)
                    target_dof_pos = (action_out * action_scale + default_angles).squeeze(0).detach()

                viewer.sync()

            elapsed = time.time() - step_start
            sleep_time = simulation_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    xbox_controller.close()


if __name__ == "__main__":
    main()
