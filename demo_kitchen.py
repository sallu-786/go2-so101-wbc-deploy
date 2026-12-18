#!/usr/bin/env python3
# Copyright (c) 2025-2026, Muhammad Suleman (https://github.com/sallu-786).
# Licensed under the Apache License, Version 2.0.

"""100% Real-Physics Autonomous Kitchen WBC Demo & MP4 Recorder (Local PC & Google Colab).

Runs the pretrained 17-DOF Whole-Body Control policy (Unitree Go2 + Sideways SO-101)
in MuJoCo:
  1. Level Deep Crouch: Picks a spilled hollow ceramic coffee mug by its C-handle off the floor.
  2. Upright Gimbal Walk: Rights the mug and walks over a floor threshold without spilling.
  3. Max Whole-Body Stretch: Stretches Go2 legs + SO-101 arm to place the mug onto a 76 cm table.
  4. Clean Release: Releases the handle and retracts while the mug stands upright on the coaster.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

# Auto-pick headless GL backend if user hasn't set MUJOCO_GL
if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parent
POLICY_TO_MUJOCO = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
GRIPPER_TIP_OFFSET = np.array([-0.0079, -0.000218121, -0.0981274], dtype=np.float64)


def grav(q: torch.Tensor) -> torch.Tensor:
    qw, qx, qy, qz = q
    return torch.tensor([
        2.0 * (-qz * qx + qw * qy),
        -2.0 * (qz * qy + qw * qx),
        1.0 - 2.0 * (qw * qw + qz * qz),
    ], dtype=torch.float32)


def roll(buf: torch.Tensor, new: torch.Tensor, chunk: int) -> torch.Tensor:
    return torch.cat([buf, new], dim=-1)[:, chunk:]


def sideways_5dof_quat(x: float, y: float, pitch_rad: float, roll_rad: float) -> list[float]:
    dx = x - 0.0208
    dy = y - (-0.0231)
    psi = math.atan2(dy, dx)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    a = np.array([cp * math.cos(psi), cp * math.sin(psi), sp], dtype=np.float64)
    z_g = -a
    v0 = np.cross(z_g, np.array([0.0, 0.0, 1.0]))
    v0 /= max(float(np.linalg.norm(v0)), 1e-6)
    u0 = np.cross(v0, z_g)
    u0 /= max(float(np.linalg.norm(u0)), 1e-6)
    x_g = math.cos(roll_rad) * u0 + math.sin(roll_rad) * v0
    y_g = -math.sin(roll_rad) * u0 + math.cos(roll_rad) * v0
    xyzw = Rotation.from_matrix(np.column_stack([x_g, y_g, z_g])).as_quat()
    qw, qx, qy, qz = float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])
    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz
    return [qw, qx, qy, qz]


def quat_to_yaw(q_wxyz: np.ndarray) -> float:
    w, x, y, z = q_wxyz
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def world_to_robot_level(world_pt: np.ndarray, base_pos: np.ndarray, base_yaw: float) -> np.ndarray:
    """Convert world point to yaw-only robot base frame (x=forward, y=left, z=world Z)."""
    d = world_pt - base_pos
    c, s = math.cos(-base_yaw), math.sin(-base_yaw)
    rx = c * d[0] - s * d[1]
    ry = s * d[0] + c * d[1]
    return np.array([rx, ry, world_pt[2]], dtype=np.float64)


def overlay_hud(img_rgb: np.ndarray, phase_title: str, subtitle: str, telemetry: str) -> np.ndarray:
    im = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(im, "RGBA")
    W, H = im.size

    # Try clean DejaVuSans font; fallback to default
    try:
        f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", int(H * 0.028))
        f_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", int(H * 0.019))
        f_tel = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", int(H * 0.017))
    except Exception:
        f_title = f_sub = f_tel = ImageFont.load_default()

    # Top-left clean glass pill
    pad = int(W * 0.018)
    box_w = int(W * 0.44)
    box_h = int(H * 0.105)
    draw.rounded_rectangle([pad, pad, pad + box_w, pad + box_h], radius=14, fill=(10, 16, 28, 185), outline=(56, 189, 248, 170), width=2)
    draw.text((pad + 18, pad + 12), phase_title, fill=(248, 250, 252, 255), font=f_title)
    draw.text((pad + 18, pad + int(H * 0.052)), subtitle, fill=(148, 163, 184, 255), font=f_sub)

    # Bottom-left live telemetry bar
    tb_h = int(H * 0.045)
    tb_w = int(W * 0.54)
    draw.rounded_rectangle([pad, H - pad - tb_h, pad + tb_w, H - pad], radius=10, fill=(10, 16, 28, 185), outline=(148, 163, 184, 90), width=1)
    draw.text((pad + 14, H - pad - tb_h + int(H * 0.011)), telemetry, fill=(52, 211, 153, 255), font=f_tel)

    # Top-right subtle brand pill
    badge = "Go2 + Sideways SO-101  |  17-DOF RL WBC"
    bw = int(W * 0.28)
    bh = int(H * 0.044)
    draw.rounded_rectangle([W - pad - bw, pad, W - pad, pad + bh], radius=10, fill=(10, 16, 28, 185), outline=(52, 211, 153, 150), width=1)
    draw.text((W - pad - bw + 14, pad + int(H * 0.011)), badge, fill=(226, 232, 240, 255), font=f_tel)

    return np.asarray(im)


def run_demo(
    policy_path: str,
    xml_path: str,
    cfg_path: str,
    out_video: str | None = None,
    keyframes_dir: str | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
) -> dict:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    policy = torch.jit.load(policy_path, map_location="cpu").eval()
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    dt = float(cfg["simulation_dt"])
    decim = int(cfg["control_decimation"])
    policy_dt = dt * decim
    model.opt.timestep = dt

    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    data.qpos[:25] = model.key_qpos[home_id][:25]
    mujoco.mj_forward(model, data)

    kps = torch.tensor(cfg["kps"][:12], dtype=torch.float32)
    kds = torch.tensor(cfg["kds"][:12], dtype=torch.float32)
    default_angles = torch.tensor(cfg["default_angles"][:17], dtype=torch.float32)
    action_scale = torch.tensor(cfg["action_scale"][:17], dtype=torch.float32)

    grip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    so_base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm_base")
    if so_base_id < 0:
        so_base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    mug_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "kitchen_coffee_mug")
    handle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "mug_handle_grip")
    fpad_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad")
    mtip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_tip")
    assert grip_id >= 0 and so_base_id >= 0 and mug_id >= 0 and handle_id >= 0 and fpad_id >= 0 and mtip_id >= 0

    # Full real kitchen table height in world coords: local (1.95, -0.41, 0.76) -> world (6.56, -3.49, 0.76)
    SHELF_Z = 0.76
    MUG_HALF_H = 0.043
    SHELF_TARGET_W = np.array([6.56, -3.49, SHELF_Z], dtype=np.float64)
    # Stand 37 cm clear of table lip (6.49) so mug (6.2 cm outward from handle) lifts cleanly ABOVE 76 cm table!
    ROBOT_SHELF_STOP_W = np.array([6.12, -3.49], dtype=np.float64)
    NOMINAL_YAW = math.pi / 2.0

    b_ang = torch.zeros(1, 9)
    b_grav = torch.zeros(1, 9)
    b_jp = torch.zeros(1, 51)
    b_jv = torch.zeros(1, 51)
    b_act = torch.zeros(1, 51)
    b_vel = torch.zeros(1, 9)
    b_pos = torch.zeros(1, 21)

    action = torch.zeros(1, 17)
    target_dof = default_angles.clone()

    # Smooth EE command state (in so_base level XY + world Z)
    ee_xyz = np.array([0.02, -0.26, 0.46], dtype=np.float64)
    ee_pitch = -0.15
    ee_roll = math.pi / 2.0
    jaw_rad = 1.68  # wide open (12 cm clearance between fixed & moving jaw)

    # State machine
    # 0: settle -> 1: crouch_pre_grasp -> 2: slide_onto_mug -> 3: grasp_close ->
    # 4: lift_carry -> 5: walk_to_shelf -> 6: stretch_up_to_shelf ->
    # 7: extend_over_shelf -> 8: lower_and_release -> 9: retract_victory
    state = 0
    state_t = 0.0
    grasp_z_offset = 0.050  # ee_tip height above mug center when grasped
    grasp_pitch = -0.72
    release_started = False
    release_t = 0.0
    release_z = 0.78
    int_err = np.zeros(3, dtype=np.float64)

    # Video & telemetry tracking
    renderer = mujoco.Renderer(model, height=height, width=width) if (out_video or keyframes_dir) else None
    ff_proc = None
    if out_video:
        Path(out_video).parent.mkdir(parents=True, exist_ok=True)
        ff_cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-preset", "fast", "-movflags", "+faststart", out_video,
        ]
        ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    kf_path = Path(keyframes_dir) if keyframes_dir else None
    if kf_path:
        kf_path.mkdir(parents=True, exist_ok=True)
    saved_kf: set[str] = set()

    max_dur = 31.0
    total_steps = int(max_dur / dt)
    warmup_steps = int(0.8 / dt)
    render_every = max(1, int(round((1.0 / fps) / dt)))

    min_base_z = 9.9
    max_base_z = 0.0
    min_ee_z = 9.9
    max_ee_z = 0.0
    fell = False
    mug_lifted_z = 0.0
    phase_log: list[tuple[float, int, str]] = []

    def slew(cur: np.ndarray, tgt: np.ndarray, speed: float) -> np.ndarray:
        d = tgt - cur
        n = float(np.linalg.norm(d))
        max_s = speed * policy_dt
        return tgt if n <= max_s else cur + d * (max_s / n)

    def slew_scalar(cur: float, tgt: float, speed: float) -> float:
        d = tgt - cur
        max_s = speed * policy_dt
        return tgt if abs(d) <= max_s else cur + math.copysign(max_s, d)

    PHASE_TEXT = {
        0: ("Modern Kitchen WBC Demo", "Spilled ceramic coffee mug on the kitchen floor", "kitchen_side"),
        1: ("1. Full Deep Crouch", "Go2 crouches level beside the spilled coffee mug", "pickup_cam"),
        2: ("1. Full Deep Crouch", "Aligning SO-101 jaw directly onto mug's C-handle", "pickup_cam"),
        3: ("1. Spilled Mug Grasp", "Pinching the C-handle off the kitchen floor", "pickup_cam"),
        4: ("2. Righting & Lifting Mug", "Rotating spilled mug upright into gimbal carry mode", "linkedin_hero"),
        5: ("2. Zero-Spill Kitchen Walk", "Walking over floor threshold — mug stays upright & steady", "kitchen_side"),
        6: ("3. Full Whole-Body Stretch", "Go2 + SO-101 stretching to max height for 76 cm kitchen table", "kitchen_side"),
        7: ("3. High Table Placement", "Positioning upright mug directly over 76 cm table coaster", "shelf_cam"),
        8: ("3. Gentle Release", "Setting mug flat on 76 cm walnut table & releasing handle", "shelf_cam"),
        9: ("Task Complete!", "Spilled floor mug -> 76 cm full-height kitchen table (100% physics)", "kitchen_side"),
    }

    for step in range(1, total_steps + 1):
        t = step * dt
        tau = (target_dof[:12] - torch.tensor(data.qpos[7:19], dtype=torch.float32)) * kps - torch.tensor(data.qvel[6:18], dtype=torch.float32) * kds
        data.ctrl[:12] = tau.numpy()
        data.ctrl[12:17] = target_dof[12:17].numpy()
        data.ctrl[17] = jaw_rad
        mujoco.mj_step(model, data)

        if step % decim == 0:
            state_t += policy_dt
            base_pos = data.qpos[:3].copy()
            base_yaw = quat_to_yaw(data.qpos[3:7])
            so_pos = data.xpos[so_base_id].copy()
            mug_pos = data.xpos[mug_id].copy()
            grip_pos = data.xpos[grip_id].copy()
            grip_mat = data.xmat[grip_id].reshape(3, 3)
            ee_tip_w = grip_pos + grip_mat @ GRIPPER_TIP_OFFSET
            fpad_w = data.geom_xpos[fpad_id].copy()
            mtip_w = data.geom_xpos[mtip_id].copy()
            # Lower finger contact midpoint (1.8 cm down fixed pad toward finger tip) for short floor mug
            fpad_low_w = fpad_w - 0.018 * grip_mat[:, 2]
            jaw_mid_w = 0.5 * (fpad_low_w + mtip_w)

            # Measure mug, C-handle & shelf relative coordinates in leveled so_base frame
            handle_pos = data.geom_xpos[handle_id].copy()
            mug_rel = world_to_robot_level(mug_pos, so_pos, base_yaw)
            handle_rel = world_to_robot_level(handle_pos, so_pos, base_yaw)
            shelf_rel = world_to_robot_level(SHELF_TARGET_W, so_pos, base_yaw)
            mug_up_w = data.xmat[mug_id].reshape(3, 3)[:, 2]
            # Outward arm reach unit vector (-Y in robot frame = +X world at yaw=pi/2)
            out_w = np.array([math.sin(base_yaw), -math.cos(base_yaw), 0.0], dtype=np.float64)
            # Positive rad_tilt means mug mouth (+Z_mug) leans forward (+out_w) -> increase ee_pitch (+CCW) to stand it upright!
            rad_tilt = float(np.dot(mug_up_w, out_w))

            vx, vy, wz = 0.0, 0.0, 0.0

            if state == 0:  # settle standing beside spilled floor mug
                ee_xyz = slew(ee_xyz, np.array([0.00, -0.26, 0.44]), 0.40)
                ee_pitch = slew_scalar(ee_pitch, -0.15, 1.0)
                jaw_rad = 1.55
                if state_t >= 1.2:
                    state, state_t = 1, 0.0
                    int_err[:] = 0.0
                    phase_log.append((t, state, "crouch_pre_grasp"))

            elif state == 1:  # LEVEL DEEP CROUCH directly above spilled mug's upward-pointing C-handle!
                des_pre_x = float(handle_rel[0]) - 0.026
                tgt = np.array([
                    np.clip(des_pre_x, -0.22, 0.24),
                    np.clip(float(handle_rel[1]), -0.40, -0.26),
                    0.18,
                ])
                ee_xyz = slew(ee_xyz, tgt, 0.34)
                ee_pitch = slew_scalar(ee_pitch, -1.15, 1.1)
                jaw_rad = 1.55
                if state_t >= 1.8:
                    state, state_t = 2, 0.0
                    int_err[:] = 0.0
                    phase_log.append((t, state, f"descend_onto_handle (jaw_mid={jaw_mid_w.round(3)}, handle={handle_pos.round(3)}, base_z={base_pos[2]*100:.1f}cm)"))

            elif state == 2:  # Descend straight down straddling the spilled mug's C-handle bar (z=10.0 cm)!
                des_jaw_w = np.array([handle_pos[0], handle_pos[1], float(handle_pos[2]) - 0.002])
                jerr_w = des_jaw_w - jaw_mid_w
                c_y, s_y = math.cos(-base_yaw), math.sin(-base_yaw)
                ex = c_y * jerr_w[0] - s_y * jerr_w[1]
                ey = s_y * jerr_w[0] + c_y * jerr_w[1]
                ez = float(jerr_w[2])
                int_err = np.clip(int_err + np.array([ex, ey, ez]) * policy_dt, -0.07, 0.07)
                tgt = np.array([
                    np.clip(float(handle_rel[0]) - 0.026 + 0.65 * ex + 0.45 * int_err[0], -0.24, 0.26),
                    np.clip(float(handle_rel[1]) + 0.65 * ey + 0.45 * int_err[1], -0.42, -0.26),
                    np.clip(0.04 + 0.60 * ez + 0.40 * int_err[2], 0.025, 0.14),
                ])
                ee_xyz = slew(ee_xyz, tgt, 0.20)
                ee_pitch = slew_scalar(ee_pitch, -1.20, 0.8)
                jaw_rad = 1.55
                xy_err = float(math.hypot(ex, ey))
                z_err = abs(ez)
                if (xy_err < 0.012 and z_err < 0.014 and state_t >= 0.7) or state_t >= 2.5:
                    state, state_t = 3, 0.0
                    grasp_pitch = ee_pitch
                    phase_log.append((t, state, f"grasp_close (xy_err={xy_err*100:.1f}cm, z_err={z_err*100:.1f}cm, jaw_z={jaw_mid_w[2]*100:.1f}cm, base_z={base_pos[2]*100:.1f}cm)"))

            elif state == 3:  # Gently shift slightly toward fixed pad while clamping C-handle firmly!
                if state_t < 0.45:
                    tgt = np.array([
                        np.clip(float(handle_rel[0]) - 0.008, -0.24, 0.26),
                        ee_xyz[1],
                        ee_xyz[2],
                    ])
                    ee_xyz = slew(ee_xyz, tgt, 0.12)
                jaw_rad = slew_scalar(jaw_rad, -0.17, 2.5)
                if state_t >= 1.2:
                    grasp_z_offset = float(np.clip(ee_tip_w[2] - mug_pos[2], 0.01, 0.095))
                    state, state_t = 4, 0.0
                    phase_log.append((t, state, f"lift_and_right (offset={grasp_z_offset*100:.1f}cm, mug_z={mug_pos[2]*100:.1f}cm)"))

            elif state == 4:  # Lift & rotate spilled mug +88 deg RIGHT-SIDE UP (+Z_mug -> +Z_world)!
                ee_xyz = slew(ee_xyz, np.array([0.02, -0.32, 0.48]), 0.20)
                if state_t < 1.1:
                    ee_pitch = slew_scalar(ee_pitch, 0.18, 1.35)
                else:
                    # Live vertical gimbal leveling on upright mug (+rad_tilt -> pitch more positive!)
                    des_p = float(np.clip(ee_pitch + 0.85 * rad_tilt, -0.35, 0.55))
                    ee_pitch = slew_scalar(ee_pitch, des_p, 0.75)
                jaw_rad = -0.17
                mug_lifted_z = max(mug_lifted_z, float(mug_pos[2]))
                if state_t >= 2.3:
                    state, state_t = 5, 0.0
                    phase_log.append((t, state, f"walk_to_shelf (mug_z={mug_pos[2]*100:.1f}cm, up={mug_up_w[2]:.3f})"))

            elif state == 5:  # Walk across kitchen over threshold carrying upright mug by its C-handle!
                # Pull mug gently closer in as we approach the shelf so it never clips the shelf underside!
                walk_y = -0.24 if base_pos[1] > -4.15 else -0.30
                ee_xyz = slew(ee_xyz, np.array([0.02, walk_y, 0.48]), 0.22)
                des_p = float(np.clip(ee_pitch + 0.80 * rad_tilt, -0.35, 0.55))
                ee_pitch = slew_scalar(ee_pitch, des_p, 0.70)
                jaw_rad = -0.17
                mug_lifted_z = max(mug_lifted_z, float(mug_pos[2]))

                err_w = ROBOT_SHELF_STOP_W - base_pos[:2]
                c, s = math.cos(-base_yaw), math.sin(-base_yaw)
                err_x = c * err_w[0] - s * err_w[1]
                err_y = s * err_w[0] + c * err_w[1]
                err_yaw = wrap_angle(NOMINAL_YAW - base_yaw)

                vx = float(np.clip(1.20 * err_x, -0.35, 0.65))
                vy = float(np.clip(1.25 * err_y, -0.30, 0.30))
                wz = float(np.clip(1.7 * err_yaw, -0.50, 0.50))

                if err_x > 0.10 and vx < 0.46:
                    vx = 0.46
                if abs(err_x) < 0.05 and abs(err_y) < 0.04 and abs(err_yaw) < 0.10:
                    vx = vy = wz = 0.0
                    state, state_t = 6, 0.0
                    phase_log.append((t, state, f"stretch_up (base={base_pos[:2].round(2)}, mug_z={mug_pos[2]*100:.1f}cm, up={mug_up_w[2]:.3f})"))
                elif state_t >= 9.0:
                    vx = vy = wz = 0.0
                    state, state_t = 6, 0.0
                    phase_log.append((t, state, f"stretch_up_timeout (err_x={err_x:.2f}, err_y={err_y:.2f}, mug_z={mug_pos[2]*100:.1f}cm, up={mug_up_w[2]:.3f})"))

            elif state == 6:  # MAXIMUM FULL WHOLE-BODY UPWARD STRETCH (clear 76 cm real kitchen table!)
                tgt = np.array([
                    np.clip(float(shelf_rel[0]), -0.22, 0.25),
                    -0.21,
                    0.86,
                ])
                ee_xyz = slew(ee_xyz, tgt, 0.26)
                des_p = float(np.clip(ee_pitch + 0.80 * rad_tilt, -0.10, 0.55))
                ee_pitch = slew_scalar(ee_pitch, des_p, 0.65)
                jaw_rad = -0.17
                if state_t >= 2.3:
                    state, state_t = 7, 0.0
                    int_err[:] = 0.0
                    phase_log.append((t, state, f"extend_over_shelf (base_z={base_pos[2]*100:.1f}cm, ee_z={ee_tip_w[2]*100:.1f}cm, mug_z={mug_pos[2]*100:.1f}cm, up={mug_up_w[2]:.3f})"))

            elif state == 7:  # Extend smoothly outward at max stretch until upright mug is dead-bullseye over coaster!
                merr_w = SHELF_TARGET_W[:2] - mug_pos[:2]
                c_y, s_y = math.cos(-base_yaw), math.sin(-base_yaw)
                mex = c_y * merr_w[0] - s_y * merr_w[1]
                mey = s_y * merr_w[0] + c_y * merr_w[1]
                int_err[:2] = np.clip(int_err[:2] + np.array([mex, mey]) * policy_dt, -0.08, 0.08)
                # Handle is 6.2 cm closer to robot than mug center -> base handle y = shelf_rel[1] + 0.062
                tgt = np.array([
                    np.clip(float(shelf_rel[0]) + 0.50 * mex + 0.30 * int_err[0], -0.24, 0.26),
                    np.clip(float(shelf_rel[1]) + 0.062 + 0.60 * mey + 0.40 * int_err[1], -0.45, -0.26),
                    0.855,
                ])
                ee_xyz = slew(ee_xyz, tgt, 0.18)
                des_p = float(np.clip(ee_pitch + 0.85 * rad_tilt, -0.10, 0.55))
                ee_pitch = slew_scalar(ee_pitch, des_p, 0.65)
                jaw_rad = -0.17
                if (mug_pos[0] >= 6.535 and abs(mex) < 0.03 and mug_up_w[2] > 0.94 and state_t >= 1.0) or state_t >= 2.2:
                    state, state_t = 8, 0.0
                    release_started = False
                    release_t = 0.0
                    phase_log.append((t, state, f"lower_and_release (mug={mug_pos.round(3)}, up={mug_up_w[2]:.3f})"))

            elif state == 8:  # Gently lower upright mug flat onto 76 cm walnut table & release C-handle!
                if not release_started:
                    above_shelf = float(mug_pos[2]) > (SHELF_Z + MUG_HALF_H + 0.015)
                    if above_shelf:
                        merr_w = SHELF_TARGET_W[:2] - mug_pos[:2]
                        c_y, s_y = math.cos(-base_yaw), math.sin(-base_yaw)
                        mex = c_y * merr_w[0] - s_y * merr_w[1]
                        mey = s_y * merr_w[0] + c_y * merr_w[1]
                    else:
                        mex, mey = 0.0, 0.0
                    mug_z_err = (SHELF_Z + MUG_HALF_H + 0.002) - float(mug_pos[2])
                    place_z = float(np.clip(ee_xyz[2] + 0.65 * mug_z_err, 0.76, 0.86))
                    tgt = np.array([
                        np.clip(ee_xyz[0] + 0.35 * mex, -0.24, 0.26),
                        np.clip(ee_xyz[1] + 0.40 * mey, -0.45, -0.26),
                        place_z,
                    ])
                    ee_xyz = slew(ee_xyz, tgt, 0.11)
                    des_p = float(np.clip(ee_pitch + 0.90 * rad_tilt, -0.20, 0.55))
                    ee_pitch = slew_scalar(ee_pitch, des_p, 0.70)
                    if (mug_pos[0] >= 6.525 and mug_pos[2] <= SHELF_Z + MUG_HALF_H + 0.012 and mug_up_w[2] > 0.96 and state_t >= 0.45) or state_t >= 1.8:
                        release_started = True
                        release_t = 0.0
                        release_z = float(ee_xyz[2])
                else:
                    release_t += policy_dt
                    jaw_rad = slew_scalar(jaw_rad, 1.65, 3.2)
                    if release_t >= 0.85:
                        state, state_t = 9, 0.0
                        phase_log.append((t, state, f"retract_victory (mug={mug_pos.round(3)}, up={mug_up_w[2]:.3f})"))

            elif state == 9:  # Pull straight back in +Y away from C-handle, then lower to proud standing victory pose!
                if state_t < 0.85:
                    tgt = np.array([ee_xyz[0], -0.18, max(release_z, 0.82)])
                    ee_xyz = slew(ee_xyz, tgt, 0.30)
                    jaw_rad = 1.65
                else:
                    tgt = np.array([0.0, -0.22, 0.48])
                    ee_xyz = slew(ee_xyz, tgt, 0.30)
                    ee_pitch = slew_scalar(ee_pitch, 0.0, 0.9)
                    jaw_rad = slew_scalar(jaw_rad, 0.35, 2.0)
                if state_t >= 3.4:
                    break

            # Run 17-DOF RL policy
            qj = torch.tensor(data.qpos[7:24], dtype=torch.float32).unsqueeze(0)
            dqj = torch.tensor(data.qvel[6:23], dtype=torch.float32).unsqueeze(0) * 0.05
            quat = torch.tensor(data.qpos[3:7], dtype=torch.float32)
            omega = torch.tensor(data.qvel[3:6], dtype=torch.float32).unsqueeze(0) * 0.2
            q_cmd = sideways_5dof_quat(float(ee_xyz[0]), float(ee_xyz[1]), ee_pitch, ee_roll)
            vel_cmd = torch.tensor([[vx, vy, wz]], dtype=torch.float32)
            pos_cmd = torch.tensor([[float(ee_xyz[0]), float(ee_xyz[1]), float(ee_xyz[2]), *q_cmd]], dtype=torch.float32)

            qj_rel = qj - default_angles
            b_ang = roll(b_ang, omega, 3)
            b_grav = roll(b_grav, grav(quat).unsqueeze(0), 3)
            b_jp = roll(b_jp, torch.cat([qj_rel[:, :12][:, POLICY_TO_MUJOCO], qj_rel[:, 12:]], -1), 17)
            b_jv = roll(b_jv, torch.cat([dqj[:, :12][:, POLICY_TO_MUJOCO], dqj[:, 12:]], -1), 17)
            b_act = roll(b_act, action, 17)
            b_vel = roll(b_vel, vel_cmd, 3)
            b_pos = roll(b_pos, pos_cmd, 7)

            obs = torch.cat([b_ang, b_grav, b_jp, b_jv, b_act, b_vel, b_pos], -1).clamp(-100.0, 100.0)
            if step >= warmup_steps:
                with torch.no_grad():
                    action = policy(obs).clamp(-6.0, 6.0)
                a_out = torch.cat([action[:, :12][:, POLICY_TO_MUJOCO], action[:, 12:]], -1)
                target_dof = (a_out * action_scale + default_angles).squeeze(0)

                bz = float(base_pos[2])
                if bz < 0.11 or float(grav(quat)[2]) > -0.45:
                    fell = True
                min_base_z = min(min_base_z, bz)
                max_base_z = max(max_base_z, bz)
                min_ee_z = min(min_ee_z, float(ee_tip_w[2]))
                max_ee_z = max(max_ee_z, float(ee_tip_w[2]))

        # Render video frame & keyframe snapshots
        if renderer is not None and (step % render_every == 0):
            title, sub, cam = PHASE_TEXT.get(state, PHASE_TEXT[9])
            base_z_cm = data.qpos[2] * 100.0
            grip_pos = data.xpos[grip_id]
            ee_z_cm = (grip_pos + data.xmat[grip_id].reshape(3, 3) @ GRIPPER_TIP_OFFSET)[2] * 100.0
            mug_z_cm = data.xpos[mug_id][2] * 100.0
            tel = f"Go2 Base Z: {base_z_cm:4.1f} cm  |  Arm Tip Z: {ee_z_cm:4.1f} cm  |  Mug Z: {mug_z_cm:4.1f} cm"
            renderer.update_scene(data, camera=cam)
            frame = overlay_hud(renderer.render(), title, sub, tel)

            if ff_proc is not None and ff_proc.stdin is not None:
                ff_proc.stdin.write(frame.tobytes())

            if kf_path is not None:
                kf_triggers = {
                    "01_crouch_grasp": (state == 3 and state_t > 0.5),
                    "02_walk_threshold": (state == 5 and data.qpos[1] > -4.65),
                    "03_stretch_shelf": (state == 7 and state_t > 0.9),
                    "04_placed_victory": (state == 9 and state_t > 2.6),
                }
                for name, cond in kf_triggers.items():
                    if cond and name not in saved_kf:
                        saved_kf.add(name)
                        Image.fromarray(frame).save(kf_path / f"{name}.png")

    if renderer is not None:
        renderer.close()
    if ff_proc is not None:
        if ff_proc.stdin:
            ff_proc.stdin.close()
        ff_proc.wait()

    # Final physical success check!
    final_mug_pos = data.xpos[mug_id].copy()
    final_mug_up_z = float(data.xmat[mug_id].reshape(3, 3)[2, 2])
    on_shelf_xy = abs(final_mug_pos[0] - SHELF_TARGET_W[0]) < 0.18 and abs(final_mug_pos[1] - SHELF_TARGET_W[1]) < 0.34
    on_shelf_z = (SHELF_Z + MUG_HALF_H - 0.025) <= final_mug_pos[2] <= (SHELF_Z + MUG_HALF_H + 0.035)
    upright = final_mug_up_z > 0.92
    task_success = bool((not fell) and on_shelf_xy and on_shelf_z and upright)

    return {
        "task_success": task_success,
        "fell": fell,
        "on_shelf_xy": bool(on_shelf_xy),
        "on_shelf_z": bool(on_shelf_z),
        "upright": bool(upright),
        "final_mug_pos": [round(float(v), 3) for v in final_mug_pos],
        "final_mug_up_cos": round(final_mug_up_z, 3),
        "mug_max_carry_z_cm": round(mug_lifted_z * 100.0, 1),
        "min_base_z_cm": round(min_base_z * 100.0, 1),
        "max_base_z_cm": round(max_base_z * 100.0, 1),
        "min_ee_z_cm": round(min_ee_z * 100.0, 1),
        "max_ee_z_cm": round(max_ee_z * 100.0, 1),
        "phase_log": [(round(tt, 2), st, msg) for tt, st, msg in phase_log],
    }


def main():
    ap = argparse.ArgumentParser(description="Run autonomous Go2 + Sideways SO-101 17-DOF WBC Kitchen Demo in MuJoCo.")
    ap.add_argument("--policy", default=str(REPO_ROOT / "weights/policy.pt"), help="Path to TorchScript policy.pt")
    ap.add_argument("--xml", default=str(REPO_ROOT / "assets/go2_so101/scene_kitchen.xml"), help="Path to MuJoCo XML scene")
    ap.add_argument("--config", default=str(REPO_ROOT / "config/wbc_kitchen.yaml"), help="Path to YAML config")
    ap.add_argument("--video", default=str(REPO_ROOT / "outputs/demo_kitchen.mp4"), help="Output MP4 path (pass '' to skip video)")
    ap.add_argument("--keyframes", default=None, help="Optional directory to save 4 keyframe PNGs")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    res = run_demo(
        policy_path=args.policy,
        xml_path=args.xml,
        cfg_path=args.config,
        out_video=args.video or None,
        keyframes_dir=args.keyframes,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )
    print(json.dumps(res, indent=2))
    if args.video:
        print(f"\nSaved video -> {args.video}")


if __name__ == "__main__":
    main()
