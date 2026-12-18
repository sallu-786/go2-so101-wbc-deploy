# Unitree Go2 + Sideways SO-101 — 17-DOF Whole-Body Control (MuJoCo Deployment)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sallu-786/go2-so101-wbc-deploy/blob/main/colab_demo.ipynb)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Pretrained **17-DOF Whole-Body Control (WBC)** policy weights (`weights/policy.pt` and `weights/policy.onnx`) and lightweight standalone MuJoCo deployment scripts for a **Unitree Go2** quadruped equipped with a **sideways-mounted SO-101** robotic arm.

Run the **100% real-physics floor-to-76 cm dining table manipulation demo** in **Google Colab** (free CPU or GPU) or drive the robot live on your local PC with an **Xbox controller or keyboard**.

---

## Key Capabilities (MuJoCo Real-Physics Benchmarks)

| Metric | Verified Result |
| :--- | :--- |
| **Control Interface** | Single 17-DOF policy (`12` Go2 legs + `5` SO-101 arm joints) @ `50 Hz`, decoupled 1-DOF jaw gripper |
| **Vertical Body Stroke** | `15.4 cm` level floor crouch → `39.5 cm` full upward stretch (`+24.1 cm`) |
| **Vertical Arm Tip Reach** | `7.7 cm` floor pickup → `86.8 cm` skyward stretch (`+79.1 cm`) |
| **End-Effector Stability** | `0.52°` leveling error while walking over bumps (`0.6 m/s`, `0` falls) |
| **Autonomous Kitchen Demo** | Spilled hollow ceramic mug on floor (`0 cm`) → C-handle grasp → upright walk over threshold → placed dead-flat (`cos θ = 1.000`) on a `76 cm` table |

---

## Option 1 — Run in Google Colab (1 Click, Zero Setup)

Click the badge above or open [`colab_demo.ipynb`](colab_demo.ipynb) directly in Google Colab. It installs MuJoCo, runs `demo_kitchen.py` (using EGL on GPU or OSMesa on CPU), and plays the recorded MP4 video inline.

---

## Option 2 — Run Locally on Your PC

### 1. Clone & Install
```bash
git clone https://github.com/sallu-786/go2-so101-wbc-deploy.git
cd go2-so101-wbc-deploy
pip install -r requirements.txt
```
*(Requires `ffmpeg` on your PATH for MP4 export.)*

### 2. Run the Autonomous Floor-to-Table Kitchen Demo (Records MP4)
```bash
python demo_kitchen.py --video outputs/demo_kitchen.mp4 --width 1280 --height 720 --fps 30
```
For a `1080p` render:
```bash
python demo_kitchen.py --video outputs/demo_kitchen_1080p.mp4 --width 1920 --height 1080 --fps 30
```

### 3. Drive Live in Interactive MuJoCo (Xbox Controller or Keyboard)
```bash
python teleop_mujoco.py
```
If no Xbox gamepad is connected, `teleop_mujoco.py` automatically switches to **Keyboard Control** (or pass `--keyboard` explicitly).

| Action | Keyboard | Xbox Controller |
| :--- | :--- | :--- |
| **Walk Forward / Back / Strafe** | `W` / `S` / `A` / `D` | Left Stick |
| **Turn Left / Right** | `Q` / `E` | Right Stick X |
| **Arm Out / In (Sideways)** | `I` / `K` | `Y` / `A` |
| **Arm Sweep Left / Right** | `J` / `L` | D-Pad Left / Right |
| **Arm Up / Down (`Z+` / `Z-`)** | `U` / `O` | D-Pad Up / Down |
| **Gripper Roll / Pitch / Yaw** | `1`/`2`, `3`/`4`, `5`/`6` | `X`/`B`, `LB`/`RB`, `L3`/`R3` |
| **Gripper Jaw Open / Close** | `C` / `Z` | `RT` / `LT` |
| **Stop & Reset / Exit** | `R` / `ESC` | `Start` / `Back` |

---

## Repository Structure

```text
go2-so101-wbc-deploy/
├── weights/
│   ├── policy.pt              # TorchScript JIT policy (17-DOF, 201-dim obs -> 17-dim action)
│   └── policy.onnx            # ONNX export for C++ / TensorRT / ONNX Runtime
├── assets/go2_so101/
│   ├── go2so101.xml           # Go2 + Sideways SO-101 MuJoCo model
│   ├── scene_kitchen.xml      # Modern Kitchen scene (spilled hollow mug, threshold, 76 cm table)
│   └── assets/*.stl           # Referenced robot meshes
├── config/wbc_kitchen.yaml    # PD gains, action scales, default pose, simulation dt
├── controllers/               # Xbox & keyboard teleop drivers
├── demo_kitchen.py            # Autonomous real-physics kitchen demo + MP4 recorder
├── teleop_mujoco.py           # Interactive MuJoCo teleop launcher
├── colab_demo.ipynb           # 1-click Google Colab notebook
└── LICENSE                    # Apache-2.0
```

---

## License & Citation

This repository (code and pretrained policy weights) is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE). If you use the model weights or code in your work, please cite:

```bibtex
@misc{suleman2026go2so101wbc,
  author       = {Muhammad Suleman},
  title        = {Unitree Go2 + Sideways SO-101 17-DOF Whole-Body Control Policy},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/sallu-786/go2-so101-wbc-deploy}}
}
```
