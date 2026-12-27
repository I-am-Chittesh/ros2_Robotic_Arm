# ROS2 6-DOF Robotic Arm Simulation
#### Made with ❤️ by I-am-Chittesh

---

Sim based custom 6-axis articulated robotic arm taken from SolidWorks CAD through MoveIt 2, custom FK/IK, MuJoCo custom RL training, and deployed in ROS 2 Jazzy + Gazebo Harmonic with eye-in-hand RGB-D perception.

## Status

```
Phases 1–6 are complete.
The arm runs in Gazebo Harmonic over ROS 2 Jazzy using a frozen MuJoCo Residual RL policy (custom Jacobian IK + PPO) and wrist RGB-D perception.
Includes a persistent live Gazebo commander (`armcontrol`) for spawning cubes, setting custom drop targets, auto-watch sorting, and manual teleop.
Next: Webcam hand-tracking and voice-command ROS 2 control nodes.
Last Updated: 27th December, 2026
```

## Scope

- **Scale:** Small desktop arm, ~30–40 cm reach, learning-scale (not industrial payload)
- **Actuators (for physical prototyping later):** Steppers + cycloidal/belt gearing
- **Perception:** Wrist-mounted RGB-D camera (`320×240`, `62°` vertical FOV) on `link6` for 360° workspace scanning and 3D cube localization without ground-truth simulator queries

## Tech Stack

| Layer | Tool |
|---|---|
| Mechanical design | SolidWorks |
| CAD -> URDF | `sw_urdf_exporter` (SW2URDF) |
| Middleware | ROS 2 Jazzy (Ubuntu 24.04 / WSL2) |
| Physics simulation | Gazebo Harmonic (`ros_gz_sim` / DART) & MuJoCo |
| Low-level control | `ros2_control`
| Motion planning & kinematics | MoveIt 2 + custom analytical/Jacobian FK/IK (`custom_kin`) |
| Reinforcement learning | Stable-Baselines3 (PPO) trained in MuJoCo, exported to standalone NumPy (`.npz`) for ROS 2 |
| Vision | OpenCV (HSV + depth 3D deprojection via `ros_gz_bridge`) |

## Phases

### Phase 1 — CAD & URDF *(Completed)*
- Modeled full arm and parallel gripper assembly in SolidWorks with explicit joint coordinate systems, axes, and mass/inertia
- Exported via `sw_urdf_exporter` into `arm6dof_description` (`urdf/`) with STL visual/collision meshes
- Wrapped raw export in modular `.xacro` files (`arm6dof.urdf.xacro`, `arm6dof.ros2_control.xacro`) anchored to `world`

### Phase 2 — TF2 & Custom Kinematics *(Completed)*
- Verified URDF, TF tree, joint axes, `joint2` shoulder limits (`[-2.0, 0.5]` rad), and prismatic mimic gripper (`±X`) in RViz2 via `display.launch.py`
- Implemented standalone forward kinematics and damped least-squares Jacobian IK in `custom_kin`

### Phase 3 — `ros2_control` + Gazebo *(Completed)*
- Configured `joint_state_broadcaster`, `arm_controller`, and `gripper_controller` (`JointTrajectoryController`) in Gazebo Harmonic via `gazebo.launch.py`
- Added `arm_forward_controller` and `gripper_forward_controller` (`ForwardCommandController`) for direct 25 Hz joint position streaming without breaking MoveIt 2 compatibility

### Phase 4 — MoveIt 2 Motion Planning *(Completed)*
- Added fixed `ee_link` (TCP) frame between gripper fingertips
- Built `arm6dof_moveit_config` with `arm` (`joint1`–`joint5`) and `gripper` planning groups, KDL IK (`position_only_ik`), and live Gazebo trajectory execution

### Phase 5 — MuJoCo Residual RL & Eye-in-Hand Vision *(Completed)*
- Converted URDF to MJCF (`sim_muj/con_mjcf.py`) with a 360° workbench, 4 walled RGBY bins, variable-size cubes (`18–34 mm`), and wrist RGB-D camera
- Trained a hybrid Residual RL controller (`custom_kin` IK + PPO) with domain randomization in `sim_muj/env.py`
- Built HSV + depth 3D cube localization (`sim_muj/cv.py`), an interactive MuJoCo sandbox (`sim_muj/interactive.py`), and a 3×3 parallel rollout renderer (`sim_muj/gridexp.py`)

### Phase 6 — Zero-Shot ROS 2 / Gazebo Deployment & Live Commander *(Completed)*
- Mirrored the 360° arena in Gazebo Harmonic (`urdf/worlds/gazeboworld.sdf`, `urdf/launch/arena.launch.py`) and mounted the matching `rgbd_camera` sensor on `wrist_cam_link`, bridged via `ros_gz_bridge`
- Created the `rlpkg` ROS 2 Python package:
  - `policyconv`: exports frozen SB3 PPO policy weights to pure NumPy (`.npz`) for sub-millisecond inference in native ROS 2
  - `ros2nodes`: zero-shot 360° stop-and-capture scan and RGBY sorting using only `/joint_states` and `/wrist_cam/*`
  - `benchmark`: automated multi-trial Gazebo grader spawning randomized `18–34 mm` cubes (~93% zero-shot success rate for Residual RL, zero retraining)
  - `armcontrol`: persistent live Gazebo GUI (wrist-cam feed + 360° interactive board) for click-to-spawn cubes, custom drop targets, scatter/clear, auto-watch sorting, live RL/IK switching, and manual jog

### Phase 7 — Multimodal Control & Extended Tasks *(Next)*
- Webcam hand-tracking node (3D teleop + gesture-triggered sorting)
- Offline voice-command node mapped to arm tasks
- Benchmark plots, RViz2 live point-cloud config, and Cartesian toolpath execution

## How to get it running for dummies

clone the repo in the local IDE use compatible only with Ubuntu 24.04 or WSL2(updated: 27th December 2026)

1. get the pkgs up nd built

```bash

cd ~/jazzy_ws
colcon build --packages-select arm6dof_description rlpkg --symlink-install
source install/setup.bash
```
2. Launch the gazebo sim window
```
ros2 launch arm6dof_description arena.launch.py
```
3. Launch the gazebo arm controller
```
ros2 run rlpkg armcontrol
```
4. Other things that you can do with the arm sim
Other `rlpkg` entry points:
- `ros2 run rlpkg ros2nodes --mode residual` (or `classical`) — single autonomous 360° scan-and-sort pass
- `ros2 run rlpkg benchmark --mode residual --trials 4` — randomized variable-size zero-shot benchmark

## Design Notes

- **Sim-to-Sim Separation:** Gazebo acts strictly as the simulated hardware over standard ROS 2 topics (`/joint_states`, `/wrist_cam/image`, `/wrist_cam/depth_image`, `/clock`, and `ros2_control`). `rlpkg` never reads ground-truth object poses from Gazebo during control (only `benchmark` queries model poses after each trial for grading).
- **Zero-Dependency Inference:** Exporting the trained PPO actor to `.npz` keeps `rlpkg` running natively on system ROS 2 Jazzy Python without virtual-environment conflicts against PyTorch/SB3.
- **Wrist Hub:** `joint6` remains fixed (5 active arm DOF + 1-DOF parallel mimic gripper), with `wrist_cam_link` mounted directly on `link6` and preserved through URDF-to-SDF conversion.