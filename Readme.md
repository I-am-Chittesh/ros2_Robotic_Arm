# ROS2 6-DOF Robotic Arm Simulation

Software-in-the-loop simulation of a custom 6-axis articulated robotic arm. Goal is to learn kinematics, control, and motion planning fundamentals by taking a SolidWorks CAD model through to a working ROS 2/Gazebo simulation.

## Status

```
MoveIt 2, custom FK/IK, and MuJoCo Phases A & B are complete.
The arm now scans a 360° workspace with a wrist RGB-D camera and sorts variable-size RGBY cubes using a Residual RL policy (custom IK + PPO) trained with domain randomization, plus a live interactive sandbox.
Currently working on Phase C: zero-shot deployment to ROS 2 Jazzy + Gazebo Harmonic.
Last Updated: 26th December, 2026
```

## Scope

- **Scale:** Small desktop arm, ~30–40 cm reach, learning-scale (not industrial payload)
- **Actuators (for physical prototyping later):** Steppers + cycloidal/belt gearing
- **Active DOF:** 5 active revolute arm joints (`joint1`–`joint5`), `joint6` fixed at the wrist hub, plus a 1-DOF parallel prismatic mimic gripper (`gripper_joint_left` driving `gripper_joint_right`)
- **Gripper:** Included in CAD/URDF from the start for accurate mass and mounting, and wired into `ros2_control` for actuation ahead of the pick-and-place phase

## Tech Stack

| Layer | Tool |
|---|---|
| Mechanical design | SolidWorks |
| CAD -> URDF | `sw_urdf_exporter` (SW2URDF) |
| Middleware | ROS 2 Jazzy (Ubuntu 24.04 / WSL2) |
| Physics simulation | Gazebo Harmonic (`ros_gz_sim`) |
| Low-level control | `ros2_control` (`gz_ros2_control` + `JointTrajectoryController`) |
| Motion planning | MoveIt 2 |

## Phases

### Phase 1 — CAD & URDF *(Completed)*
- Modeled full arm and parallel gripper assembly in SolidWorks with explicit joint coordinate systems, axes, and mass/inertia
- Exported via `sw_urdf_exporter` into the `arm6dof_description` ROS 2 `ament_cmake` package (STL visual/collision meshes)
- Wrapped raw export with modular `.xacro` files (`arm6dof.urdf.xacro`, `arm6dof.ros2_control.xacro`) and `world` ground anchor

### Phase 2 — TF2 & Kinematics *(Completed)*
- Loaded URDF in RViz2 via `display.launch.py`, verified TF tree, joint rotation axes, matte grey material theme, and `joint2` shoulder limits (`[-2.0, 0.5]` rad)
- Fixed prismatic gripper opening axis (`±X`) and added `<mimic>` coupling on `gripper_joint_right`
- *(Optional/Ongoing)* Hand-calculate forward kinematics for a reference pose and cross-check against RViz2 TF output

### Phase 3 — `ros2_control` + Gazebo *(Completed)*
- Configured `joint_state_broadcaster`, `arm_controller` (`joint1`–`joint5`), and `gripper_controller` (`gripper_joint_left` with mimic follower) using `JointTrajectoryController`
- Spawned robot in Gazebo Harmonic via `gazebo.launch.py` and verified smooth live trajectory tracking for both arm and gripper

### Phase 4 — MoveIt 2 Motion Planning *(Next)*
- Add fixed `ee_link` (TCP) frame between gripper fingertips
- Generate `arm6dof_moveit_config` via MoveIt Setup Assistant with planning groups for `arm` (`joint1`–`joint5`) and `gripper`
- Configure KDL IK solver (`position_only_ik` for 5-DOF) and wire `move_group` to live Gazebo controllers for collision-free planning to XYZ targets

### Phase 5 — Pick-and-Place *(Extended)*
- Program coordinated arm + gripper open/close grasp sequences via MoveIt 2
- Spawn target objects in Gazebo and execute autonomous grasp/lift/sort tasks

### Phase 6 — Eye-in-Hand Perception *(Extended)*
- Mount RGB-D camera sensor on the preserved `link6` wrist frame
- Feed live point cloud into the MoveIt 2 planning scene (OctoMap) for dynamic obstacle avoidance

### Phase 7 — Toolpath Execution *(Extended)*
- Continuous end-effector paths (e.g. welding seam, 3D print contour) via Cartesian planning

## Design Notes

- Phases 1–4 are sequential dependencies: CAD must be correct before URDF, URDF/TF before control, control before planning. Phases 5–7 are independent of each other and can be done in any order once Phase 4 works.
- Wrist roll (`joint6`) is currently configured as a `fixed` joint (5 active arm DOF + 1-DOF parallel mimic gripper) to keep kinematics clean for initial control and planning, with `link6` preserved in Gazebo for mounting an eye-in-hand camera later.