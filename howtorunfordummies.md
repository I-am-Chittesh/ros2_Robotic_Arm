# how to run this robot for dummies

download this repo as a zip from github or clone it and put it inside the src folder off your machine's ros2 workspace.
ALL THE COMMANDS ARE GIVEN BELOW 
## PLEASE FOLLOW THE CHRONOLOGICAL ORDER



> **Important Rule:** Run all commands below in a normal Ubuntu terminal. If you use `conda` or a Python `venv`, **deactivate it first** (`deactivate` / `conda deactivate`) — ROS 2 needs system Python.

---

## 0. What You Need (One-Time Install)

This runs on **Ubuntu 24.04** (native Linux or Windows **WSL2** with GUI support) with **ROS 2 Jazzy** installed.

Refer to [WSL2INSTALLGUIDE](wsl2_installationdoc.md) for Windows Subsytem For Linux Installation
Refer to [ROS2JAZZYSETUP](ros2_jazzysetup.md) for ros2 jazzy installation


Install the Gazebo simulator, robot controllers, and Python packages in one go:

```bash
sudo apt update && sudo apt install -y \
  ros-jazzy-ros-gz \
  ros-jazzy-gz-ros2-control \
  ros-jazzy-ros2-control \
  ros-jazzy-ros2-controllers \
  ros-jazzy-xacro \
  ros-jazzy-robot-state-publisher \
  ros-jazzy-joint-state-publisher-gui \
  python3-colcon-common-extensions \
  python3-numpy \
  python3-opencv
```

---

## 1. Download & Build the Project (One-Time Setup)

Open a terminal and copy-paste these commands:

```bash
# 1. Create a ROS 2 workspace and clone the repo
mkdir -p ~/jazzy_ws/src
cd ~/jazzy_ws/src
git clone https://github.com/I-am-Chittesh/ros2_Robotic_Arm

# 2. Load ROS 2 Jazzy
source /opt/ros/jazzy/setup.bash

# 3. Build the robot model + AI control package
cd ~/jazzy_ws
colcon build --packages-select arm6dof_description rlpkg --symlink-install
```

*(If it finishes with `2 packages finished`, you're ready to run the robot, pls pls pray it runs i've done enough optimization)*


---

## 2. Launch the 3D Robot World (Terminal 1)

This opens Gazebo Harmonic with the workbench, 4 colored bins, 4 cubes, and the robot arm equipped with its wrist RGB-D camera.

```bash
source /opt/ros/jazzy/setup.bash
source ~/jazzy_ws/install/setup.bash
ros2 launch arm6dof_description arena.launch.py
```

**Wait about 5–10 seconds** until:
1. The Gazebo 3D window finishes loading the arm and cubes.
2. Terminal 1 shows the controllers loaded (`joint_state_broadcaster`, `arm_forward_controller`, `gripper_forward_controller`).

Keep **Terminal 1 open** in the background for everything in Step 3.

---

## 3. Run the Robot (Terminal 2)

Open a **second terminal** and load the workspace first:

```bash
source /opt/ros/jazzy/setup.bash
source ~/jazzy_ws/install/setup.bash
```

Now pick how you want to play with it:

### Option A — Interactive Playground (the one i showed as the sandbox)
Opens a live control window showing the robot's **Wrist Camera** on the left and a **360° Table Board** on the right.

```bash
ros2 run rlpkg armcontrol
```

**What to try first:**
1. **Spawn your own cubes:** Click `RED`, `GRN`, `BLU`, or `YEL` at the bottom, pick a cube size (`-` / `+` from `18mm` to `34mm`), and **Left-Click anywhere inside the ring** on the 360° board. A real cube drops onto the table in Gazebo.
2. **Make the robot find them:** Click **`SCAN`** (or press `S`). The arm sweeps 360° using only its wrist camera to locate your cubes (no cheating/ground-truth).
3. **Make it sort everything:** Click **`SORT`** (or press `A`). The Residual RL policy grabs each cube and drops it into its matching bin.
4. **Custom drop spot:** **Right-Click** anywhere on the 360° board to place a pink crosshair, then **Left-Click a cube** in the camera feed (or press `1`–`4`) to make the arm place it there instead of a bin.
5. **Auto-Watch Mode:** Click **`WATCH`** (or press `O`), then just click around the board to spawn cubes. Wait ~1 second after clicking and the arm automatically wakes up, scans, sorts them, and goes back to standby.

#### Full Controls Cheat Sheet

| Action | Mouse / Key |
|---|---|
| Spawn cube on table | Pick color + size, then **Left-Click** inside 360° board ring |
| Set custom drop target | **Right-Click** inside 360° board ring (Right-Click outside to clear) |
| Pick specific cube | **Left-Click** cube in Wrist-Cam feed, or press `1` (R) / `2` (G) / `3` (B) / `4` (Y) |
| Scan 360° workspace | `S` or **`SCAN`** button |
| Sort all cubes | `A` or **`SORT`** button |
| Scatter 4 random cubes | `N` or **`SCAT`** button |
| Clear all cubes | `X` or **`CLR`** button |
| Toggle Auto-Watch mode | `O` or **`WATCH`** button |
| Switch AI (Residual RL) vs Classical IK | `V` |
| Manual Gripper Jog | `M` to toggle (`W/S` ±X, `A/D` ±Y, `I/K` ±Z, `Space` grip, `H` home) |
| Emergency Stop / Return Home | `C` or **`HOME`** button |
| Quit control window | `Q` or `ESC` |

---

### Option B — just the demo on what this can do and the diff control mechanisms
Just want to sit back and watch one complete autonomous 360° scan-and-sort pass?

```bash
# Run with trained Residual RL policy (Custom IK + PPO)
ros2 run rlpkg ros2nodes --mode residual

# Compare against pure Classical IK (no RL)
ros2 run rlpkg ros2nodes --mode classical
```

---

### Option C — benchmark for diff control mechs(nothg imp)
Automatically spawns 4 randomized batches of variable-size cubes (`18–34 mm`), runs the robot blind, and grades its accuracy in mm:

```bash
ros2 run rlpkg benchmark --mode residual --trials 4
```

---

## Bonus: View Earlier Dev Stages (my painful 2 weeks of dev process)

Close `arena.launch.py` (`Ctrl+C`) before running these:

- **Just inspect the 3D CAD model & move joints with sliders (RViz2):**
  ```bash
  ros2 launch arm6dof_description display.launch.py
  ```
- **Drag-and-plan with MoveIt 2 (requires `arm6dof_moveit_config` built + `ros-jazzy-moveit` installed):**
  ```bash
  ros2 launch arm6dof_moveit_config demo.launch.py
  ```

---

## Troubleshooting ("Help, It Broke!")

- **`Package 'arm6dof_description' or 'rlpkg' not found`**
  You forgot to source the workspace in that terminal. Run:
  ```bash
  source /opt/ros/jazzy/setup.bash && source ~/jazzy_ws/install/setup.bash
  ```
- **`ModuleNotFoundError` or weird Python import crash**
  Make sure no Python virtual environment (`venv` / `conda`) is active in your ROS 2 terminals.
- **Arm doesn't move when clicking commands**
  Check Terminal 2 with `ros2 control list_controllers`. Make sure `arm_forward_controller`, `gripper_forward_controller`, and `joint_state_broadcaster` all say **`active`**. If Gazebo is still booting up, wait a few seconds.
- **How to shut everything down cleanly**
  Press `Q` in the `armcontrol` window first, then press `Ctrl+C` in Terminal 1 to close Gazebo.
- **Literally anyother error than this**
  pls pls hope no other error shows up😔😔😔