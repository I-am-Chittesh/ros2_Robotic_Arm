## requirements for all the mujuco env

---

Python virtual environment support:
```bash
sudo apt install -y python3-venv
```
NumPy (system Python / ROS 2):
```bash
sudo apt install -y python3-numpy
```

Matplotlib (benchmarking & workspace plots):
```bash
sudo apt install -y python3-matplotlib
```

GLFW (MuJoCo interactive viewer windowing):
```bash
sudo apt install -y libglfw3
```

GLEW (OpenGL extension loading for MuJoCo):
```bash
sudo apt install -y libglew-dev
```

---

Xacro (URDF macro processor):
```bash
sudo apt install -y ros-jazzy-xacro
```

URDF validation tool (`check_urdf`):
```bash
sudo apt install -y liburdfdom-tools
```

ROS 2 – Gazebo Harmonic bridge (`ros_gz_sim`, `ros_gz_bridge`):
```bash
sudo apt install -y ros-jazzy-ros-gz
```

`ros2_control` framework:
```bash
sudo apt install -y ros-jazzy-ros2-control
```

Standard `ros2_control` controllers (`joint_trajectory_controller`, `joint_state_broadcaster`):
```bash
sudo apt install -y ros-jazzy-ros2-controllers
```

Gazebo Harmonic `ros2_control` plugin:
```bash
sudo apt install -y ros-jazzy-gz-ros2-control
```

MoveIt 2 (planning, KDL IK, RViz plugin):
```bash
sudo apt install -y ros-jazzy-moveit
```

---

Create a virtual environment that inherits ROS 2 system packages:
```bash
python3 -m venv --system-site-packages ~/rl_venv
```

Activate the virtual environment:
```bash
source ~/rl_venv/bin/activate
```

Upgrade `pip`:
```bash
pip install --upgrade pip
```

---

#### Activate the venv and then run this

PyTorch (CUDA-enabled for GPU training):
```bash
pip install torch
```

MuJoCo physics engine & viewer:
```bash
pip install mujoco
```

Gymnasium RL environment API:
```bash
pip install gymnasium
```

Stable-Baselines3 (PPO / SAC training algorithms):
```bash
pip install stable-baselines3
```

OpenCV (camera perception & cube color detection):
```bash
pip install opencv-python
```

TensorBoard (live RL training reward & loss monitoring):
```bash
pip install tensorboard
```
