## requirements for all the mujuco env

```
sudo apt-get update && sudo apt-get install -y python3-venv libglfw3 libglew-dev
python3 -m venv --system-site-packages ~/mujoco_venv
source ~/mujoco_venv/bin/activate

pip install --upgrade pip
pip install torch mujoco gymnasium stable-baselines3 tensorboard
```


