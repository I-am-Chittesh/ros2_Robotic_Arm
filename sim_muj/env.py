'''sets down the env for the robotic arm in mujoco simulator'''

from pathlib import Path
import time
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer
import numpy as np

from custom_kin.arm_deets import (
    ACTIVE_JOINTS,
    JOINT_LOWER_LIMITS,
    JOINT_UPPER_LIMITS,
    NUM_DOF,
)
from custom_kin.fk import compute_fk, compute_jacobian


SCENE_XML = Path(__file__).resolve().parent / "assets" / "scene.xml"

GRIP_OPEN = 0.025
GRIP_CLOSED = 0.000

ZONE_TARGETS = {
    "red": np.array([0.10, 0.22, 0.020], dtype=float),
    "green": np.array([0.10, -0.22, 0.020], dtype=float),
    "blue": np.array([-0.14, 0.20, 0.020], dtype=float),
}


class ArmPickEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 25}

    def __init__(
        self,
        mode: str = "residual",
        target_color: str = "red",
        domain_rand: bool = False,
        max_steps: int = 160,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.target_color = target_color
        self.domain_rand = domain_rand
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.n_substeps = 20

        self.model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        self.data = mujoco.MjData(self.model)

        self.arm_qpos_ids = [self.model.joint(j).qposadr[0] for j in ACTIVE_JOINTS]
        self.arm_dof_ids = [self.model.joint(j).dofadr[0] for j in ACTIVE_JOINTS]
        self.grip_qpos_ids = [
            self.model.joint("gripper_joint_left").qposadr[0],
            self.model.joint("gripper_joint_right").qposadr[0],
        ]
        self.ee_site_id = self.model.site("ee_site").id

        self.cube_names = ("red", "green", "blue")
        self.cube_qpos_ids = {
            c: self.model.joint(f"cube_{c}_free").qposadr[0] for c in self.cube_names
        }
        self.cube_body_ids = {
            c: self.model.body(f"cube_{c}").id for c in self.cube_names
        }
        self.cube_geom_ids = {
            c: self.model.geom(f"cube_{c}_geom").id for c in self.cube_names
        }

        self.base_masses = self.model.body_mass.copy()
        self.base_frictions = self.model.geom_friction.copy()
        self.base_damping = self.model.dof_damping.copy()

        self.q_init = np.array([0.0, -0.25, -0.45, 0.0, 0.35], dtype=float)
        self.step_count = 0
        self.has_grasped = False
        self.viewer = None
        self.renderer = None

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(22,), dtype=np.float32)

    def _get_arm_q(self) -> np.ndarray:
        return np.array([self.data.qpos[i] for i in self.arm_qpos_ids], dtype=float)

    def _get_arm_qd(self) -> np.ndarray:
        return np.array([self.data.qvel[i] for i in self.arm_dof_ids], dtype=float)

    def _get_cube_pos(self, color: str) -> np.ndarray:
        return self.data.xpos[self.cube_body_ids[color]].copy()

    def _get_ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id].copy()

    def _set_cube_pose(self, color: str, xyz: np.ndarray) -> None:
        idx = self.cube_qpos_ids[color]
        self.data.qpos[idx : idx + 3] = xyz
        self.data.qpos[idx + 3 : idx + 7] = [1.0, 0.0, 0.0, 0.0]

    def _apply_domain_randomization(self) -> None:
        self.model.body_mass[:] = self.base_masses
        self.model.geom_friction[:] = self.base_frictions
        self.model.dof_damping[:] = self.base_damping
        if not self.domain_rand:
            return

        for c in self.cube_names:
            bid = self.cube_body_ids[c]
            gid = self.cube_geom_ids[c]
            self.model.body_mass[bid] = self.base_masses[bid] * self.np_random.uniform(0.5, 2.5)
            self.model.geom_friction[gid, 0] = self.np_random.uniform(0.8, 2.0)

        for dof_id in self.arm_dof_ids:
            self.model.dof_damping[dof_id] = self.base_damping[dof_id] * self.np_random.uniform(0.6, 1.8)

    def _nominal_controller(self, q: np.ndarray, cube_pos: np.ndarray, goal_pos: np.ndarray) -> tuple[np.ndarray, float]:
        p_ee = compute_fk(q)[:3, 3]
        xy_dist = float(np.linalg.norm(p_ee[:2] - cube_pos[:2]))
        ee_cube_dist = float(np.linalg.norm(p_ee - cube_pos))
        goal_xy_dist = float(np.linalg.norm(cube_pos[:2] - goal_pos[:2]))

        if cube_pos[2] > 0.045 and ee_cube_dist < 0.06:
            self.has_grasped = True

        if not self.has_grasped:
            if xy_dist > 0.025 and p_ee[2] > 0.04:
                p_des = cube_pos + np.array([0.0, 0.0, 0.075])
                grip_des = GRIP_OPEN
            else:
                p_des = cube_pos + np.array([0.0, 0.0, 0.008])
                grip_des = GRIP_CLOSED if ee_cube_dist < 0.024 else GRIP_OPEN
        else:
            if goal_xy_dist > 0.03:
                p_des = goal_pos + np.array([0.0, 0.0, 0.09])
                grip_des = GRIP_CLOSED
            else:
                p_des = goal_pos + np.array([0.0, 0.0, 0.015])
                grip_des = GRIP_OPEN if cube_pos[2] < 0.04 else GRIP_CLOSED

        err = p_des - p_ee
        err_norm = float(np.linalg.norm(err))
        if err_norm > 0.04:
            err = err * (0.04 / err_norm)

        Jv = compute_jacobian(q)[:3, :]
        A = Jv @ Jv.T + (0.015 ** 2) * np.eye(3)
        J_pinv = Jv.T @ np.linalg.inv(A)
        dq_task = J_pinv @ err
        dq_null = (np.eye(NUM_DOF) - J_pinv @ Jv) @ (0.15 * (self.q_init - q))
        return dq_task + dq_null, grip_des

    def _get_obs(self) -> np.ndarray:
        q = self._get_arm_q()
        qd = self._get_arm_qd()
        grip = np.array([self.data.qpos[i] for i in self.grip_qpos_ids], dtype=float)
        p_ee = self._get_ee_pos()
        cube_pos = self._get_cube_pos(self.target_color)
        goal_pos = ZONE_TARGETS[self.target_color]
        return np.concatenate(
            [q, qd, grip, p_ee, cube_pos - p_ee, goal_pos - cube_pos, [cube_pos[2]]]
        ).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._apply_domain_randomization()

        for idx, val in zip(self.arm_qpos_ids, self.q_init):
            self.data.qpos[idx] = val
        for idx in self.grip_qpos_ids:
            self.data.qpos[idx] = GRIP_OPEN

        self.data.ctrl[:5] = self.q_init
        self.data.ctrl[5:7] = GRIP_OPEN

        rx = self.np_random.uniform(0.19, 0.27)
        ry = self.np_random.uniform(-0.08, 0.08)
        self._set_cube_pose(self.target_color, np.array([rx, ry, 0.015]))

        other_slots = [np.array([0.24, 0.16, 0.015]), np.array([0.24, -0.16, 0.015])]
        slot_i = 0
        for c in self.cube_names:
            if c != self.target_color:
                self._set_cube_pose(c, other_slots[slot_i])
                slot_i += 1

        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        self.has_grasped = False

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        q = self._get_arm_q()
        cube_pos = self._get_cube_pos(self.target_color)
        goal_pos = ZONE_TARGETS[self.target_color]

        if self.mode == "pure_rl":
            dq = action[:5] * 0.25
            grip_cmd = 0.5 * (action[5] + 1.0) * 0.025
        else:
            dq_base, grip_nom = self._nominal_controller(q, cube_pos, goal_pos)
            if self.mode == "classical":
                dq = dq_base
                grip_cmd = grip_nom
            else:
                dq = dq_base + action[:5] * 0.12
                grip_cmd = float(np.clip(grip_nom + action[5] * 0.015, 0.0, 0.025))

        q_cmd = np.clip(q + dq, JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)
        self.data.ctrl[:5] = q_cmd
        self.data.ctrl[5:7] = grip_cmd

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        p_ee = self._get_ee_pos()
        cube_pos = self._get_cube_pos(self.target_color)

        dist_ee_cube = float(np.linalg.norm(p_ee - cube_pos))
        dist_cube_goal = float(np.linalg.norm(cube_pos[:2] - goal_pos[:2]))
        lift_height = float(np.clip((cube_pos[2] - 0.015) / 0.08, 0.0, 1.0))

        reward = 1.0 - np.tanh(6.0 * dist_ee_cube)
        if dist_ee_cube < 0.045:
            reward += 3.0 * lift_height
        if cube_pos[2] > 0.035:
            reward += 4.0 * (1.0 - np.tanh(4.0 * dist_cube_goal))

        success = bool(dist_cube_goal < 0.04 and cube_pos[2] < 0.035)
        if success:
            reward += 15.0

        reward -= 0.02 * float(np.sum(action ** 2))

        terminated = success
        truncated = self.step_count >= self.max_steps
        info = {
            "is_success": success,
            "dist_ee_cube": dist_ee_cube,
            "dist_cube_goal": dist_cube_goal,
            "cube_z": float(cube_pos[2]),
        }

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            if self.viewer.is_running():
                self.viewer.sync()
        elif self.render_mode == "rgb_array":
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model, height=480, width=640)
            self.renderer.update_scene(self.data, camera="side_cam")
            return self.renderer.render()

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


if __name__ == "__main__":
    env = ArmPickEnv(mode="classical", target_color="red", render_mode="human")
    obs, _ = env.reset(seed=0)
    total_r = 0.0
    for step in range(160):
        obs, r, term, trunc, info = env.step(np.zeros(6))
        total_r += r
        time.sleep(0.04)
        if step % 20 == 0 or term:
            print(
                f"step={step:3d} | ee_cube={info['dist_ee_cube']*1000:5.1f} mm | "
                f"cube_z={info['cube_z']*1000:5.1f} mm | goal_xy={info['dist_cube_goal']*1000:5.1f} mm | "
                f"success={info['is_success']}"
            )
        if term or trunc:
            break
    print(f"Ep finished | total_reward={total_r:.2f}")
    time.sleep(2.0)
    env.close()