'''sets down the env for the robotic arm in mujoco simulator'''
from collections import deque
import os
from pathlib import Path
import sys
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

ZONE_TARGETS = {
    "red": np.array([0.14, 0.19, 0.014], dtype=float),
    "green": np.array([0.14, -0.19, 0.014], dtype=float),
    "blue": np.array([-0.10, 0.21, 0.014], dtype=float),
}


class ArmPickEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 25}

    def __init__(
        self,
        mode: str = "residual",
        target_color: str = "all",
        domain_rand: bool = False,
        max_steps: int = 240,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.target_color = target_color
        self.active_color = "red" if target_color == "all" else target_color
        self.domain_rand = domain_rand
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.n_substeps = 20

        self.model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        self.data = mujoco.MjData(self.model)

        self.arm_qpos_ids = [self.model.joint(j).qposadr[0] for j in ACTIVE_JOINTS]
        self.arm_dof_ids = [self.model.joint(j).dofadr[0] for j in ACTIVE_JOINTS]
        self.arm_act_ids = [self.model.actuator(f"act_{j}").id for j in ACTIVE_JOINTS]
        self.grip_qpos_ids = [
            self.model.joint("gripper_joint_left").qposadr[0],
            self.model.joint("gripper_joint_right").qposadr[0],
        ]
        self.ee_site_id = self.model.site("ee_site").id
        self.link6_id = self.model.body("link6").id
        self.pad_l_id = self.model.geom("pad_left").id
        self.pad_r_id = self.model.geom("pad_right").id

        self.cube_names = ("red", "green", "blue")
        self.cube_qpos_ids = {
            c: self.model.joint(f"cube_{c}_free").qposadr[0] for c in self.cube_names
        }
        self.cube_dof_ids = {
            c: self.model.joint(f"cube_{c}_free").dofadr[0] for c in self.cube_names
        }
        self.cube_body_ids = {
            c: self.model.body(f"cube_{c}").id for c in self.cube_names
        }
        self.cube_geom_ids = {
            c: self.model.geom(f"cube_{c}_geom").id for c in self.cube_names
        }

        self.base_masses = self.model.body_mass.copy()
        self.base_inertias = self.model.body_inertia.copy()
        self.base_frictions = self.model.geom_friction.copy()
        self.base_damping = self.model.dof_damping.copy()
        self.base_gainprm = self.model.actuator_gainprm.copy()
        self.base_biasprm = self.model.actuator_biasprm.copy()

        self.grip_open = 0.025
        self.grip_closed = 0.000
        self.tip_offset_ee = np.array([0.0, 0.0, 0.06], dtype=float)
        self.approach_dir_ee = np.array([0.0, 0.0, 1.0], dtype=float)
        self._calibrate_gripper()

        self.q_init = np.array([0.0, -0.15, -0.35, 0.0, 0.45], dtype=float)
        self.q_ref = self.q_init.copy()
        self.step_count = 0
        self.phase = 0
        self.phase_timer = 0
        self.close_timer = 0
        self.lifted = False
        self.grasp_xy = np.array([0.22, 0.0], dtype=float)
        self.prev_action = np.zeros(6, dtype=float)
        self.cmd_delay = 0
        self.cmd_queue = deque()
        self.obs_noise_std = 0.0
        self.prev_dist_pinch_cube = 0.0
        self.prev_lift = 0.0
        self.prev_dist_cube_goal = 0.0
        self.last_debug = {"xy_mm": 0.0, "dz_mm": 0.0, "z_dot": 0.0}
        self.viewer = None
        self.renderer = None

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(32,), dtype=np.float32)

    def _measure_pad_gap_and_tip(self, grip_val: float) -> tuple[float, np.ndarray]:
        mujoco.mj_resetData(self.model, self.data)
        for idx in self.arm_qpos_ids:
            self.data.qpos[idx] = 0.0
        for idx in self.grip_qpos_ids:
            self.data.qpos[idx] = grip_val
        mujoco.mj_forward(self.model, self.data)

        p_ee = self.data.site_xpos[self.ee_site_id]
        R_ee = self.data.site_xmat[self.ee_site_id].reshape(3, 3)

        pl_ee = R_ee.T @ (self.data.geom_xpos[self.pad_l_id] - p_ee)
        pr_ee = R_ee.T @ (self.data.geom_xpos[self.pad_r_id] - p_ee)
        hx_sum = float(self.model.geom_size[self.pad_l_id, 0] + self.model.geom_size[self.pad_r_id, 0])
        gap = abs(float(pl_ee[0] - pr_ee[0])) - hx_sum
        tip = 0.5 * (pl_ee + pr_ee)
        return gap, tip

    def _calibrate_gripper(self) -> None:
        gap_0, tip_0 = self._measure_pad_gap_and_tip(0.0)
        gap_max, tip_max = self._measure_pad_gap_and_tip(0.025)

        if gap_max >= gap_0:
            self.grip_open, self.grip_closed = 0.025, 0.0
            open_gap, closed_gap, tip = gap_max, gap_0, tip_max
        else:
            self.grip_open, self.grip_closed = 0.0, 0.025
            open_gap, closed_gap, tip = gap_0, gap_max, tip_0

        self.tip_offset_ee = tip
        self.approach_dir_ee = tip / max(float(np.linalg.norm(tip)), 1e-6)
        print(
            f"[ArmPickEnv] Pads calibrated: open={self.grip_open:.3f} (gap={open_gap*1000:.1f} mm) | "
            f"closed={self.grip_closed:.3f} (gap={closed_gap*1000:.1f} mm) | "
            f"pinch_offset_ee={np.round(self.tip_offset_ee*1000, 1).tolist()} mm"
        )

    def _get_arm_q(self) -> np.ndarray:
        return np.array([self.data.qpos[i] for i in self.arm_qpos_ids], dtype=float)

    def _get_arm_qd(self) -> np.ndarray:
        return np.array([self.data.qvel[i] for i in self.arm_dof_ids], dtype=float)

    def _get_cube_pos(self, color: str) -> np.ndarray:
        return self.data.xpos[self.cube_body_ids[color]].copy()

    def _get_cube_obs_pos(self, color: str) -> np.ndarray:
        pos = self._get_cube_pos(color)
        if self.obs_noise_std > 0.0:
            noise = self.np_random.normal(0.0, self.obs_noise_std, size=3)
            pos = pos + noise
            pos[2] = max(0.010, pos[2])
        return pos

    def _get_cube_speed(self, color: str) -> float:
        dof = self.cube_dof_ids[color]
        return float(np.linalg.norm(self.data.qvel[dof : dof + 3]))

    def _get_pinch_pos(self) -> np.ndarray:
        p_ee = self.data.site_xpos[self.ee_site_id]
        R_ee = self.data.site_xmat[self.ee_site_id].reshape(3, 3)
        return (p_ee + R_ee @ self.tip_offset_ee).copy()

    def _set_cube_pose(self, color: str, xyz: np.ndarray) -> None:
        idx = self.cube_qpos_ids[color]
        self.data.qpos[idx : idx + 3] = xyz
        self.data.qpos[idx + 3 : idx + 7] = [1.0, 0.0, 0.0, 0.0]

    def _sample_cube_positions(self) -> dict[str, np.ndarray]:
        placed = []
        for _ in self.cube_names:
            for _ in range(50):
                xy = np.array(
                    [
                        self.np_random.uniform(0.18, 0.26),
                        self.np_random.uniform(-0.11, 0.11),
                    ],
                    dtype=float,
                )
                if all(np.linalg.norm(xy - p[:2]) >= 0.068 for p in placed):
                    placed.append(np.array([xy[0], xy[1], 0.012], dtype=float))
                    break
            else:
                fallback_y = -0.10 + 0.10 * len(placed)
                placed.append(np.array([0.22, fallback_y, 0.012], dtype=float))
        return {c: p for c, p in zip(self.cube_names, placed)}

    def _apply_domain_randomization(self) -> None:
        self.model.body_mass[:] = self.base_masses
        self.model.body_inertia[:] = self.base_inertias
        self.model.geom_friction[:] = self.base_frictions
        self.model.dof_damping[:] = self.base_damping
        self.model.actuator_gainprm[:] = self.base_gainprm
        self.model.actuator_biasprm[:] = self.base_biasprm
        self.cmd_delay = 0
        self.obs_noise_std = 0.0

        if not self.domain_rand:
            mujoco.mj_setConst(self.model, self.data)
            return

        payload = float(self.np_random.uniform(0.15, 0.45))
        m0 = float(self.base_masses[self.link6_id])
        m_scale = (m0 + payload) / max(m0, 1e-6)
        self.model.body_mass[self.link6_id] = m0 + payload
        self.model.body_inertia[self.link6_id] = self.base_inertias[self.link6_id] * m_scale

        for aid in self.arm_act_ids:
            kp_scale = float(self.np_random.uniform(0.35, 0.85))
            kv_scale = float(self.np_random.uniform(0.55, 1.25))
            self.model.actuator_gainprm[aid, 0] = self.base_gainprm[aid, 0] * kp_scale
            self.model.actuator_biasprm[aid, 1] = self.base_biasprm[aid, 1] * kp_scale
            self.model.actuator_biasprm[aid, 2] = self.base_biasprm[aid, 2] * kv_scale

        for c in self.cube_names:
            bid = self.cube_body_ids[c]
            gid = self.cube_geom_ids[c]
            scale = float(self.np_random.uniform(0.6, 2.2))
            self.model.body_mass[bid] = self.base_masses[bid] * scale
            self.model.body_inertia[bid] = self.base_inertias[bid] * scale
            self.model.geom_friction[gid, 0] = float(self.np_random.uniform(0.7, 1.8))

        for dof_id in self.arm_dof_ids:
            self.model.dof_damping[dof_id] = self.base_damping[dof_id] * float(
                self.np_random.uniform(0.7, 1.8)
            )

        self.cmd_delay = int(self.np_random.integers(0, 3))
        self.obs_noise_std = 0.0025
        mujoco.mj_setConst(self.model, self.data)

    def _set_phase(self, new_phase: int) -> None:
        self.phase = new_phase
        self.phase_timer = 0

    def _nominal_controller(
        self, q: np.ndarray, cube_pos: np.ndarray, goal_pos: np.ndarray
    ) -> tuple[np.ndarray, float]:
        T_ee = compute_fk(q)
        p_ee = T_ee[:3, 3]
        R_ee = T_ee[:3, :3]
        r_tip = R_ee @ self.tip_offset_ee
        p_pinch = p_ee + r_tip
        z_tool = R_ee @ self.approach_dir_ee

        xy_dist = float(np.linalg.norm(p_pinch[:2] - cube_pos[:2]))
        pinch_cube_dist = float(np.linalg.norm(p_pinch - cube_pos))
        goal_xy_dist = float(np.linalg.norm(cube_pos[:2] - goal_pos[:2]))

        self.phase_timer += 1
        w_ori = 0.12

        if self.phase == 0:
            p_des = cube_pos + np.array([0.0, 0.0, 0.065])
            grip_des = self.grip_open
            aligned = xy_dist < 0.009 and abs(p_pinch[2] - p_des[2]) < 0.020 and z_tool[2] < -0.80
            timed_ready = self.phase_timer > 50 and xy_dist < 0.015
            if aligned or timed_ready:
                self._set_phase(1)
                self.close_timer = 0
                self.lifted = False
        elif self.phase == 1:
            p_des = np.array([cube_pos[0], cube_pos[1], max(cube_pos[2] + 0.002, 0.014)])
            at_cube = xy_dist < 0.012 and abs(p_pinch[2] - p_des[2]) < 0.012
            if at_cube or self.close_timer > 0:
                grip_des = self.grip_closed
                self.close_timer += 1
                if self.close_timer >= 12:
                    self.grasp_xy = cube_pos[:2].copy()
                    self._set_phase(2)
                    self.lifted = False
            else:
                grip_des = self.grip_open
                if self.phase_timer > 45:
                    self._set_phase(0)
        elif self.phase == 2:
            grip_des = self.grip_closed
            w_ori = 0.06
            if pinch_cube_dist > 0.065 or (not self.lifted and self.phase_timer > 30 and cube_pos[2] < 0.025):
                self._set_phase(0)
                self.lifted = False
                p_des = cube_pos + np.array([0.0, 0.0, 0.065])
                grip_des = self.grip_open
            elif not self.lifted:
                p_des = np.array([self.grasp_xy[0], self.grasp_xy[1], 0.105])
                if cube_pos[2] > 0.055:
                    self.lifted = True
            else:
                p_des = goal_pos + np.array([0.0, 0.0, 0.085])
                if goal_xy_dist < 0.024:
                    self._set_phase(3)
        else:
            p_des = goal_pos + np.array([0.0, 0.0, 0.015])
            grip_des = self.grip_open if (cube_pos[2] < 0.028 or self.phase_timer > 22) else self.grip_closed

        self.last_debug = {
            "xy_mm": xy_dist * 1000.0,
            "dz_mm": (p_pinch[2] - p_des[2]) * 1000.0,
            "z_dot": float(z_tool[2]),
        }

        err_pos = p_des - p_pinch
        pos_norm = float(np.linalg.norm(err_pos))
        if pos_norm > 0.030:
            err_pos = err_pos * (0.030 / pos_norm)

        z_des = np.array([0.0, 0.0, -1.0])
        if float(np.dot(z_tool, z_des)) < -0.95:
            err_ori = np.array([0.0, 1.0, 0.0])
        else:
            err_ori = np.cross(z_tool, z_des)

        J = compute_jacobian(q)
        J_pinch = J[:3, :] + np.cross(J[3:, :].T, r_tip).T
        J_w = J[3:, :]

        J_task = np.vstack([J_pinch, w_ori * J_w])
        e_task = np.concatenate([err_pos, w_ori * err_ori])

        dq = np.linalg.solve(
            J_task.T @ J_task + (0.03 ** 2) * np.eye(NUM_DOF),
            J_task.T @ e_task,
        )
        dq_norm = float(np.linalg.norm(dq))
        if dq_norm > 0.10:
            dq = dq * (0.10 / dq_norm)
        return dq, grip_des

    def _get_obs(self, cube_obs_pos: np.ndarray | None = None) -> np.ndarray:
        q = self._get_arm_q()
        qd = self._get_arm_qd()
        grip = np.array([self.data.qpos[i] for i in self.grip_qpos_ids], dtype=float)
        p_pinch = self._get_pinch_pos()
        cube_pos = self._get_cube_obs_pos(self.active_color) if cube_obs_pos is None else cube_obs_pos
        goal_pos = ZONE_TARGETS[self.active_color]
        phase_oh = np.zeros(4, dtype=float)
        phase_oh[min(self.phase, 3)] = 1.0
        return np.concatenate(
            [
                q,
                qd,
                grip,
                p_pinch,
                cube_pos - p_pinch,
                goal_pos - cube_pos,
                [cube_pos[2]],
                phase_oh,
                self.prev_action,
            ]
        ).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options and "color" in options and options["color"] in self.cube_names:
            self.active_color = options["color"]
        elif self.target_color == "all":
            self.active_color = self.cube_names[int(self.np_random.integers(0, len(self.cube_names)))]
        else:
            self.active_color = self.target_color

        self._apply_domain_randomization()
        mujoco.mj_resetData(self.model, self.data)

        for idx, val in zip(self.arm_qpos_ids, self.q_init):
            self.data.qpos[idx] = val
        for idx in self.grip_qpos_ids:
            self.data.qpos[idx] = self.grip_open

        self.q_ref = self.q_init.copy()
        self.data.ctrl[:5] = self.q_ref
        self.data.ctrl[5:7] = self.grip_open

        self.cmd_queue = deque()
        init_ctrl = np.concatenate([self.q_ref, [self.grip_open, self.grip_open]])
        for _ in range(self.cmd_delay + 1):
            self.cmd_queue.append(init_ctrl.copy())

        positions = self._sample_cube_positions()
        for c, xyz in positions.items():
            self._set_cube_pose(c, xyz)

        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        self.phase = 0
        self.phase_timer = 0
        self.close_timer = 0
        self.lifted = False
        self.prev_action = np.zeros(6, dtype=float)

        p_pinch = self._get_pinch_pos()
        cube_true = self._get_cube_pos(self.active_color)
        goal_pos = ZONE_TARGETS[self.active_color]
        self.prev_dist_pinch_cube = float(np.linalg.norm(p_pinch - cube_true))
        self.prev_lift = float(np.clip((cube_true[2] - 0.012) / 0.08, 0.0, 1.0))
        self.prev_dist_cube_goal = float(np.linalg.norm(cube_true[:2] - goal_pos[:2]))

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), {"color": self.active_color}

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        q = self._get_arm_q()
        cube_obs = self._get_cube_obs_pos(self.active_color)
        goal_pos = ZONE_TARGETS[self.active_color]

        if self.mode == "pure_rl":
            dq = action[:5] * 0.18
            q_cmd = np.clip(q + dq, JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)
            grip_cmd = 0.5 * (action[5] + 1.0) * 0.025
        else:
            dq_base, grip_nom = self._nominal_controller(q, cube_obs, goal_pos)
            if self.mode == "classical":
                dq = dq_base
                grip_cmd = grip_nom
            else:
                dq = dq_base + action[:5] * 0.12
                grip_cmd = float(np.clip(grip_nom + action[5] * 0.015, 0.0, 0.025))
            self.q_ref = 0.75 * self.q_ref + 0.25 * q + dq
            self.q_ref = np.clip(self.q_ref, q - 0.18, q + 0.18)
            self.q_ref = np.clip(self.q_ref, JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)
            q_cmd = self.q_ref

        self.prev_action = action.copy()
        ctrl_now = np.concatenate([q_cmd, [grip_cmd, grip_cmd]])
        self.cmd_queue.append(ctrl_now)
        ctrl_exec = self.cmd_queue.popleft()
        self.data.ctrl[:5] = ctrl_exec[:5]
        self.data.ctrl[5:7] = ctrl_exec[5:7]

        unstable = False
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
            if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
                unstable = True
                break

        self.step_count += 1
        if unstable:
            info = {
                "is_success": False,
                "color": self.active_color,
                "phase": self.phase,
                "dist_ee_cube": 1.0,
                "dist_cube_goal": 1.0,
                "cube_z": 0.0,
                **self.last_debug,
            }
            return np.zeros(32, dtype=np.float32), -20.0, True, False, info

        p_pinch = self._get_pinch_pos()
        cube_true = self._get_cube_pos(self.active_color)
        cube_speed = self._get_cube_speed(self.active_color)

        dist_pinch_cube = float(np.linalg.norm(p_pinch - cube_true))
        dist_cube_goal = float(np.linalg.norm(cube_true[:2] - goal_pos[:2]))
        lift = float(np.clip((cube_true[2] - 0.012) / 0.08, 0.0, 1.0))

        r_reach = 8.0 * (self.prev_dist_pinch_cube - dist_pinch_cube)
        r_lift = 15.0 * (lift - self.prev_lift) if dist_pinch_cube < 0.055 else 0.0
        r_transport = 18.0 * (self.prev_dist_cube_goal - dist_cube_goal) if cube_true[2] > 0.025 else 0.0
        r_time = -0.05
        r_act = -0.02 * float(np.sum(action ** 2))

        reward = r_reach + r_lift + r_transport + r_time + r_act

        success = bool(dist_cube_goal < 0.040 and cube_true[2] < 0.028 and cube_speed < 0.25)
        if success:
            precision_bonus = 30.0 * max(0.0, 1.0 - dist_cube_goal / 0.040)
            reward += 80.0 + precision_bonus

        self.prev_dist_pinch_cube = dist_pinch_cube
        self.prev_lift = lift
        self.prev_dist_cube_goal = dist_cube_goal

        terminated = success
        truncated = self.step_count >= self.max_steps
        info = {
            "is_success": success,
            "color": self.active_color,
            "phase": self.phase,
            "dist_ee_cube": dist_pinch_cube,
            "dist_cube_goal": dist_cube_goal,
            "cube_z": float(cube_true[2]),
            **self.last_debug,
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
    env = ArmPickEnv(mode="classical", target_color="all", domain_rand=True, render_mode="human")
    for color in ("red", "green", "blue"):
        obs, _ = env.reset(seed=0, options={"color": color})
        total_r = 0.0
        for step in range(240):
            obs, r, term, trunc, info = env.step(np.zeros(6))
            total_r += r
            time.sleep(0.02)
            if term or trunc:
                break
        print(
            f"color={color:5s} | ok={str(info['is_success']):5s} | steps={step + 1:3d} | "
            f"goal_err={info['dist_cube_goal']*1000:5.1f} mm | reward={total_r:6.2f}"
        )
    time.sleep(1.0)
    sys.stdout.flush()
    os._exit(0)