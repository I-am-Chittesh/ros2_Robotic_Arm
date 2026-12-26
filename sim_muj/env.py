'''sets down the env for the robotic arm in mujoco simulator'''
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
    "red": np.array([0.14, 0.19, 0.020], dtype=float),
    "green": np.array([0.14, -0.19, 0.020], dtype=float),
    "blue": np.array([-0.10, 0.21, 0.020], dtype=float),
}


class ArmPickEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 25}

    def __init__(
        self,
        mode: str = "residual",
        target_color: str = "red",
        domain_rand: bool = False,
        max_steps: int = 240,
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
        self.last_debug = {"xy_mm": 0.0, "dz_mm": 0.0, "z_dot": 0.0}
        self.viewer = None
        self.renderer = None

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(22,), dtype=np.float32)

    def _gripper_verts_in_ee(self, grip_val: float) -> tuple[np.ndarray, np.ndarray]:
        mujoco.mj_resetData(self.model, self.data)
        for idx in self.arm_qpos_ids:
            self.data.qpos[idx] = 0.0
        for idx in self.grip_qpos_ids:
            self.data.qpos[idx] = grip_val
        mujoco.mj_forward(self.model, self.data)

        p_ee = self.data.site_xpos[self.ee_site_id].copy()
        R_ee = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()

        out = []
        for bname in ("gripper_link_left", "gripper_link_right"):
            bid = self.model.body(bname).id
            pts = []
            for gid in range(self.model.ngeom):
                if (
                    self.model.geom_bodyid[gid] == bid
                    and self.model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH
                ):
                    mid = self.model.geom_dataid[gid]
                    adr = self.model.mesh_vertadr[mid]
                    num = self.model.mesh_vertnum[mid]
                    v_loc = self.model.mesh_vert[adr : adr + num]
                    R_g = self.data.geom_xmat[gid].reshape(3, 3)
                    p_g = self.data.geom_xpos[gid]
                    v_world = v_loc @ R_g.T + p_g
                    pts.append((v_world - p_ee) @ R_ee)
            out.append(np.vstack(pts))
        return out[0], out[1]

    def _measure_gap_and_tip(self, grip_val: float) -> tuple[float, np.ndarray]:
        vl, vr = self._gripper_verts_in_ee(grip_val)
        all_v = np.vstack([vl, vr])
        z_max, z_min = float(all_v[:, 2].max()), float(all_v[:, 2].min())

        if abs(z_max) >= abs(z_min):
            mask_l = vl[:, 2] > z_max - 0.025
            mask_r = vr[:, 2] > z_max - 0.025
            z_pad = z_max - 0.014
        else:
            mask_l = vl[:, 2] < z_min + 0.025
            mask_r = vr[:, 2] < z_min + 0.025
            z_pad = z_min + 0.014

        tl = vl[mask_l]
        tr = vr[mask_r]
        if tl[:, 0].mean() >= tr[:, 0].mean():
            pos_jaw, neg_jaw = tl, tr
        else:
            pos_jaw, neg_jaw = tr, tl

        gap = float(pos_jaw[:, 0].min() - neg_jaw[:, 0].max())
        x_mid = 0.5 * float(pos_jaw[:, 0].min() + neg_jaw[:, 0].max())
        y_mid = 0.5 * float(tl[:, 1].mean() + tr[:, 1].mean())
        return gap, np.array([x_mid, y_mid, z_pad], dtype=float)

    def _calibrate_gripper(self) -> None:
        gap_0, tip_0 = self._measure_gap_and_tip(0.0)
        gap_max, tip_max = self._measure_gap_and_tip(0.025)

        if gap_max >= gap_0:
            self.grip_open, self.grip_closed = 0.025, 0.0
            open_gap, closed_gap, tip = gap_max, gap_0, tip_max
        else:
            self.grip_open, self.grip_closed = 0.0, 0.025
            open_gap, closed_gap, tip = gap_0, gap_max, tip_0

        self.tip_offset_ee = tip
        self.approach_dir_ee = tip / max(float(np.linalg.norm(tip)), 1e-6)
        print(
            f"[ArmPickEnv] Gripper calibrated: open={self.grip_open:.3f} (gap={open_gap*1000:.1f} mm) | "
            f"closed={self.grip_closed:.3f} (gap={closed_gap*1000:.1f} mm) | "
            f"pinch_offset_ee={np.round(self.tip_offset_ee*1000, 1).tolist()} mm"
        )

    def _get_arm_q(self) -> np.ndarray:
        return np.array([self.data.qpos[i] for i in self.arm_qpos_ids], dtype=float)

    def _get_arm_qd(self) -> np.ndarray:
        return np.array([self.data.qvel[i] for i in self.arm_dof_ids], dtype=float)

    def _get_cube_pos(self, color: str) -> np.ndarray:
        return self.data.xpos[self.cube_body_ids[color]].copy()

    def _get_pinch_pos(self) -> np.ndarray:
        p_ee = self.data.site_xpos[self.ee_site_id]
        R_ee = self.data.site_xmat[self.ee_site_id].reshape(3, 3)
        return (p_ee + R_ee @ self.tip_offset_ee).copy()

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
            self.model.body_mass[bid] = self.base_masses[bid] * self.np_random.uniform(0.6, 2.0)
            self.model.geom_friction[gid, 0] = self.np_random.uniform(0.9, 1.8)

        for dof_id in self.arm_dof_ids:
            self.model.dof_damping[dof_id] = self.base_damping[dof_id] * self.np_random.uniform(0.7, 1.6)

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
        w_ori = 0.10

        if self.phase == 0:
            p_des = cube_pos + np.array([0.0, 0.0, 0.075])
            grip_des = self.grip_open
            aligned = xy_dist < 0.025 and abs(p_pinch[2] - p_des[2]) < 0.032 and z_tool[2] < -0.60
            timed_ready = self.phase_timer > 45 and xy_dist < 0.032
            if aligned or timed_ready:
                self._set_phase(1)
                self.close_timer = 0
                self.lifted = False
        elif self.phase == 1:
            p_des = cube_pos + np.array([0.0, 0.0, 0.004])
            at_cube = xy_dist < 0.022 and abs(p_pinch[2] - p_des[2]) < 0.018
            if at_cube or self.close_timer > 0:
                grip_des = self.grip_closed
                self.close_timer += 1
                if self.close_timer >= 14:
                    self._set_phase(2)
                    self.lifted = False
            else:
                grip_des = self.grip_open
        elif self.phase == 2:
            grip_des = self.grip_closed
            w_ori = 0.06
            if pinch_cube_dist > 0.075:
                self._set_phase(0)
                self.lifted = False
                p_des = cube_pos + np.array([0.0, 0.0, 0.075])
                grip_des = self.grip_open
            elif not self.lifted:
                p_des = np.array([cube_pos[0], cube_pos[1], 0.115])
                if cube_pos[2] > 0.055 or self.phase_timer > 30:
                    self.lifted = True
            else:
                p_des = goal_pos + np.array([0.0, 0.0, 0.085])
                if goal_xy_dist < 0.032:
                    self._set_phase(3)
        else:
            p_des = goal_pos + np.array([0.0, 0.0, 0.018])
            grip_des = self.grip_open if (cube_pos[2] < 0.038 or self.phase_timer > 25) else self.grip_closed

        self.last_debug = {
            "xy_mm": xy_dist * 1000.0,
            "dz_mm": (p_pinch[2] - p_des[2]) * 1000.0,
            "z_dot": float(z_tool[2]),
        }

        err_pos = p_des - p_pinch
        pos_norm = float(np.linalg.norm(err_pos))
        if pos_norm > 0.04:
            err_pos = err_pos * (0.04 / pos_norm)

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
        if dq_norm > 0.16:
            dq = dq * (0.16 / dq_norm)
        return dq, grip_des

    def _get_obs(self) -> np.ndarray:
        q = self._get_arm_q()
        qd = self._get_arm_qd()
        grip = np.array([self.data.qpos[i] for i in self.grip_qpos_ids], dtype=float)
        p_pinch = self._get_pinch_pos()
        cube_pos = self._get_cube_pos(self.target_color)
        goal_pos = ZONE_TARGETS[self.target_color]
        return np.concatenate(
            [q, qd, grip, p_pinch, cube_pos - p_pinch, goal_pos - cube_pos, [cube_pos[2]]]
        ).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._apply_domain_randomization()

        for idx, val in zip(self.arm_qpos_ids, self.q_init):
            self.data.qpos[idx] = val
        for idx in self.grip_qpos_ids:
            self.data.qpos[idx] = self.grip_open

        self.q_ref = self.q_init.copy()
        self.data.ctrl[:5] = self.q_ref
        self.data.ctrl[5:7] = self.grip_open

        rx = self.np_random.uniform(0.19, 0.25)
        ry = self.np_random.uniform(-0.07, 0.07)
        self._set_cube_pose(self.target_color, np.array([rx, ry, 0.015]))

        other_slots = [np.array([0.24, 0.16, 0.015]), np.array([0.24, -0.16, 0.015])]
        slot_i = 0
        for c in self.cube_names:
            if c != self.target_color:
                self._set_cube_pose(c, other_slots[slot_i])
                slot_i += 1

        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        self.phase = 0
        self.phase_timer = 0
        self.close_timer = 0
        self.lifted = False

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        q = self._get_arm_q()
        cube_pos = self._get_cube_pos(self.target_color)
        goal_pos = ZONE_TARGETS[self.target_color]

        if self.mode == "pure_rl":
            dq = action[:5] * 0.22
            q_cmd = np.clip(q + dq, JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)
            grip_cmd = 0.5 * (action[5] + 1.0) * 0.025
        else:
            dq_base, grip_nom = self._nominal_controller(q, cube_pos, goal_pos)
            if self.mode == "classical":
                dq = dq_base
                grip_cmd = grip_nom
            else:
                dq = dq_base + action[:5] * 0.10
                grip_cmd = float(np.clip(grip_nom + action[5] * 0.012, 0.0, 0.025))
            self.q_ref = np.clip(self.q_ref + dq, JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)
            self.q_ref = np.clip(self.q_ref, q - 0.30, q + 0.30)
            q_cmd = self.q_ref

        self.data.ctrl[:5] = q_cmd
        self.data.ctrl[5:7] = grip_cmd

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        p_pinch = self._get_pinch_pos()
        cube_pos = self._get_cube_pos(self.target_color)

        dist_pinch_cube = float(np.linalg.norm(p_pinch - cube_pos))
        dist_cube_goal = float(np.linalg.norm(cube_pos[:2] - goal_pos[:2]))
        lift_height = float(np.clip((cube_pos[2] - 0.015) / 0.08, 0.0, 1.0))

        reward = 1.0 - np.tanh(6.0 * dist_pinch_cube)
        if dist_pinch_cube < 0.045:
            reward += 3.0 * lift_height
        if cube_pos[2] > 0.035:
            reward += 4.0 * (1.0 - np.tanh(4.0 * dist_cube_goal))

        success = bool(dist_cube_goal < 0.045 and cube_pos[2] < 0.038)
        if success:
            reward += 15.0

        reward -= 0.02 * float(np.sum(action ** 2))

        terminated = success
        truncated = self.step_count >= self.max_steps
        info = {
            "is_success": success,
            "phase": self.phase,
            "dist_ee_cube": dist_pinch_cube,
            "dist_cube_goal": dist_cube_goal,
            "cube_z": float(cube_pos[2]),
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
    env = ArmPickEnv(mode="classical", target_color="red", render_mode="human")
    obs, _ = env.reset(seed=0)
    total_r = 0.0
    for step in range(240):
        obs, r, term, trunc, info = env.step(np.zeros(6))
        total_r += r
        time.sleep(0.03)
        if step % 20 == 0 or term:
            print(
                f"step={step:3d} | ph={info['phase']} | xy={info['xy_mm']:5.1f} | dz={info['dz_mm']:+5.1f} | "
                f"z_dot={info['z_dot']:+.2f} | cube_z={info['cube_z']*1000:5.1f} mm | "
                f"goal={info['dist_cube_goal']*1000:5.1f} mm | ok={info['is_success']}"
            )
        if term or trunc:
            break
    print(f"Episode finished | total_reward={total_r:.2f}")
    time.sleep(1.5)
    sys.stdout.flush()
    os._exit(0)