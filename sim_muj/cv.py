'''
cv for the wrist camera in mujoco sim
'''

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time
import cv2
import mujoco
import numpy as np
from stable_baselines3 import PPO

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from custom_kin.arm_deets import JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS, NUM_DOF
from custom_kin.fk import compute_fk, compute_jacobian
from env import ArmPickEnv, COLORS


HSV_RANGES = {
    "red": [((0, 100, 60), (10, 255, 255)), ((168, 100, 60), (179, 255, 255))],
    "green": [((40, 85, 60), (88, 255, 255))],
    "blue": [((100, 125, 65), (128, 255, 255))],
    "yellow": [((18, 100, 85), (38, 255, 255))],
}

BGR_COLORS = {
    "red": (45, 45, 235),
    "green": (55, 210, 65),
    "blue": (240, 120, 45),
    "yellow": (30, 215, 245),
}


def apply_realistic_cube_weights(env: ArmPickEnv, density: float = 3600.0) -> None:
    qpos_bak = env.data.qpos.copy()
    qvel_bak = env.data.qvel.copy()
    ctrl_bak = env.data.ctrl.copy()

    for c in COLORS:
        bid = env.cube_body_ids[c]
        gid = env.cube_geom_ids[c]
        edge = 2.0 * float(env.cube_half_sizes[c])
        mass = float(np.clip(density * (edge ** 3), 0.020, 0.160))
        inertia_val = (1.0 / 6.0) * mass * (edge ** 2)
        env.model.body_mass[bid] = mass
        env.model.body_inertia[bid] = [inertia_val, inertia_val, inertia_val]
        env.model.geom_solref[gid] = [0.025, 1.25]
        env.model.geom_friction[gid, 0] = max(float(env.model.geom_friction[gid, 0]), 1.35)

    mujoco.mj_setConst(env.model, env.data)
    env.data.qpos[:] = qpos_bak
    env.data.qvel[:] = qvel_bak
    env.data.ctrl[:] = ctrl_bak
    mujoco.mj_forward(env.model, env.data)


class SmoothActuatorDriver:
    def __init__(
        self,
        env: ArmPickEnv,
        real_time: bool = True,
        speed: float = 1.0,
        sync_every: int = 5,
    ) -> None:
        self.env = env
        self.real_time = real_time
        self.speed = max(0.2, float(speed))
        self.sync_every = max(1, int(sync_every))
        self.dq_prev = np.zeros(NUM_DOF, dtype=float)
        self.grip_cmd_prev = float(env.grip_open)
        self.last_ctrl = np.zeros(7, dtype=float)
        self.wall_t0 = time.perf_counter()
        self.sim_t0 = 0.0
        self.last_ee_pos = np.zeros(3, dtype=float)
        self.ee_speed_mms = 0.0
        self.peak_torque_nm = 0.0
        self.reset()

    def reset_clock(self) -> None:
        self.wall_t0 = time.perf_counter()
        self.sim_t0 = float(self.env.data.time)

    def reset(self) -> None:
        q = self.env._get_arm_q()
        grip = float(np.mean([self.env.data.qpos[i] for i in self.env.grip_qpos_ids]))
        self.dq_prev = np.zeros(NUM_DOF, dtype=float)
        self.grip_cmd_prev = grip
        self.last_ctrl = np.concatenate([q, [grip, grip]])
        self.env.q_ref = q.copy()
        self.last_ee_pos = self.env._get_pinch_pos()
        self.ee_speed_mms = 0.0
        self.peak_torque_nm = 0.0
        self.reset_clock()

    def step(
        self,
        dq_target: np.ndarray,
        grip_target: float,
        max_dq: float = 0.092,
        max_ddq: float = 0.020,
        max_dgrip: float = 0.0045,
        hold_q: np.ndarray | None = None,
    ) -> None:
        q_cur = self.env._get_arm_q()
        if hold_q is not None:
            self.dq_prev *= 0.55
            err_q = hold_q - self.env.q_ref
            err_norm = float(np.linalg.norm(err_q))
            if err_norm > 0.045:
                err_q = err_q * (0.045 / err_norm)
            self.env.q_ref = np.clip(self.env.q_ref + err_q, JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)
        else:
            ddq = np.clip(dq_target - self.dq_prev, -max_ddq, max_ddq)
            dq_smooth = self.dq_prev + ddq
            dq_norm = float(np.linalg.norm(dq_smooth))
            if dq_norm > max_dq:
                dq_smooth = dq_smooth * (max_dq / dq_norm)
            self.dq_prev = dq_smooth

            self.env.q_ref = 0.78 * self.env.q_ref + 0.22 * q_cur + dq_smooth
            self.env.q_ref = np.clip(self.env.q_ref, q_cur - 0.16, q_cur + 0.16)
            self.env.q_ref = np.clip(self.env.q_ref, JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)

        dg = float(np.clip(grip_target - self.grip_cmd_prev, -max_dgrip, max_dgrip))
        grip_smooth = float(np.clip(self.grip_cmd_prev + dg, 0.0, 0.025))
        self.grip_cmd_prev = grip_smooth

        ctrl_now = np.concatenate([self.env.q_ref, [grip_smooth, grip_smooth]])
        self.env.cmd_queue.append(ctrl_now)
        ctrl_target = self.env.cmd_queue.popleft()
        ctrl_start = self.last_ctrl.copy()

        n_sub = self.env.n_substeps
        for s in range(n_sub):
            alpha = (s + 1) / n_sub
            c = (1.0 - alpha) * ctrl_start + alpha * ctrl_target
            self.env.data.ctrl[:5] = c[:5]
            self.env.data.ctrl[5:7] = c[5:7]
            mujoco.mj_step(self.env.model, self.env.data)

            if (s + 1) % self.sync_every == 0:
                if self.env.render_mode == "human":
                    self.env.render()
                if self.real_time:
                    sim_elapsed = float(self.env.data.time) - self.sim_t0
                    target_wall = self.wall_t0 + sim_elapsed / self.speed
                    now = time.perf_counter()
                    rem = target_wall - now
                    if rem > 0.0005:
                        time.sleep(rem)
                    elif rem < -0.06:
                        self.reset_clock()

        self.last_ctrl = ctrl_target.copy()

        p_now = self.env._get_pinch_pos()
        dt_ctrl = n_sub * float(self.env.model.opt.timestep)
        raw_spd = float(np.linalg.norm(p_now - self.last_ee_pos)) / max(dt_ctrl, 1e-6) * 1000.0
        self.ee_speed_mms = 0.65 * self.ee_speed_mms + 0.35 * raw_spd
        self.last_ee_pos = p_now

        raw_tau = float(np.max(np.abs(self.env.data.actuator_force[:5])))
        self.peak_torque_nm = 0.65 * self.peak_torque_nm + 0.35 * raw_tau


@dataclass
class Detection:
    color: str
    pos: np.ndarray
    edge: float
    bbox: tuple[int, int, int, int]
    center_px: tuple[int, int]
    area_px: float


class WristCamDetector:
    def __init__(self, width: int = 320, height: int = 240, fovy_deg: float = 62.0) -> None:
        self.width = width
        self.height = height
        self.fovy_deg = fovy_deg

        fy = 0.5 * height / np.tan(np.deg2rad(0.5 * fovy_deg))
        fx = fy
        cx = 0.5 * (width - 1)
        cy = 0.5 * (height - 1)
        uu, vv = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        self.u_norm = (uu - cx) / fx
        self.v_norm = -(vv - cy) / fy
        self.kernel = np.ones((3, 3), dtype=np.uint8)

    def detect(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        cam_pos: np.ndarray,
        cam_rot: np.ndarray,
        table_z: float,
        bin_xy_list: list[np.ndarray],
        min_area: float = 50.0,
    ) -> dict[str, Detection]:
        pts_cam = np.stack([self.u_norm * depth, self.v_norm * depth, -depth], axis=-1)
        pts_world = pts_cam @ cam_rot.T + cam_pos

        z_rel = pts_world[..., 2] - table_z
        r_xy = np.hypot(pts_world[..., 0], pts_world[..., 1])
        valid_3d = (
            np.isfinite(depth)
            & (depth > 0.04)
            & (depth < 0.85)
            & (z_rel > 0.005)
            & (z_rel < 0.052)
            & (r_xy > 0.13)
            & (r_xy < 0.315)
        )
        for bx, by in bin_xy_list:
            in_bin = (np.abs(pts_world[..., 0] - bx) < 0.062) & (
                np.abs(pts_world[..., 1] - by) < 0.062
            )
            valid_3d &= ~in_bin

        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        detections: dict[str, Detection] = {}

        for color, bounds in HSV_RANGES.items():
            c_mask = np.zeros((self.height, self.width), dtype=np.uint8)
            for lo, hi in bounds:
                c_mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            c_mask = cv2.bitwise_and(c_mask, (valid_3d.astype(np.uint8) * 255))
            c_mask = cv2.morphologyEx(c_mask, cv2.MORPH_OPEN, self.kernel)

            contours, _ = cv2.findContours(c_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            largest = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(largest))
            if area < min_area:
                continue

            blob_mask = np.zeros((self.height, self.width), dtype=np.uint8)
            cv2.drawContours(blob_mask, [largest], -1, 255, thickness=-1)
            sel = (blob_mask > 0) & valid_3d
            pts = pts_world[sel]
            if len(pts) < 15:
                continue

            z_pts = pts[:, 2] - table_z
            edge_est = float(np.clip(np.percentile(z_pts, 95), 0.017, 0.036))
            top_pts = pts[z_pts >= edge_est - 0.005]
            if len(top_pts) < 8:
                top_pts = pts

            cx_w = 0.5 * (
                float(np.percentile(top_pts[:, 0], 5)) + float(np.percentile(top_pts[:, 0], 95))
            )
            cy_w = 0.5 * (
                float(np.percentile(top_pts[:, 1], 5)) + float(np.percentile(top_pts[:, 1], 95))
            )
            cz_w = table_z + 0.5 * edge_est

            x, y, w, h = cv2.boundingRect(largest)
            detections[color] = Detection(
                color=color,
                pos=np.array([cx_w, cy_w, cz_w], dtype=float),
                edge=edge_est,
                bbox=(x, y, w, h),
                center_px=(x + w // 2, y + h // 2),
                area_px=area,
            )

        return detections

    def draw_hud(
        self,
        rgb: np.ndarray,
        detections: dict[str, Detection],
        state_text: str,
        active_color: str | None,
        sorted_colors: set[str],
        telemetry: str = "",
    ) -> np.ndarray:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]

        cv2.line(bgr, (w // 2 - 8, h // 2), (w // 2 + 8, h // 2), (180, 180, 180), 1)
        cv2.line(bgr, (w // 2, h // 2 - 8), (w // 2, h // 2 + 8), (180, 180, 180), 1)

        for color, det in detections.items():
            x, y, bw, bh = det.bbox
            col = BGR_COLORS[color]
            thick = 2 if color == active_color else 1
            cv2.rectangle(bgr, (x, y), (x + bw, y + bh), col, thick)
            label = f"{color.upper()} {det.edge * 1000:.0f}mm"
            cv2.putText(
                bgr,
                label,
                (x, max(14, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                col,
                1,
                cv2.LINE_AA,
            )

        cv2.rectangle(bgr, (0, 0), (w, 22), (20, 22, 26), -1)
        cv2.putText(
            bgr,
            state_text,
            (6, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )

        if telemetry:
            cv2.rectangle(bgr, (0, 22), (w, 38), (16, 18, 22), -1)
            cv2.putText(
                bgr,
                telemetry,
                (6, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (145, 210, 235),
                1,
                cv2.LINE_AA,
            )

        cv2.rectangle(bgr, (0, h - 22), (w, h), (20, 22, 26), -1)
        x_cur = 8
        for c in COLORS:
            tag = f"{c[0].upper()}:{'OK' if c in sorted_colors else ('>>' if c == active_color else '..')}"
            col = (80, 230, 120) if c in sorted_colors else BGR_COLORS[c]
            cv2.putText(bgr, tag, (x_cur, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            x_cur += 76

        return bgr


class WristVisionSorter:
    def __init__(
        self,
        mode: str = "residual",
        model_path: Path | None = None,
        domain_rand: bool = False,
        render_human: bool = True,
        show_hud: bool = True,
        video_path: Path | None = None,
        speed: float = 1.0,
    ) -> None:
        self.mode = mode
        self.render_human = render_human
        self.show_hud = show_hud and render_human
        self.video_path = video_path

        self.env = ArmPickEnv(
            mode=mode,
            target_color="all",
            domain_rand=domain_rand,
            variable_size=True,
            render_mode="human" if render_human else None,
        )
        self.driver = SmoothActuatorDriver(
            self.env, real_time=render_human, speed=speed, sync_every=5
        )
        self.policy = PPO.load(model_path, device="cpu") if mode == "residual" else None

        self.cam_id = self.env.model.camera("wrist_cam").id
        self.fovy = float(self.env.model.cam_fovy[self.cam_id])
        self.cam_renderer = mujoco.Renderer(self.env.model, height=240, width=320)
        self.side_renderer = (
            mujoco.Renderer(self.env.model, height=480, width=640) if video_path is not None else None
        )
        self.detector = WristCamDetector(width=320, height=240, fovy_deg=self.fovy)

        self.p_cam_ee, self.R_cam_ee = self._calibrate_wrist_cam_extrinsics()
        self.bin_xy_list = [self.env.zone_targets[c][:2].copy() for c in COLORS]

        self.writer = None
        if video_path is not None:
            video_path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                25.0,
                (960, 480),
            )

        self.sorted_colors: set[str] = set()
        self.active_color: str | None = None
        self.state_text = "INIT"
        self.last_detections: dict[str, Detection] = {}
        self.last_hud_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
        self.total_steps = 0

    def _calibrate_wrist_cam_extrinsics(self) -> tuple[np.ndarray, np.ndarray]:
        mujoco.mj_resetData(self.env.model, self.env.data)
        for idx in self.env.arm_qpos_ids:
            self.env.data.qpos[idx] = 0.0
        mujoco.mj_forward(self.env.model, self.env.data)

        T_ee0 = compute_fk(np.zeros(NUM_DOF))
        p_ee0 = T_ee0[:3, 3]
        R_ee0 = T_ee0[:3, :3]
        p_cam0 = self.env.data.cam_xpos[self.cam_id].copy()
        R_cam0 = self.env.data.cam_xmat[self.cam_id].reshape(3, 3).copy()
        return R_ee0.T @ (p_cam0 - p_ee0), R_ee0.T @ R_cam0

    def _get_cam_pose_from_fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T_ee = compute_fk(q)
        return T_ee[:3, 3] + T_ee[:3, :3] @ self.p_cam_ee, T_ee[:3, :3] @ self.R_cam_ee

    def _capture_and_detect(self) -> dict[str, Detection]:
        self.cam_renderer.disable_depth_rendering()
        self.cam_renderer.update_scene(self.env.data, camera="wrist_cam")
        rgb = self.cam_renderer.render()

        self.cam_renderer.enable_depth_rendering()
        self.cam_renderer.update_scene(self.env.data, camera="wrist_cam")
        depth = self.cam_renderer.render()
        self.cam_renderer.disable_depth_rendering()

        cam_pos, cam_rot = self._get_cam_pose_from_fk(self.env._get_arm_q())
        dets = self.detector.detect(
            rgb, depth, cam_pos, cam_rot, self.env.table_z, self.bin_xy_list
        )
        self.last_detections = dets
        telem = f"LOAD: {self.driver.peak_torque_nm:4.1f} Nm | SPD: {self.driver.ee_speed_mms:5.0f} mm/s"
        self.last_hud_bgr = self.detector.draw_hud(
            rgb, dets, self.state_text, self.active_color, self.sorted_colors, telemetry=telem
        )
        return dets

    def _ik_step(self, p_des: np.ndarray, w_ori: float = 0.12, max_dq: float = 0.095) -> np.ndarray:
        q = self.env._get_arm_q()
        T_ee = compute_fk(q)
        p_ee = T_ee[:3, 3]
        R_ee = T_ee[:3, :3]
        r_tip = R_ee @ self.env.tip_offset_ee
        p_pinch = p_ee + r_tip
        z_tool = R_ee @ self.env.approach_dir_ee

        err_pos = p_des - p_pinch
        pos_norm = float(np.linalg.norm(err_pos))
        if pos_norm > 0.032:
            err_pos = err_pos * (0.032 / pos_norm)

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
        if dq_norm > max_dq:
            dq = dq * (max_dq / dq_norm)
        return dq

    def _step_physics(
        self,
        dq: np.ndarray,
        grip_cmd: float,
        update_vision: bool = True,
        max_dq: float = 0.092,
        max_ddq: float = 0.020,
    ) -> None:
        self.driver.step(dq, grip_cmd, max_dq=max_dq, max_ddq=max_ddq)
        self.total_steps += 1

        if update_vision:
            self._capture_and_detect()
            if self.show_hud:
                cv2.imshow("Wrist-Cam RGB-D HUD", self.last_hud_bgr)
                cv2.waitKey(1)

        if self.writer is not None and self.side_renderer is not None:
            self.side_renderer.update_scene(self.env.data, camera="side_cam")
            side_bgr = cv2.cvtColor(self.side_renderer.render(), cv2.COLOR_RGB2BGR)
            info_panel = np.full((240, 320, 3), (22, 24, 28), dtype=np.uint8)
            cv2.putText(
                info_panel,
                f"MODE: {self.mode.upper()}",
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (235, 240, 245),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                info_panel,
                f"STATE: {self.state_text}",
                (14, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (120, 215, 245),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                info_panel,
                f"LOAD: {self.driver.peak_torque_nm:4.1f} Nm  SPD: {self.driver.ee_speed_mms:4.0f} mm/s",
                (14, 86),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (205, 215, 225),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                info_panel,
                f"SORTED: {len(self.sorted_colors)}/4",
                (14, 114),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (90, 230, 125),
                1,
                cv2.LINE_AA,
            )
            for idx, c in enumerate(COLORS):
                status = "SORTED" if c in self.sorted_colors else ("ACTIVE" if c == self.active_color else "PENDING")
                col = (90, 230, 125) if c in self.sorted_colors else BGR_COLORS[c]
                cv2.putText(
                    info_panel,
                    f"{c.upper():6s}: {status}",
                    (14, 146 + idx * 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    col,
                    1,
                    cv2.LINE_AA,
                )
            right_col = np.vstack([self.last_hud_bgr, info_panel])
            frame = np.hstack([side_bgr, right_col])
            self.writer.write(frame)

    def _gripper_gap_mm(self) -> float:
        grip_q = float(np.mean([self.env.data.qpos[i] for i in self.env.grip_qpos_ids]))
        return 1.3 + 2000.0 * abs(grip_q - self.env.grip_closed)

    def scan_360(self, needed: set[str] | None = None) -> dict[str, tuple[np.ndarray, float]]:
        self.active_color = None
        target_set = set(COLORS) if needed is None else needed
        samples: dict[str, list[tuple[np.ndarray, float]]] = {c: [] for c in COLORS}

        z_scan = self.env.table_z + 0.225
        r_scan = 0.185
        p_cur = self.env._get_pinch_pos()
        th_cur = float(np.arctan2(p_cur[1], p_cur[0]))
        th_first = -2.65 if th_cur <= 0.0 else 2.65
        th_end = -th_first

        legs = [(th_cur, th_first, 45), (th_first, th_end, 115)]
        for leg_i, (a0, a1, n_steps) in enumerate(legs):
            for st in range(n_steps):
                u = (st + 1) / n_steps
                s = 0.5 - 0.5 * np.cos(np.pi * u)
                th = a0 + (a1 - a0) * s
                p_des = np.array([r_scan * np.cos(th), r_scan * np.sin(th), z_scan], dtype=float)
                self.state_text = f"SCAN 360 ({int(np.rad2deg(th)):+4d} deg)"
                dq = self._ik_step(p_des, w_ori=0.14, max_dq=0.075)
                self._step_physics(dq, self.env.grip_open, update_vision=(st % 2 == 0), max_dq=0.075, max_ddq=0.014)

                for c, det in self.last_detections.items():
                    if c in target_set:
                        samples[c].append((det.pos.copy(), det.edge))

                if leg_i == 1 and all(len(samples[c]) >= 4 for c in target_set):
                    break
            if all(len(samples[c]) >= 4 for c in target_set):
                break

        for st in range(8):
            self._step_physics(np.zeros(NUM_DOF), self.env.grip_open, update_vision=(st == 0), max_dq=0.05, max_ddq=0.014)

        found: dict[str, tuple[np.ndarray, float]] = {}
        for c in target_set:
            if len(samples[c]) >= 2:
                pos_med = np.median(np.array([s[0] for s in samples[c]]), axis=0)
                edge_med = float(np.median([s[1] for s in samples[c]]))
                found[c] = (pos_med, edge_med)
        return found

    def retract_smooth(self, z_lift: float = 0.16, steps: int = 30) -> None:
        self.state_text = f"RETRACT ({self.active_color.upper() if self.active_color else ''})"
        xy_hold = self.env._get_pinch_pos()[:2].copy()
        p_des = np.array([xy_hold[0], xy_hold[1], self.env.table_z + z_lift], dtype=float)
        for st in range(steps):
            dq = self._ik_step(p_des, w_ori=0.10, max_dq=0.075)
            self._step_physics(dq, self.env.grip_open, update_vision=(st % 3 == 0), max_dq=0.075, max_ddq=0.015)
            if self.env._get_pinch_pos()[2] >= p_des[2] - 0.012 and st >= 12:
                break

    def sort_cube_continuous(
        self, color: str, est_pos: np.ndarray, est_edge: float, max_steps: int = 300
    ) -> bool:
        self.active_color = color
        self.env.active_color = color
        self.env.cube_half_sizes[color] = 0.5 * est_edge
        self.env.phase = 0
        self.env.phase_timer = 0
        self.env.close_timer = 0
        self.env.lifted = False
        self.env.prev_action = np.zeros(6, dtype=float)

        cube_est = est_pos.copy()
        edge_est = float(est_edge)
        goal_pos = self.env.zone_targets[color]
        release_timer = 0
        slip_count = 0

        for step in range(max_steps):
            q = self.env._get_arm_q()
            p_pinch = self.env._get_pinch_pos()

            if self.env.phase == 0 or (self.env.phase == 1 and self.env.close_timer == 0):
                det = self.last_detections.get(color)
                if det is not None and np.linalg.norm(det.pos[:2] - cube_est[:2]) < 0.085:
                    cube_est = 0.65 * cube_est + 0.35 * det.pos
                    edge_est = 0.75 * edge_est + 0.25 * det.edge
                    self.env.cube_half_sizes[color] = 0.5 * edge_est
            elif self.env.phase == 2:
                gap_mm = self._gripper_gap_mm()
                if self.env.phase_timer > 8 and gap_mm < 7.5 and slip_count < 2:
                    slip_count += 1
                    self.retract_smooth(z_lift=0.19, steps=26)
                    rescan = self.scan_360(needed={color})
                    if color in rescan:
                        cube_est, edge_est = rescan[color]
                        self.env.cube_half_sizes[color] = 0.5 * edge_est
                    self.active_color = color
                    self.env.phase = 0
                    self.env.phase_timer = 0
                    self.env.close_timer = 0
                    self.env.lifted = False
                    continue
                cube_est = p_pinch.copy()
            else:
                cube_est = p_pinch.copy()

            phase_names = ("APPROACH", "GRASP", "TRANSPORT", "RELEASE")
            self.state_text = f"{color.upper()} | {phase_names[min(self.env.phase, 3)]}"

            dq_base, grip_nom = self.env._nominal_controller(q, cube_est, goal_pos)

            if self.env.phase == 3 and (grip_nom == self.env.grip_open or release_timer > 0):
                release_timer += 1
                dq = dq_base * 0.4
                grip_cmd = self.env.grip_open
                self.env.prev_action = np.zeros(6, dtype=float)
            elif self.policy is not None:
                obs = self.env._get_obs(cube_obs_pos=cube_est)
                action, _ = self.policy.predict(obs, deterministic=True)
                action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
                dq = dq_base + action[:5] * 0.12
                grip_cmd = float(np.clip(grip_nom + action[5] * 0.015, 0.0, 0.025))
                self.env.prev_action = action.copy()
            else:
                dq = dq_base
                grip_cmd = grip_nom
                self.env.prev_action = np.zeros(6, dtype=float)

            carrying = self.env.phase == 2
            vis_div = 2 if self.env.phase in (0, 1) else 3
            self._step_physics(
                dq,
                grip_cmd,
                update_vision=(step % vis_div == 0),
                max_dq=0.088 if carrying else 0.095,
                max_ddq=0.018 if carrying else 0.024,
            )

            if release_timer >= 18:
                self.retract_smooth(z_lift=0.16, steps=28)
                return True

        self.retract_smooth(z_lift=0.16, steps=24)
        return False

    def run(self, seed: int = 42) -> None:
        self.env.reset(seed=seed)
        apply_realistic_cube_weights(self.env)
        self.driver.reset()

        true_sizes = {c: 2000.0 * self.env.cube_half_sizes[c] for c in COLORS}
        true_masses = {c: 1000.0 * float(self.env.model.body_mass[self.env.cube_body_ids[c]]) for c in COLORS}
        true_init = {c: self.env._get_cube_pos(c).copy() for c in COLORS}

        detected = self.scan_360()
        print("\n=== Wrist-Cam 360° Scan Results (Zero Ground-Truth Input) ===")
        for c in COLORS:
            if c in detected:
                est_p, est_e = detected[c]
                pos_err = float(np.linalg.norm(est_p[:2] - true_init[c][:2]) * 1000.0)
                size_err = abs(est_e * 1000.0 - true_sizes[c])
                print(
                    f"  {c:6s} | detected=({est_p[0]:+.3f}, {est_p[1]:+.3f}) | "
                    f"xy_err={pos_err:4.1f} mm | est={est_e*1000:4.1f} mm "
                    f"(true={true_sizes[c]:4.1f} mm, {true_masses[c]:5.1f} g, err={size_err:3.1f} mm)"
                )
            else:
                print(f"  {c:6s} | NOT DETECTED in first pass")

        for _ in range(2):
            remaining = [c for c in COLORS if c not in self.sorted_colors]
            if not remaining:
                break
            missing = [c for c in remaining if c not in detected]
            if missing:
                detected.update(self.scan_360(needed=set(missing)))

            while True:
                candidates = [c for c in COLORS if c not in self.sorted_colors and c in detected]
                if not candidates:
                    break
                p_cur = self.env._get_pinch_pos()
                th_cur = float(np.arctan2(p_cur[1], p_cur[0]))
                next_c = min(
                    candidates,
                    key=lambda c: abs(
                        np.arctan2(detected[c][0][1], detected[c][0][0]) - th_cur
                    ),
                )
                est_p, est_e = detected.pop(next_c)
                self.sort_cube_continuous(next_c, est_p, est_e)
                self.sorted_colors.add(next_c)

        self.active_color = None
        self.state_text = "ALL 4 SORTED - HOME"
        p_home = np.array([0.20, 0.0, self.env.table_z + 0.21], dtype=float)
        for st in range(44):
            p_cur = self.env._get_pinch_pos()
            arc_pt, ang_err = self.env._arc_waypoint(p_cur, p_home[:2], p_home[2], max_dth=0.40)
            dq = self._ik_step(arc_pt if ang_err > 0.28 else p_home, w_ori=0.12, max_dq=0.080)
            self._step_physics(dq, self.env.grip_open, update_vision=(st % 3 == 0), max_dq=0.080, max_ddq=0.015)

        print("\n=== Continuous 4-Cube Sort Summary ===")
        n_ok = 0
        for c in COLORS:
            p_final = self.env._get_cube_pos(c)
            goal = self.env.zone_targets[c]
            err_mm = float(np.linalg.norm(p_final[:2] - goal[:2]) * 1000.0)
            in_bin = err_mm < 42.0 and p_final[2] < self.env.table_z + 0.045
            n_ok += int(in_bin)
            print(
                f"  {c:6s} ({true_sizes[c]:4.1f} mm, {true_masses[c]:5.1f} g) | "
                f"in_bin={str(in_bin):5s} | bin_err={err_mm:5.1f} mm"
            )
        print(f"  Total Sorted : {n_ok}/4 | Total Steps: {self.total_steps}")

        if self.render_human:
            time.sleep(1.5)
        self.close()

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            print(f"Saved split-screen demo video -> {self.video_path}")
        if self.show_hud:
            cv2.destroyAllWindows()
        self.cam_renderer.close()
        if self.side_renderer is not None:
            self.side_renderer.close()
        if self.render_human:
            sys.stdout.flush()
            os._exit(0)
        self.env.close()


def parse_args() -> argparse.Namespace:
    default_model = SCRIPT_DIR / "runs" / "phaseB_360_8env" / "best_model.zip"
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["residual", "classical"], default="residual")
    parser.add_argument("--model", type=Path, default=default_model)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--domain-rand", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--no-hud", action="store_true")
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--speed", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "residual" and not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    sorter = WristVisionSorter(
        mode=args.mode,
        model_path=args.model if args.mode == "residual" else None,
        domain_rand=args.domain_rand,
        render_human=args.render,
        show_hud=not args.no_hud,
        video_path=args.video,
        speed=args.speed,
    )
    sorter.run(seed=args.seed)


if __name__ == "__main__":
    main()