'''
this is the interactive sandbox for the arm
'''

import argparse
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
from cv import BGR_COLORS, Detection, WristCamDetector
from env import ArmPickEnv, COLORS


HUD_WIN = "Wrist-Cam Interactive HUD"
CAM_W, CAM_H = 320, 240
RADAR_W, RADAR_H = 320, 240
RADAR_SCALE = 340.0
FOOTER_H = 40


class InteractiveArmSandbox:
    def __init__(
        self,
        model_path: Path,
        domain_rand: bool = False,
        seed: int = 42,
        delay: float = 0.012,
    ) -> None:
        self.domain_rand = domain_rand
        self.seed = seed
        self.delay = delay
        self.use_residual = True

        self.env = ArmPickEnv(
            mode="residual",
            target_color="all",
            domain_rand=domain_rand,
            variable_size=True,
            render_mode="human",
        )
        self.policy = PPO.load(model_path, device="cpu") if model_path.exists() else None
        if self.policy is None:
            self.use_residual = False

        self.cam_id = self.env.model.camera("wrist_cam").id
        self.fovy = float(self.env.model.cam_fovy[self.cam_id])
        self.cam_renderer = mujoco.Renderer(self.env.model, height=CAM_H, width=CAM_W)
        self.detector = WristCamDetector(width=CAM_W, height=CAM_H, fovy_deg=self.fovy)
        self.p_cam_ee, self.R_cam_ee = self._calibrate_wrist_cam_extrinsics()
        self.bin_xy_list = [self.env.zone_targets[c][:2].copy() for c in COLORS]

        self.cube_map: dict[str, tuple[np.ndarray, float]] = {}
        self.pending_hits: dict[str, list[tuple[np.ndarray, float]]] = {c: [] for c in COLORS}
        self.sorted_colors: set[str] = set()
        self.active_color: str | None = None
        self.custom_goal: np.ndarray | None = None
        self.state_text = "IDLE - PRESS S OR A"
        self.manual_mode = False
        self.running = True
        self.abort_task = False
        self.pending_cmd: tuple | None = None

        self.last_rgb = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
        self.last_depth = np.ones((CAM_H, CAM_W), dtype=np.float32)
        self.last_cam_pos = np.zeros(3, dtype=float)
        self.last_cam_rot = np.eye(3, dtype=float)
        self.last_detections: dict[str, Detection] = {}

        self.last_ee_pos = np.zeros(3, dtype=float)
        self.ee_speed_mms = 0.0
        self.peak_torque_nm = 0.0

        self.q_hold = self.env.q_init.copy()
        self.grip_hold = self.env.grip_open
        self.manual_pos = np.array([0.20, 0.0, self.env.table_z + 0.16], dtype=float)

        self._reset_scene(self.seed)

        cv2.namedWindow(HUD_WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(HUD_WIN, self._on_mouse)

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

    def _reset_scene(self, seed: int) -> None:
        self.env.reset(seed=seed)
        self.cube_map.clear()
        self.pending_hits = {c: [] for c in COLORS}
        self.sorted_colors.clear()
        self.active_color = None
        self.custom_goal = None
        self.q_hold = self.env._get_arm_q()
        self.grip_hold = self.env.grip_open
        self.manual_pos = self.env._get_pinch_pos()
        self.last_ee_pos = self.manual_pos.copy()
        self.ee_speed_mms = 0.0
        self.peak_torque_nm = 0.0
        self.state_text = f"SCATTERED (SEED {seed})"

    def _world_to_radar(self, xy: np.ndarray) -> tuple[int, int]:
        px = int(round(RADAR_W * 0.5 - float(xy[1]) * RADAR_SCALE))
        py = int(round(RADAR_H * 0.5 - float(xy[0]) * RADAR_SCALE))
        return px, py

    def _radar_to_world(self, lx: int, ly: int) -> np.ndarray:
        wx = (RADAR_H * 0.5 - float(ly)) / RADAR_SCALE
        wy = (RADAR_W * 0.5 - float(lx)) / RADAR_SCALE
        return np.array([wx, wy, self.env.table_z + 0.015], dtype=float)

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        if y >= CAM_H:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            if x < CAM_W:
                for color, det in self.last_detections.items():
                    bx, by, bw, bh = det.bbox
                    if bx - 6 <= x <= bx + bw + 6 and by - 6 <= y <= by + bh + 6:
                        self.cube_map[color] = (det.pos.copy(), det.edge)
                        self.pending_hits[color].clear()
                        self.abort_task = True
                        self.pending_cmd = ("sort", color)
                        return
            else:
                pt = self._radar_to_world(x - CAM_W, y)
                best_c, best_d = None, 0.048
                for c, (pos, _) in self.cube_map.items():
                    d = float(np.linalg.norm(pos[:2] - pt[:2]))
                    if d < best_d:
                        best_c, best_d = c, d
                if best_c is not None:
                    self.abort_task = True
                    self.pending_cmd = ("sort", best_c)

        elif event == cv2.EVENT_RBUTTONDOWN:
            if x < CAM_W:
                d = float(self.last_depth[y, x])
                if np.isfinite(d) and 0.04 < d < 0.85:
                    pt_cam = np.array(
                        [
                            self.detector.u_norm[y, x] * d,
                            self.detector.v_norm[y, x] * d,
                            -d,
                        ],
                        dtype=float,
                    )
                    pt_w = pt_cam @ self.last_cam_rot.T + self.last_cam_pos
                    r = float(np.hypot(pt_w[0], pt_w[1]))
                    if 0.15 <= r <= 0.28:
                        self.custom_goal = np.array([pt_w[0], pt_w[1], self.env.table_z + 0.015], dtype=float)
                        self.state_text = f"CUSTOM GOAL ({pt_w[0]:+.2f},{pt_w[1]:+.2f})"
            else:
                pt_w = self._radar_to_world(x - CAM_W, y)
                r = float(np.hypot(pt_w[0], pt_w[1]))
                if 0.15 <= r <= 0.28:
                    self.custom_goal = pt_w
                    self.state_text = f"CUSTOM GOAL ({pt_w[0]:+.2f},{pt_w[1]:+.2f})"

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
        self.last_rgb = rgb
        self.last_depth = depth
        self.last_cam_pos = cam_pos
        self.last_cam_rot = cam_rot
        self.last_detections = dets

        for c in COLORS:
            if c == self.active_color:
                continue
            det = dets.get(c)
            if det is None:
                self.pending_hits[c].clear()
                continue
            if c in self.cube_map:
                old_p, old_e = self.cube_map[c]
                if np.linalg.norm(det.pos[:2] - old_p[:2]) < 0.06:
                    self.cube_map[c] = (0.7 * old_p + 0.3 * det.pos, 0.75 * old_e + 0.25 * det.edge)
                    self.pending_hits[c].clear()
                    continue
            hits = self.pending_hits[c]
            if hits and np.linalg.norm(det.pos[:2] - hits[-1][0][:2]) > 0.05:
                hits.clear()
            hits.append((det.pos.copy(), det.edge))
            if len(hits) >= 3:
                pos_med = np.median(np.array([h[0] for h in hits]), axis=0)
                edge_med = float(np.median([h[1] for h in hits]))
                self.cube_map[c] = (pos_med, edge_med)
                hits.clear()

        return dets

    def _draw_radar(self) -> np.ndarray:
        panel = np.full((RADAR_H, RADAR_W, 3), (22, 24, 28), dtype=np.uint8)
        cx, cy = RADAR_W // 2, RADAR_H // 2

        cv2.circle(panel, (cx, cy), int(0.30 * RADAR_SCALE), (52, 58, 68), 1)
        cv2.circle(panel, (cx, cy), int(0.145 * RADAR_SCALE), (52, 58, 68), 1)
        cv2.circle(panel, (cx, cy), 14, (85, 92, 105), -1)

        for c in COLORS:
            bx, by = self._world_to_radar(self.env.zone_targets[c][:2])
            s = int(0.042 * RADAR_SCALE)
            cv2.rectangle(panel, (bx - s, by - s), (bx + s, by + s), BGR_COLORS[c], 1)

        for c, (pos, edge) in self.cube_map.items():
            px, py = self._world_to_radar(pos[:2])
            cv2.circle(panel, (px, py), 7, BGR_COLORS[c], -1)
            cv2.circle(panel, (px, py), 7, (240, 240, 240), 1)
            cv2.putText(
                panel,
                c[0].upper(),
                (px - 4, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (15, 15, 15),
                1,
                cv2.LINE_AA,
            )

        if self.custom_goal is not None:
            gx, gy = self._world_to_radar(self.custom_goal[:2])
            cv2.drawMarker(panel, (gx, gy), (235, 90, 235), cv2.MARKER_CROSS, 14, 2)

        p_pinch = self.env._get_pinch_pos()
        ex, ey = self._world_to_radar(p_pinch[:2])
        cv2.line(panel, (cx, cy), (ex, ey), (120, 220, 235), 1)
        cv2.circle(panel, (ex, ey), 4, (120, 220, 235), -1)

        ctrl_tag = "RESIDUAL RL" if self.use_residual else "CLASSICAL IK"
        mode_tag = "MANUAL" if self.manual_mode else ctrl_tag
        cv2.putText(
            panel,
            f"360 RADAR | {mode_tag}",
            (8, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (225, 232, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            f"MAP: {len(self.cube_map)}/4  SORTED: {len(self.sorted_colors)}/4",
            (8, RADAR_H - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (180, 195, 210),
            1,
            cv2.LINE_AA,
        )
        return panel

    def _draw_full_hud(self) -> np.ndarray:
        telem = f"LOAD: {self.peak_torque_nm:4.1f} Nm | SPD: {self.ee_speed_mms:5.0f} mm/s"
        cam_bgr = self.detector.draw_hud(
            self.last_rgb,
            self.last_detections,
            self.state_text,
            self.active_color,
            self.sorted_colors,
            telemetry=telem,
        )
        radar_bgr = self._draw_radar()
        top = np.hstack([cam_bgr, radar_bgr])

        footer = np.full((FOOTER_H, CAM_W + RADAR_W, 3), (15, 17, 21), dtype=np.uint8)
        if self.manual_mode:
            l1 = "MANUAL: W/S (+/-X)  A/D (+/-Y)  I/K (+/-Z)  SPACE (Grip)  H (Home)  M (Exit)"
            l2 = "R: Re-scatter cubes  |  Q/ESC: Quit  |  MuJoCo: Ctrl+RightDrag cubes live"
        else:
            l1 = "KEYS: [S] Scan 360  [A] Sort All  [1-4] R/G/B/Y  [M] Manual  [V] RL/IK  [R] Scatter"
            l2 = "MOUSE: Left-Click Cube=Pick | Right-Click Table/Radar=Custom Goal | [C] Cancel [Q] Quit"
        cv2.putText(footer, l1, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 230, 240), 1, cv2.LINE_AA)
        cv2.putText(footer, l2, (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (140, 200, 230), 1, cv2.LINE_AA)
        return np.vstack([top, footer])

    def _poll_ui(self, refresh_hud: bool = True) -> int:
        if self.env.viewer is not None and not self.env.viewer.is_running():
            self.running = False
            self.abort_task = True
            return -1

        if refresh_hud:
            cv2.imshow(HUD_WIN, self._draw_full_hud())
        key = cv2.waitKey(1) & 0xFF
        if key == 255:
            return -1

        if key in (27, ord("q"), ord("Q")):
            self.running = False
            self.abort_task = True
        elif key in (ord("m"), ord("M")):
            self.manual_mode = not self.manual_mode
            self.abort_task = True
            self.manual_pos = self.env._get_pinch_pos()
            self.grip_hold = float(np.mean([self.env.data.qpos[i] for i in self.env.grip_qpos_ids]))
            self.state_text = "MANUAL TELEOP" if self.manual_mode else "IDLE"
        elif key in (ord("v"), ord("V")):
            if self.policy is not None:
                self.use_residual = not self.use_residual
                self.state_text = "CTRL: RESIDUAL RL" if self.use_residual else "CTRL: CLASSICAL IK"
        elif key in (ord("r"), ord("R")):
            self.abort_task = True
            self.pending_cmd = ("scatter",)
        elif key in (ord("c"), ord("C")):
            self.abort_task = True
            self.custom_goal = None
            self.pending_cmd = ("home",)
        elif not self.manual_mode:
            if key in (ord("s"), ord("S")):
                self.abort_task = True
                self.pending_cmd = ("scan",)
            elif key in (ord("a"), ord("A")):
                self.abort_task = True
                self.pending_cmd = ("sort_all",)
            elif key in (ord("h"), ord("H")):
                self.abort_task = True
                self.pending_cmd = ("home",)
            elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                c = COLORS[key - ord("1")]
                self.abort_task = True
                self.pending_cmd = ("sort", c)

        return key

    def _ik_step(self, p_des: np.ndarray, w_ori: float = 0.12, max_dq: float = 0.10) -> np.ndarray:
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
        self, dq: np.ndarray, grip_cmd: float, update_vision: bool = True, hold_q: np.ndarray | None = None
    ) -> int:
        if hold_q is not None:
            self.env.q_ref = hold_q.copy()
        else:
            q = self.env._get_arm_q()
            self.env.q_ref = 0.75 * self.env.q_ref + 0.25 * q + dq
            self.env.q_ref = np.clip(self.env.q_ref, q - 0.18, q + 0.18)
            self.env.q_ref = np.clip(self.env.q_ref, JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)

        ctrl_now = np.concatenate([self.env.q_ref, [grip_cmd, grip_cmd]])
        self.env.cmd_queue.append(ctrl_now)
        ctrl_exec = self.env.cmd_queue.popleft()
        self.env.data.ctrl[:5] = ctrl_exec[:5]
        self.env.data.ctrl[5:7] = ctrl_exec[5:7]

        sub_delay = self.delay / 4.0 if self.delay > 0 else 0.0
        for s in range(self.env.n_substeps):
            mujoco.mj_step(self.env.model, self.env.data)
            if (s + 1) % 5 == 0:
                self.env.render()
                if sub_delay > 0:
                    time.sleep(sub_delay)

        p_now = self.env._get_pinch_pos()
        dt_ctrl = self.env.n_substeps * float(self.env.model.opt.timestep)
        raw_spd = float(np.linalg.norm(p_now - self.last_ee_pos)) / max(dt_ctrl, 1e-6) * 1000.0
        self.ee_speed_mms = 0.70 * self.ee_speed_mms + 0.30 * raw_spd
        self.last_ee_pos = p_now
        raw_tau = float(np.max(np.abs(self.env.data.actuator_force[:5])))
        self.peak_torque_nm = 0.70 * self.peak_torque_nm + 0.30 * raw_tau

        if update_vision:
            self._capture_and_detect()
        return self._poll_ui(refresh_hud=update_vision)

    def _gripper_gap_mm(self) -> float:
        grip_q = float(np.mean([self.env.data.qpos[i] for i in self.env.grip_qpos_ids]))
        return 1.3 + 2000.0 * abs(grip_q - self.env.grip_closed)

    def move_home(self) -> None:
        self.active_color = None
        self.state_text = "MOVING HOME"
        p_home = np.array([0.20, 0.0, self.env.table_z + 0.21], dtype=float)
        for st in range(40):
            if self.abort_task:
                return
            p_cur = self.env._get_pinch_pos()
            arc_pt, ang_err = self.env._arc_waypoint(p_cur, p_home[:2], p_home[2], max_dth=0.45)
            dq = self._ik_step(arc_pt if ang_err > 0.30 else p_home, w_ori=0.12, max_dq=0.095)
            self._step_physics(dq, self.env.grip_open, update_vision=(st % 2 == 0))
            if np.linalg.norm(self.env._get_pinch_pos() - p_home) < 0.015 and st >= 10:
                break
        self.q_hold = self.env._get_arm_q()
        self.grip_hold = self.env.grip_open
        self.state_text = "HOME - READY"

    def retract_smooth(self, z_lift: float = 0.16, steps: int = 24) -> None:
        xy_hold = self.env._get_pinch_pos()[:2].copy()
        p_des = np.array([xy_hold[0], xy_hold[1], self.env.table_z + z_lift], dtype=float)
        for st in range(steps):
            if self.abort_task:
                return
            dq = self._ik_step(p_des, w_ori=0.10, max_dq=0.090)
            self._step_physics(dq, self.env.grip_open, update_vision=(st % 3 == 0))
            if self.env._get_pinch_pos()[2] >= p_des[2] - 0.015 and st >= 10:
                break

    def scan_360(self, needed: set[str] | None = None) -> dict[str, tuple[np.ndarray, float]]:
        self.active_color = None
        target_set = set(COLORS) if needed is None else needed
        samples: dict[str, list[tuple[np.ndarray, float]]] = {c: [] for c in COLORS}

        z_scan = self.env.table_z + 0.225
        r_scan = 0.185
        p_cur = self.env._get_pinch_pos()
        th_cur = float(np.arctan2(p_cur[1], p_cur[0]))
        p_start = np.array([r_scan * np.cos(th_cur), r_scan * np.sin(th_cur), z_scan], dtype=float)

        self.state_text = "SCAN PREP"
        for st in range(28):
            if self.abort_task:
                break
            dq = self._ik_step(p_start, w_ori=0.14, max_dq=0.080)
            self._step_physics(dq, self.env.grip_open, update_vision=(st % 3 == 0))
            if np.linalg.norm(self.env._get_pinch_pos() - p_start) < 0.016 and st >= 8:
                break

        th_first = -2.60 if th_cur <= 0.0 else 2.60
        th_end = -th_first
        legs = [
            (th_cur, th_first, max(16, int(abs(th_first - th_cur) / 0.065))),
            (th_first, th_end, max(50, int(abs(th_end - th_first) / 0.055))),
        ]

        for leg_i, (a0, a1, n_steps) in enumerate(legs):
            if self.abort_task:
                break
            for st in range(n_steps):
                if self.abort_task:
                    break
                u = (st + 1) / n_steps
                s = 0.5 - 0.5 * np.cos(np.pi * u)
                th = a0 + (a1 - a0) * s
                p_des = np.array([r_scan * np.cos(th), r_scan * np.sin(th), z_scan], dtype=float)
                self.state_text = f"SCAN 360 ({int(np.rad2deg(th)):+4d} deg)"
                dq = self._ik_step(p_des, w_ori=0.14, max_dq=0.085)
                self._step_physics(dq, self.env.grip_open, update_vision=(st % 2 == 0))

                for c, det in self.last_detections.items():
                    if c in target_set:
                        samples[c].append((det.pos.copy(), det.edge))

                if leg_i == 1 and all(len(samples[c]) >= 4 for c in target_set):
                    break
            if all(len(samples[c]) >= 4 for c in target_set):
                break

        found: dict[str, tuple[np.ndarray, float]] = {}
        for c in target_set:
            if len(samples[c]) >= 2:
                found[c] = (
                    np.median(np.array([s[0] for s in samples[c]]), axis=0),
                    float(np.median([s[1] for s in samples[c]])),
                )
                self.cube_map[c] = found[c]

        self.q_hold = self.env._get_arm_q()
        self.grip_hold = self.env.grip_open
        if not self.abort_task:
            self.state_text = f"SCAN DONE ({len(self.cube_map)} FOUND)"
        return found

    def sort_cube(self, color: str, custom_goal: np.ndarray | None = None, max_steps: int = 280) -> bool:
        if color not in self.cube_map:
            self.scan_360(needed={color})
            if self.abort_task or color not in self.cube_map:
                self.state_text = f"{color.upper()} NOT FOUND"
                return False

        est_pos, est_edge = self.cube_map[color]
        self.active_color = color
        self.env.active_color = color
        self.env.cube_half_sizes[color] = 0.5 * est_edge
        self.env.phase = 0
        self.env.phase_timer = 0
        self.env.close_timer = 0
        self.env.lifted = False
        self.env.prev_action = np.zeros(6, dtype=float)

        saved_goal = self.env.zone_targets[color].copy()
        if custom_goal is not None:
            self.env.zone_targets[color] = custom_goal.copy()

        cube_est = est_pos.copy()
        edge_est = float(est_edge)
        goal_pos = self.env.zone_targets[color]
        release_timer = 0
        slip_count = 0
        completed = False

        try:
            for step in range(max_steps):
                if self.abort_task:
                    break
                q = self.env._get_arm_q()
                p_pinch = self.env._get_pinch_pos()

                if self.env.phase == 0 or (self.env.phase == 1 and self.env.close_timer == 0):
                    det = self.last_detections.get(color)
                    if det is not None and np.linalg.norm(det.pos[:2] - cube_est[:2]) < 0.085:
                        cube_est = 0.65 * cube_est + 0.35 * det.pos
                        edge_est = 0.75 * edge_est + 0.25 * det.edge
                        self.env.cube_half_sizes[color] = 0.5 * edge_est
                        self.cube_map[color] = (cube_est.copy(), edge_est)
                elif self.env.phase == 2:
                    gap_mm = self._gripper_gap_mm()
                    if self.env.phase_timer > 6 and gap_mm < 7.5 and slip_count < 2:
                        slip_count += 1
                        self.retract_smooth(z_lift=0.19, steps=22)
                        rescan = self.scan_360(needed={color})
                        if self.abort_task:
                            break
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
                dst = "CUSTOM" if custom_goal is not None else "BIN"
                self.state_text = f"{color.upper()}->{dst} | {phase_names[min(self.env.phase, 3)]}"

                dq_base, grip_nom = self.env._nominal_controller(q, cube_est, goal_pos)

                if self.env.phase == 3 and (grip_nom == self.env.grip_open or release_timer > 0):
                    release_timer += 1
                    dq = dq_base
                    grip_cmd = self.env.grip_open
                    self.env.prev_action = np.zeros(6, dtype=float)
                elif self.use_residual and self.policy is not None:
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

                self._step_physics(dq, grip_cmd, update_vision=(step % 2 == 0))

                if release_timer >= 16:
                    completed = True
                    self.retract_smooth(z_lift=0.16, steps=22)
                    break
        finally:
            self.env.zone_targets[color] = saved_goal

        if completed:
            if custom_goal is None:
                self.sorted_colors.add(color)
                self.cube_map.pop(color, None)
            else:
                self.cube_map[color] = (custom_goal.copy(), edge_est)
                self.custom_goal = None
            self.pending_hits[color].clear()

        self.active_color = None
        self.q_hold = self.env._get_arm_q()
        self.grip_hold = self.env.grip_open
        if not self.abort_task:
            self.state_text = f"{color.upper()} DELIVERED" if completed else f"{color.upper()} TIMEOUT"
        return completed

    def sort_all(self) -> None:
        self.custom_goal = None
        for _ in range(2):
            if self.abort_task:
                return
            remaining = [c for c in COLORS if c not in self.sorted_colors]
            if not remaining:
                break
            missing = [c for c in remaining if c not in self.cube_map]
            if missing:
                self.scan_360(needed=set(missing))
            while not self.abort_task:
                candidates = [c for c in COLORS if c not in self.sorted_colors and c in self.cube_map]
                if not candidates:
                    break
                p_cur = self.env._get_pinch_pos()
                th_cur = float(np.arctan2(p_cur[1], p_cur[0]))
                next_c = min(
                    candidates,
                    key=lambda c: abs(np.arctan2(self.cube_map[c][0][1], self.cube_map[c][0][0]) - th_cur),
                )
                self.sort_cube(next_c)
        if not self.abort_task:
            self.move_home()
            self.state_text = f"ALL SORTED ({len(self.sorted_colors)}/4)"

    def _handle_manual_key(self, key: int) -> None:
        step_xy = 0.016
        step_z = 0.012
        if key in (ord("w"), ord("W")):
            self.manual_pos[0] += step_xy
        elif key in (ord("s"), ord("S")):
            self.manual_pos[0] -= step_xy
        elif key in (ord("a"), ord("A")):
            self.manual_pos[1] += step_xy
        elif key in (ord("d"), ord("D")):
            self.manual_pos[1] -= step_xy
        elif key in (ord("i"), ord("I")):
            self.manual_pos[2] += step_z
        elif key in (ord("k"), ord("K")):
            self.manual_pos[2] -= step_z
        elif key == ord(" "):
            mid = 0.5 * (self.env.grip_open + self.env.grip_closed)
            self.grip_hold = self.env.grip_closed if self.grip_hold >= mid else self.env.grip_open
        elif key in (ord("h"), ord("H")):
            self.manual_pos = np.array([0.20, 0.0, self.env.table_z + 0.19], dtype=float)
            self.grip_hold = self.env.grip_open

        r = float(np.hypot(self.manual_pos[0], self.manual_pos[1]))
        if r < 0.145:
            scale = 0.145 / max(r, 1e-6)
            self.manual_pos[0] *= scale
            self.manual_pos[1] *= scale
        elif r > 0.285:
            scale = 0.285 / r
            self.manual_pos[0] *= scale
            self.manual_pos[1] *= scale
        self.manual_pos[2] = float(
            np.clip(self.manual_pos[2], self.env.table_z + 0.012, self.env.table_z + 0.28)
        )

    def run(self) -> None:
        step_i = 0
        while self.running:
            if self.pending_cmd is not None:
                cmd = self.pending_cmd
                self.pending_cmd = None
                self.abort_task = False
                if cmd[0] == "scatter":
                    self.seed += 1
                    self._reset_scene(self.seed)
                elif cmd[0] == "scan":
                    self.scan_360()
                elif cmd[0] == "sort_all":
                    self.sort_all()
                elif cmd[0] == "sort":
                    self.sort_cube(cmd[1], custom_goal=self.custom_goal)
                elif cmd[0] == "home":
                    self.move_home()
                continue

            self.abort_task = False
            if self.manual_mode:
                p_cur = self.env._get_pinch_pos()
                arc_pt, ang_err = self.env._arc_waypoint(
                    p_cur, self.manual_pos[:2], max(self.manual_pos[2], self.env.table_z + 0.12)
                )
                p_des = arc_pt if ang_err > 0.45 else self.manual_pos
                dq = self._ik_step(p_des, w_ori=0.12, max_dq=0.09)
                key = self._step_physics(dq, self.grip_hold, update_vision=(step_i % 2 == 0))
                if key != -1 and self.manual_mode:
                    self._handle_manual_key(key)
            else:
                self._step_physics(
                    np.zeros(NUM_DOF),
                    self.grip_hold,
                    update_vision=(step_i % 3 == 0),
                    hold_q=self.q_hold,
                )
            step_i += 1

        self.close()

    def close(self) -> None:
        cv2.destroyAllWindows()
        self.cam_renderer.close()
        sys.stdout.flush()
        os._exit(0)


def parse_args() -> argparse.Namespace:
    default_model = SCRIPT_DIR / "runs" / "phaseB_360_8env" / "best_model.zip"
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=default_model)
    parser.add_argument("--domain-rand", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delay", type=float, default=0.012)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sandbox = InteractiveArmSandbox(
        model_path=args.model,
        domain_rand=args.domain_rand,
        seed=args.seed,
        delay=args.delay,
    )
    sandbox.run()


if __name__ == "__main__":
    main()