import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray

PKG_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from custom_kin.arm_deets import (
    ACTIVE_JOINTS,
    JOINT_LOWER_LIMITS,
    JOINT_UPPER_LIMITS,
    NUM_DOF,
)
from custom_kin.fk import compute_fk, compute_jacobian


COLORS = ("red", "green", "blue", "yellow")
TABLE_Z = -0.020
GRIP_OPEN = 0.025
GRIP_CLOSED = 0.000
TIP_OFFSET_EE = np.array([-0.0007, 0.0, 0.0618], dtype=float)
APPROACH_DIR_EE = TIP_OFFSET_EE / float(np.linalg.norm(TIP_OFFSET_EE))

P_CAM_EE = np.array([0.0, 0.034407, 0.004884], dtype=float)
R_CAM_EE = np.array(
    [
        [-1.0, 0.0, 0.0],
        [0.0, 0.989461, 0.144799],
        [0.0, 0.144799, -0.989461],
    ],
    dtype=float,
)

ZONE_TARGETS = {
    "red": np.array([0.24, 0.00, TABLE_Z + 0.015], dtype=float),
    "green": np.array([0.00, -0.24, TABLE_Z + 0.015], dtype=float),
    "blue": np.array([-0.24, 0.00, TABLE_Z + 0.015], dtype=float),
    "yellow": np.array([0.00, 0.24, TABLE_Z + 0.015], dtype=float),
}

HSV_RANGES = {
    "red": [((0, 95, 50), (10, 255, 255)), ((168, 95, 50), (179, 255, 255))],
    "green": [((38, 80, 50), (88, 255, 255))],
    "blue": [((100, 115, 55), (130, 255, 255))],
    "yellow": [((18, 95, 75), (38, 255, 255))],
}

BGR_COLORS = {
    "red": (45, 45, 235),
    "green": (55, 210, 65),
    "blue": (240, 120, 45),
    "yellow": (30, 215, 245),
}

DEFAULT_WEIGHTS = PKG_ROOT / "weights" / "phaseB_360_policy.npz"


@dataclass
class Detection:
    color: str
    pos: np.ndarray
    edge: float
    bbox: tuple[int, int, int, int]
    area_px: float


class NumpyResidualPolicy:
    def __init__(self, npz_path: Path) -> None:
        if not npz_path.exists():
            raise FileNotFoundError(
                f"Policy weights not found at {npz_path}. Run policyconv.py inside simenv first."
            )
        raw = np.load(npz_path, allow_pickle=False)
        self.n_hidden = int(raw["n_hidden"])
        self.activation = str(raw["activation"])
        self.layers = [(raw[f"w_{i}"], raw[f"b_{i}"]) for i in range(self.n_hidden)]
        self.w_out = raw["w_out"]
        self.b_out = raw["b_out"]

    def predict(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        for w, b in self.layers:
            x = x @ w.T + b
            if self.activation == "Tanh":
                x = np.tanh(x)
            else:
                x = np.maximum(0.0, x)
        return np.clip(x @ self.w_out.T + self.b_out, -1.0, 1.0)


class WristCamDetector:
    def __init__(self, width: int = 320, height: int = 240, fovy_deg: float = 62.0) -> None:
        self.width = width
        self.height = height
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
        bin_xy_list: list[np.ndarray],
        min_area: float = 45.0,
    ) -> dict[str, Detection]:
        finite_depth = np.isfinite(depth) & (depth > 0.04) & (depth < 0.85)
        depth_safe = np.where(finite_depth, depth, 0.0).astype(np.float32)

        pts_cam = np.stack(
            [self.u_norm * depth_safe, self.v_norm * depth_safe, -depth_safe],
            axis=-1,
        )
        pts_world = pts_cam @ cam_rot.T + cam_pos

        z_rel = pts_world[..., 2] - TABLE_Z
        r_xy = np.hypot(pts_world[..., 0], pts_world[..., 1])
        valid_3d = (
            finite_depth
            & (z_rel > 0.005)
            & (z_rel < 0.052)
            & (r_xy > 0.13)
            & (r_xy < 0.315)
        )
        for bx, by in bin_xy_list:
            in_bin = (np.abs(pts_world[..., 0] - bx) < 0.068) & (
                np.abs(pts_world[..., 1] - by) < 0.068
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

            z_pts = pts[:, 2] - TABLE_Z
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
            cz_w = TABLE_Z + 0.5 * edge_est
            x, y, w, h = cv2.boundingRect(largest)
            detections[color] = Detection(
                color=color,
                pos=np.array([cx_w, cy_w, cz_w], dtype=float),
                edge=edge_est,
                bbox=(x, y, w, h),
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
        mode_tag: str,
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
            cv2.putText(
                bgr,
                f"{color.upper()} {det.edge * 1000:.0f}mm",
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
            f"[{mode_tag}] {state_text}",
            (6, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (235, 240, 245),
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


class GazeboArmInterface(Node):
    def __init__(self) -> None:
        super().__init__("rlpkg_sort_node")
        self.lock = threading.Lock()
        self.q = np.zeros(NUM_DOF, dtype=float)
        self.qd = np.zeros(NUM_DOF, dtype=float)
        self.grip = np.array([GRIP_OPEN, GRIP_OPEN], dtype=float)
        self.has_js = False
        self.sim_time: float | None = None

        self.rgb: np.ndarray | None = None
        self.depth: np.ndarray | None = None
        self.rgb_seq = 0
        self.depth_seq = 0
        self.rgb_stamp_s = 0.0
        self.depth_stamp_s = 0.0

        self.arm_pub = self.create_publisher(Float64MultiArray, "/arm_forward_controller/commands", 10)
        self.grip_pub = self.create_publisher(Float64MultiArray, "/gripper_forward_controller/commands", 10)

        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        self.create_subscription(JointState, "/joint_states", self._on_js, 10)
        self.create_subscription(Image, "/wrist_cam/image", self._on_rgb, 5)
        self.create_subscription(Image, "/wrist_cam/depth_image", self._on_depth, 5)

    def _on_clock(self, msg: Clock) -> None:
        t = float(msg.clock.sec) + 1e-9 * float(msg.clock.nanosec)
        with self.lock:
            self.sim_time = t

    def _on_js(self, msg: JointState) -> None:
        name_to_idx = {n: i for i, n in enumerate(msg.name)}
        if not all(j in name_to_idx for j in ACTIVE_JOINTS):
            return
        q_new = np.array([msg.position[name_to_idx[j]] for j in ACTIVE_JOINTS], dtype=float)
        if len(msg.velocity) == len(msg.name):
            qd_new = np.array([msg.velocity[name_to_idx[j]] for j in ACTIVE_JOINTS], dtype=float)
        else:
            qd_new = np.zeros(NUM_DOF, dtype=float)
        gl = float(msg.position[name_to_idx["gripper_joint_left"]]) if "gripper_joint_left" in name_to_idx else 0.0
        gr = float(msg.position[name_to_idx["gripper_joint_right"]]) if "gripper_joint_right" in name_to_idx else gl
        with self.lock:
            self.q = q_new
            self.qd = qd_new
            self.grip = np.array([gl, gr], dtype=float)
            self.has_js = True

    def _on_rgb(self, msg: Image) -> None:
        if msg.height == 0 or msg.width == 0:
            return
        raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        img = raw[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if msg.encoding.lower() == "bgr8" else img.copy()
        stamp = float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)
        with self.lock:
            self.rgb = img
            self.rgb_stamp_s = stamp
            self.rgb_seq += 1

    def _on_depth(self, msg: Image) -> None:
        if msg.height == 0 or msg.width == 0:
            return
        enc = msg.encoding.upper()
        if "32FC1" in enc:
            depth = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()
        elif "16UC1" in enc:
            depth = (
                np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width).astype(np.float32)
                / 1000.0
            )
        else:
            return
        stamp = float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)
        with self.lock:
            self.depth = depth
            self.depth_stamp_s = stamp
            self.depth_seq += 1

    def get_sim_time(self) -> float | None:
        with self.lock:
            return self.sim_time

    def get_state(self) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
        with self.lock:
            return self.has_js, self.q.copy(), self.qd.copy(), self.grip.copy()

    def get_rgbd_with_seq(self) -> tuple[np.ndarray | None, np.ndarray | None, int, int]:
        with self.lock:
            rgb = None if self.rgb is None else self.rgb.copy()
            depth = None if self.depth is None else self.depth.copy()
            return rgb, depth, self.rgb_seq, self.depth_seq

    def send_cmd(self, q_arm: np.ndarray, grip_val: float) -> None:
        m_arm = Float64MultiArray()
        m_arm.data = [float(x) for x in q_arm]
        self.arm_pub.publish(m_arm)

        m_grip = Float64MultiArray()
        m_grip.data = [float(np.clip(grip_val, 0.0, 0.025))]
        self.grip_pub.publish(m_grip)


class GazeboZeroShotSorter:
    def __init__(
        self,
        node: GazeboArmInterface,
        mode: str = "residual",
        weights_path: Path = DEFAULT_WEIGHTS,
        show_hud: bool = True,
        rate_hz: float = 25.0,
        pinch_margin: float = 0.0035,
    ) -> None:
        self.node = node
        self.mode = mode
        self.show_hud = show_hud
        self.dt = 1.0 / rate_hz
        self.pinch_margin = pinch_margin

        self.policy = NumpyResidualPolicy(weights_path) if mode == "residual" else None
        self.detector = WristCamDetector(width=320, height=240, fovy_deg=62.0)
        self.bin_xy_list = [ZONE_TARGETS[c][:2].copy() for c in COLORS]

        self.q_ready = self._solve_ready_joints()
        self.q_ref = self.q_ready.copy()
        self.prev_q: np.ndarray | None = None
        self.prev_q_t: float | None = None
        self.qd_filt = np.zeros(NUM_DOF, dtype=float)

        self.phase = 0
        self.phase_timer = 0
        self.close_timer = 0
        self.lifted = False
        self.grasp_xy = np.array([0.20, 0.0], dtype=float)
        self.prev_action = np.zeros(6, dtype=float)
        self.cube_half_sizes = {c: 0.012 for c in COLORS}

        self.sorted_colors: set[str] = set()
        self.active_color: str | None = None
        self.state_text = "WAITING FOR TOPICS..."
        self.last_detections: dict[str, Detection] = {}
        self.last_vis_seq = (-1, -1)
        self.total_steps = 0

    def _solve_ready_joints(self) -> np.ndarray:
        p_target = np.array([0.20, 0.0, TABLE_Z + 0.21], dtype=float)
        seeds = [
            np.array([0.0, 0.40, -1.00, 0.0, 0.60], dtype=float),
            np.array([0.0, -0.40, 1.00, 0.0, -0.60], dtype=float),
            np.array([0.0, 0.50, 0.50, 0.0, 0.50], dtype=float),
            np.array([0.0, -0.50, -0.50, 0.0, -0.50], dtype=float),
        ]
        best_q = seeds[0].copy()
        best_score = 1e9
        for q0 in seeds:
            q = q0.copy()
            for _ in range(90):
                dq = self._ik_step(q, p_target, w_ori=0.22, max_dq=0.10)
                q = np.clip(q + dq, JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)
            T = compute_fk(q)
            p_pinch = T[:3, 3] + T[:3, :3] @ TIP_OFFSET_EE
            z_tool = T[:3, :3] @ APPROACH_DIR_EE
            pos_err = float(np.linalg.norm(p_pinch - p_target))
            ori_pen = max(0.0, float(z_tool[2]) + 0.92) * 2.0
            score = pos_err + ori_pen
            if score < best_score:
                best_score = score
                best_q = q.copy()
        return best_q

    def _sleep_sim_dt(self, dt_sim: float) -> None:
        t_sim0 = self.node.get_sim_time()
        t_wall0 = time.monotonic()
        if t_sim0 is None:
            time.sleep(dt_sim)
            return
        target = t_sim0 + dt_sim
        while time.monotonic() - t_wall0 < 0.30:
            t_now = self.node.get_sim_time()
            if t_now is not None and t_now >= target:
                return
            time.sleep(0.002)

    def wait_ready(self, timeout_s: float = 20.0) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            has_js, q, _, _ = self.node.get_state()
            rgb, depth, _, _ = self.node.get_rgbd_with_seq()
            if has_js and rgb is not None and depth is not None:
                self.q_ref = q.copy()
                print(
                    f"[ros2nodes] Connected: /joint_states + /wrist_cam RGB {rgb.shape[:2]} & Depth {depth.shape[:2]}"
                )
                return
            time.sleep(0.05)
        raise TimeoutError("Timed out waiting for /joint_states or /wrist_cam/* topics.")

    def _get_pinch_pos(self, q: np.ndarray) -> np.ndarray:
        T_ee = compute_fk(q)
        return (T_ee[:3, 3] + T_ee[:3, :3] @ TIP_OFFSET_EE).copy()

    def _get_cam_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T_ee = compute_fk(q)
        return T_ee[:3, 3] + T_ee[:3, :3] @ P_CAM_EE, T_ee[:3, :3] @ R_CAM_EE

    def _get_clean_qd(self, q: np.ndarray, qd_msg: np.ndarray) -> np.ndarray:
        t_now = self.node.get_sim_time()
        if t_now is None:
            t_now = time.monotonic()
        if self.prev_q is not None and self.prev_q_t is not None:
            dt = t_now - self.prev_q_t
            if dt > 0.005:
                qd_fd = np.clip((q - self.prev_q) / dt, -3.5, 3.5)
                self.qd_filt = 0.55 * self.qd_filt + 0.45 * qd_fd
                self.prev_q = q.copy()
                self.prev_q_t = t_now
                return self.qd_filt.copy()
        self.prev_q = q.copy()
        self.prev_q_t = t_now
        return np.clip(qd_msg, -3.5, 3.5)

    def _arc_waypoint(
        self, p_cur: np.ndarray, tgt_xy: np.ndarray, z_cruise: float, max_dth: float = 0.45
    ) -> tuple[np.ndarray, float]:
        th_cur = float(np.arctan2(p_cur[1], p_cur[0]))
        th_tgt = float(np.arctan2(tgt_xy[1], tgt_xy[0]))
        if abs(th_tgt) > 3.04:
            th_tgt = 3.06 if th_cur >= 0.0 else -3.06
        dth = th_tgt - th_cur
        th_next = th_cur + float(np.clip(dth, -max_dth, max_dth))
        r_tgt = float(np.linalg.norm(tgt_xy))
        r_cur = float(np.linalg.norm(p_cur[:2]))
        r_next = float(np.clip(0.5 * (r_cur + r_tgt), 0.20, 0.25))
        return np.array([r_next * np.cos(th_next), r_next * np.sin(th_next), z_cruise], dtype=float), abs(dth)

    def _ik_step(self, q: np.ndarray, p_des: np.ndarray, w_ori: float = 0.12, max_dq: float = 0.095) -> np.ndarray:
        T_ee = compute_fk(q)
        p_ee = T_ee[:3, 3]
        R_ee = T_ee[:3, :3]
        r_tip = R_ee @ TIP_OFFSET_EE
        p_pinch = p_ee + r_tip
        z_tool = R_ee @ APPROACH_DIR_EE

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

    def _nominal_controller(
        self, q: np.ndarray, cube_pos: np.ndarray, goal_pos: np.ndarray, color: str
    ) -> tuple[np.ndarray, float]:
        T_ee = compute_fk(q)
        p_ee = T_ee[:3, 3]
        R_ee = T_ee[:3, :3]
        r_tip = R_ee @ TIP_OFFSET_EE
        p_pinch = p_ee + r_tip
        z_tool = R_ee @ APPROACH_DIR_EE

        hs = self.cube_half_sizes[color]
        xy_dist = float(np.linalg.norm(p_pinch[:2] - cube_pos[:2]))
        pinch_cube_dist = float(np.linalg.norm(p_pinch - cube_pos))
        goal_xy_dist = float(np.linalg.norm(cube_pos[:2] - goal_pos[:2]))

        self.phase_timer += 1
        w_ori = 0.12
        z_cruise = TABLE_Z + 0.125

        if self.phase == 0:
            grip_des = GRIP_OPEN
            arc_pt, ang_err = self._arc_waypoint(p_pinch, cube_pos[:2], z_cruise)
            if ang_err > 0.35:
                p_des = arc_pt
            else:
                p_des = cube_pos + np.array([0.0, 0.0, hs + 0.055])
                aligned = xy_dist < 0.008 and abs(p_pinch[2] - p_des[2]) < 0.020 and z_tool[2] < -0.78
                timed_ready = self.phase_timer > 65 and xy_dist < 0.013
                if aligned or timed_ready:
                    self.phase = 1
                    self.phase_timer = 0
                    self.close_timer = 0
                    self.lifted = False
        elif self.phase == 1:
            p_des = np.array([cube_pos[0], cube_pos[1], max(cube_pos[2] + 0.002, TABLE_Z + hs + 0.002)])
            at_cube = xy_dist < 0.011 and abs(p_pinch[2] - p_des[2]) < 0.012
            if at_cube or self.close_timer > 0:
                grip_des = GRIP_CLOSED
                self.close_timer += 1
                if self.close_timer >= 14:
                    self.grasp_xy = cube_pos[:2].copy()
                    self.phase = 2
                    self.phase_timer = 0
                    self.lifted = False
            else:
                grip_des = GRIP_OPEN
                if self.phase_timer > 50:
                    self.phase = 0
                    self.phase_timer = 0
        elif self.phase == 2:
            grip_des = GRIP_CLOSED
            w_ori = 0.06
            if pinch_cube_dist > 0.068:
                self.phase = 0
                self.phase_timer = 0
                self.lifted = False
                p_des = cube_pos + np.array([0.0, 0.0, hs + 0.060])
                grip_des = GRIP_OPEN
            elif not self.lifted:
                p_des = np.array([self.grasp_xy[0], self.grasp_xy[1], z_cruise])
                if p_pinch[2] > TABLE_Z + hs + 0.060:
                    self.lifted = True
            else:
                arc_pt, ang_err = self._arc_waypoint(p_pinch, goal_pos[:2], z_cruise)
                if ang_err > 0.35:
                    p_des = arc_pt
                else:
                    p_des = np.array([goal_pos[0], goal_pos[1], TABLE_Z + 0.095])
                    if goal_xy_dist < 0.022:
                        self.phase = 3
                        self.phase_timer = 0
        else:
            p_des = np.array([goal_pos[0], goal_pos[1], TABLE_Z + hs + 0.028])
            ready_drop = p_pinch[2] < TABLE_Z + hs + 0.042 or self.phase_timer > 22
            grip_des = GRIP_OPEN if ready_drop else GRIP_CLOSED

        dq = self._ik_step(q, p_des, w_ori=w_ori, max_dq=0.11)
        return dq, grip_des

    def _build_obs(
        self, q: np.ndarray, qd: np.ndarray, grip: np.ndarray, cube_pos: np.ndarray, goal_pos: np.ndarray
    ) -> np.ndarray:
        p_pinch = self._get_pinch_pos(q)
        phase_oh = np.zeros(4, dtype=float)
        phase_oh[min(self.phase, 3)] = 1.0
        p_pinch_rel = p_pinch - np.array([0.0, 0.0, TABLE_Z])
        grip_obs = np.array([grip[0], grip[0]], dtype=float) if abs(grip[0] - grip[1]) > 0.006 else grip
        return np.concatenate(
            [
                q,
                qd,
                grip_obs,
                p_pinch_rel,
                cube_pos - p_pinch,
                goal_pos - cube_pos,
                [cube_pos[2] - TABLE_Z],
                phase_oh,
                self.prev_action,
            ]
        ).astype(np.float32)

    def _update_vision(self, q: np.ndarray, require_new: bool = False) -> tuple[bool, dict[str, Detection]]:
        rgb, depth, r_seq, d_seq = self.node.get_rgbd_with_seq()
        if rgb is None or depth is None:
            return False, self.last_detections
        if require_new and (r_seq <= self.last_vis_seq[0] or d_seq <= self.last_vis_seq[1]):
            return False, self.last_detections

        self.last_vis_seq = (r_seq, d_seq)
        cam_pos, cam_rot = self._get_cam_pose(q)
        dets = self.detector.detect(rgb, depth, cam_pos, cam_rot, self.bin_xy_list)
        self.last_detections = dets
        if self.show_hud:
            hud = self.detector.draw_hud(
                rgb,
                dets,
                self.state_text,
                self.active_color,
                self.sorted_colors,
                mode_tag="RL" if self.policy is not None else "IK",
            )
            cv2.imshow("ROS 2 Gazebo Wrist-Cam HUD", hud)
            cv2.waitKey(1)
        return True, dets

    def _wait_stationary_frames(self, q_hold: np.ndarray, n_frames: int = 2) -> list[dict[str, Detection]]:
        for _ in range(4):
            self.node.send_cmd(q_hold, GRIP_OPEN)
            self._sleep_sim_dt(self.dt)

        _, _, r0, d0 = self.node.get_rgbd_with_seq()
        self.last_vis_seq = (r0, d0)
        captured: list[dict[str, Detection]] = []
        t0 = time.monotonic()

        while len(captured) < n_frames and (time.monotonic() - t0) < 2.2:
            self.node.send_cmd(q_hold, GRIP_OPEN)
            _, q_now, _, _ = self.node.get_state()
            is_new, dets = self._update_vision(q_now, require_new=True)
            if is_new:
                captured.append(dets)
            else:
                time.sleep(0.015)
        return captured

    def _step_control(self, dq: np.ndarray, grip_cmd: float, update_vision: bool = False) -> None:
        _, q, _, _ = self.node.get_state()
        self.q_ref = 0.75 * self.q_ref + 0.25 * q + dq
        self.q_ref = np.clip(self.q_ref, q - 0.18, q + 0.18)
        self.q_ref = np.clip(self.q_ref, JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)
        self.node.send_cmd(self.q_ref, grip_cmd)
        self.total_steps += 1

        if update_vision:
            self._update_vision(q, require_new=False)

        self._sleep_sim_dt(self.dt)

    def move_to_joints(self, q_goal: np.ndarray, grip_val: float = GRIP_OPEN, steps: int = 35) -> None:
        _, q0, _, _ = self.node.get_state()
        for i in range(steps):
            u = (i + 1) / steps
            s = 0.5 - 0.5 * np.cos(np.pi * u)
            q_des = q0 + (q_goal - q0) * s
            self.q_ref = np.clip(q_des, JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)
            self.node.send_cmd(self.q_ref, grip_val)
            self._sleep_sim_dt(self.dt)

    def scan_360(self, needed: set[str] | None = None) -> dict[str, tuple[np.ndarray, float]]:
        self.active_color = None
        target_set = set(COLORS) if needed is None else needed
        samples: dict[str, list[tuple[np.ndarray, float]]] = {c: [] for c in COLORS}

        z_scan = TABLE_Z + 0.225
        r_scan = 0.185
        stops = [-2.75, -1.96, -1.18, -0.39, 0.39, 1.18, 1.96, 2.75]

        _, q_cur, _, _ = self.node.get_state()
        p_cur = self._get_pinch_pos(q_cur)
        th_cur = float(np.arctan2(p_cur[1], p_cur[0]))
        if th_cur > 0.0:
            stops = list(reversed(stops))

        for idx, th in enumerate(stops):
            p_tgt = np.array([r_scan * np.cos(th), r_scan * np.sin(th), z_scan], dtype=float)
            self.state_text = f"SCAN {idx + 1}/{len(stops)} ({int(np.rad2deg(th)):+4d} deg)"

            for st in range(36):
                _, q, _, _ = self.node.get_state()
                p_now = self._get_pinch_pos(q)
                arc_pt, ang_err = self._arc_waypoint(p_now, p_tgt[:2], z_scan, max_dth=0.45)
                p_des = arc_pt if ang_err > 0.32 else p_tgt
                dq = self._ik_step(q, p_des, w_ori=0.16, max_dq=0.095)
                self._step_control(dq, GRIP_OPEN, update_vision=False)
                if np.linalg.norm(self._get_pinch_pos(q) - p_tgt) < 0.016 and st >= 8:
                    break

            frames = self._wait_stationary_frames(self.q_ref, n_frames=2)
            for dets in frames:
                for c, det in dets.items():
                    if c in target_set:
                        samples[c].append((det.pos.copy(), det.edge))

            if all(len(samples[c]) >= 2 for c in target_set):
                break

        found: dict[str, tuple[np.ndarray, float]] = {}
        for c in target_set:
            if len(samples[c]) >= 2:
                found[c] = (
                    np.median(np.array([s[0] for s in samples[c]]), axis=0),
                    float(np.median([s[1] for s in samples[c]])),
                )
        return found

    def retract_smooth(self, z_lift: float = 0.16, steps: int = 24) -> None:
        _, q_cur, _, _ = self.node.get_state()
        xy_hold = self._get_pinch_pos(q_cur)[:2].copy()
        p_des = np.array([xy_hold[0], xy_hold[1], TABLE_Z + z_lift], dtype=float)
        for st in range(steps):
            _, q, _, _ = self.node.get_state()
            dq = self._ik_step(q, p_des, w_ori=0.10, max_dq=0.090)
            self._step_control(dq, GRIP_OPEN, update_vision=False)
            if self._get_pinch_pos(q)[2] >= p_des[2] - 0.015 and st >= 10:
                break

    def sort_cube(self, color: str, est_pos: np.ndarray, est_edge: float, max_steps: int = 280) -> bool:
        self.active_color = color
        self.cube_half_sizes[color] = 0.5 * est_edge
        self.phase = 0
        self.phase_timer = 0
        self.close_timer = 0
        self.lifted = False
        self.prev_action = np.zeros(6, dtype=float)
        self.prev_q = None
        self.prev_q_t = None
        self.qd_filt = np.zeros(NUM_DOF, dtype=float)

        cube_est = est_pos.copy()
        edge_est = float(est_edge)
        goal_pos = ZONE_TARGETS[color]
        release_timer = 0

        for step in range(max_steps):
            _, q, qd_msg, grip = self.node.get_state()
            qd = self._get_clean_qd(q, qd_msg)
            p_pinch = self._get_pinch_pos(q)

            if self.phase == 0 and np.linalg.norm(qd) < 0.40:
                is_new, dets = self._update_vision(q, require_new=True)
                if is_new:
                    det = dets.get(color)
                    if det is not None and np.linalg.norm(det.pos[:2] - cube_est[:2]) < 0.065:
                        cube_est = 0.70 * cube_est + 0.30 * det.pos
                        edge_est = 0.80 * edge_est + 0.20 * det.edge
                        self.cube_half_sizes[color] = 0.5 * edge_est
            elif self.phase >= 2:
                cube_est = p_pinch.copy()

            phase_names = ("APPROACH", "GRASP", "TRANSPORT", "RELEASE")
            self.state_text = f"{color.upper()} | {phase_names[min(self.phase, 3)]}"

            dq_base, grip_nom = self._nominal_controller(q, cube_est, goal_pos, color)

            if self.phase == 3 and (grip_nom == GRIP_OPEN or release_timer > 0):
                release_timer += 1
                dq = dq_base
                grip_cmd = GRIP_OPEN
                self.prev_action = np.zeros(6, dtype=float)
            elif self.policy is not None:
                obs = self._build_obs(q, qd, grip, cube_est, goal_pos)
                action = self.policy.predict(obs)
                dq = dq_base + action[:5] * 0.12
                grip_cmd = float(np.clip(grip_nom + action[5] * 0.015, 0.0, 0.025))
                self.prev_action = action.copy()
            else:
                dq = dq_base
                grip_cmd = grip_nom
                self.prev_action = np.zeros(6, dtype=float)

            if grip_cmd < 0.015 and self.phase in (1, 2):
                grip_pinch = float(np.clip(0.5 * (edge_est - 0.0013) - self.pinch_margin, 0.0, 0.022))
                grip_cmd = max(grip_cmd, grip_pinch)

            self._step_control(dq, grip_cmd, update_vision=(self.show_hud and step % 4 == 0))

            if release_timer >= 18:
                self.retract_smooth(z_lift=0.16, steps=24)
                return True

        self.retract_smooth(z_lift=0.16, steps=20)
        return False

    def run_once(self) -> dict[str, bool]:
        self.wait_ready()
        self.state_text = "MOVING TO READY"
        self.move_to_joints(self.q_ready, GRIP_OPEN, steps=35)

        detected = self.scan_360()
        print("\n=== Gazebo Wrist-Cam 360° Scan (Zero Ground-Truth Input) ===")
        for c in COLORS:
            if c in detected:
                p, e = detected[c]
                print(f"  {c:6s} | est=({p[0]:+.3f}, {p[1]:+.3f}) | est_size={e*1000:4.1f} mm")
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
                _, q_cur, _, _ = self.node.get_state()
                p_cur = self._get_pinch_pos(q_cur)
                th_cur = float(np.arctan2(p_cur[1], p_cur[0]))
                next_c = min(
                    candidates,
                    key=lambda c: abs(np.arctan2(detected[c][0][1], detected[c][0][0]) - th_cur),
                )
                est_p, est_e = detected.pop(next_c)
                ok = self.sort_cube(next_c, est_p, est_e)
                if ok:
                    self.sorted_colors.add(next_c)

        self.active_color = None
        self.state_text = "ALL SORTED - HOME"
        self.move_to_joints(self.q_ready, GRIP_OPEN, steps=30)
        print(f"\n[ros2nodes] Finished pass | mode={self.mode} | steps={self.total_steps}")
        return {c: (c in self.sorted_colors) for c in COLORS}


def _spin_loop(node: Node, stop_ev: threading.Event) -> None:
    while rclpy.ok() and not stop_ev.is_set():
        rclpy.spin_once(node, timeout_sec=0.02)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["residual", "classical"], default="residual")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--no-hud", action="store_true")
    parser.add_argument("--rate", type=float, default=25.0)
    parser.add_argument("--pinch-margin", type=float, default=0.0035)
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = GazeboArmInterface()
    stop_ev = threading.Event()
    spin_thread = threading.Thread(target=_spin_loop, args=(node, stop_ev), daemon=True)
    spin_thread.start()

    try:
        sorter = GazeboZeroShotSorter(
            node=node,
            mode=args.mode,
            weights_path=args.weights,
            show_hud=not args.no_hud,
            rate_hz=args.rate,
            pinch_margin=args.pinch_margin,
        )
        sorter.run_once()
        if not args.no_hud:
            time.sleep(1.0)
    finally:
        if not args.no_hud:
            cv2.destroyAllWindows()
        stop_ev.set()
        spin_thread.join(timeout=1.5)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()