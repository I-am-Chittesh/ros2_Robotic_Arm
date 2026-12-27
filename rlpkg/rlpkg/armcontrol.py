import argparse
from pathlib import Path
import queue
import sys
import threading
import time
import cv2
import numpy as np
import rclpy

PKG_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from custom_kin.arm_deets import JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS, NUM_DOF
from rlpkg.benchmark import remove_cube, sample_layout, spawn_cube
from rlpkg.ros2nodes import (
    BGR_COLORS,
    COLORS,
    DEFAULT_WEIGHTS,
    Detection,
    GRIP_CLOSED,
    GRIP_OPEN,
    GazeboArmInterface,
    GazeboZeroShotSorter,
    NumpyResidualPolicy,
    TABLE_Z,
    ZONE_TARGETS,
    _spin_loop,
)


WIN_NAME = "ArmControl - Live Gazebo Commander"
CAM_W, CAM_H = 320, 240
RADAR_W, RADAR_H = 320, 240
RADAR_SCALE = 340.0
BAR_H = 74


class ArmControlCommander:
    def __init__(
        self,
        node: GazeboArmInterface,
        weights_path: Path = DEFAULT_WEIGHTS,
        start_mode: str = "residual",
        rate_hz: float = 25.0,
        pinch_margin: float = 0.0035,
    ) -> None:
        self.node = node
        self.sorter = GazeboZeroShotSorter(
            node=node,
            mode="classical",
            weights_path=weights_path,
            show_hud=False,
            rate_hz=rate_hz,
            pinch_margin=pinch_margin,
        )
        self.policy = NumpyResidualPolicy(weights_path) if weights_path.exists() else None
        self.use_residual = (start_mode == "residual") and (self.policy is not None)

        self.running = True
        self.abort_task = False
        self.manual_mode = False
        self.auto_watch = False
        self.watch_pending = False
        self.last_spawn_wall = 0.0
        self.pending_cmd: tuple | None = None

        self.brush_color = "red"
        self.brush_size_mm = 24
        self.spawn_counter = 0
        self.rng = np.random.default_rng()
        self.tracked_models = [f"cube_{c}" for c in COLORS]
        self.spawned_markers: list[tuple[str, np.ndarray]] = []

        self.cube_map: dict[str, tuple[np.ndarray, float]] = {}
        self.recently_sorted: set[str] = set()
        self.sorted_count = 0
        self.active_color: str | None = None
        self.custom_goal: np.ndarray | None = None
        self.state_text = "READY - CLICK BOARD TO SPAWN"
        self.notice_text = ""
        self.notice_until = 0.0

        self.last_rgb = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
        self.last_detections: dict[str, Detection] = {}

        self.q_hold = self.sorter.q_ready.copy()
        self.grip_hold = GRIP_OPEN
        self.manual_pos = np.array([0.20, 0.0, TABLE_Z + 0.18], dtype=float)

        self.gz_queue: queue.Queue = queue.Queue()
        self.gz_stop = threading.Event()
        self.gz_busy = False
        self.gz_thread = threading.Thread(target=self._gz_worker, daemon=True)
        self.gz_thread.start()

        self.buttons = [
            (8, 246, 52, 272, "RED", "brush_red", BGR_COLORS["red"]),
            (56, 246, 100, 272, "GRN", "brush_green", BGR_COLORS["green"]),
            (104, 246, 148, 272, "BLU", "brush_blue", BGR_COLORS["blue"]),
            (152, 246, 196, 272, "YEL", "brush_yellow", BGR_COLORS["yellow"]),
            (204, 246, 226, 272, "-", "size_down", (95, 105, 120)),
            (276, 246, 298, 272, "+", "size_up", (95, 105, 120)),
            (308, 246, 360, 272, "SCAN", "cmd_scan", (75, 130, 180)),
            (364, 246, 416, 272, "SORT", "cmd_sort_all", (60, 155, 95)),
            (420, 246, 472, 272, "SCAT", "cmd_scatter", (145, 110, 55)),
            (476, 246, 520, 272, "CLR", "cmd_clear", (140, 65, 65)),
            (524, 246, 582, 272, "WATCH", "toggle_watch", (110, 90, 155)),
            (586, 246, 632, 272, "HOME", "cmd_home", (80, 95, 115)),
        ]

        cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN_NAME, self._on_mouse)

    def _set_notice(self, text: str, duration: float = 2.0) -> None:
        self.notice_text = text
        self.notice_until = time.monotonic() + duration

    def _gz_worker(self) -> None:
        while not self.gz_stop.is_set():
            try:
                job = self.gz_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            self.gz_busy = True
            try:
                kind = job[0]
                if kind == "spawn":
                    _, name, color, edge, xyz = job
                    spawn_cube(name, color, edge, xyz)
                elif kind == "clear":
                    _, names = job
                    for name in names:
                        remove_cube(name)
                elif kind == "scatter":
                    _, old_names, new_items = job
                    for name in old_names:
                        remove_cube(name)
                    time.sleep(0.25)
                    for name, color, edge, xyz in new_items:
                        spawn_cube(name, color, edge, xyz)
            finally:
                self.gz_busy = False
                self.gz_queue.task_done()

    def _world_to_radar(self, xy: np.ndarray) -> tuple[int, int]:
        px = int(round(RADAR_W * 0.5 - float(xy[1]) * RADAR_SCALE))
        py = int(round(RADAR_H * 0.5 - float(xy[0]) * RADAR_SCALE))
        return px, py

    def _radar_to_world(self, lx: int, ly: int) -> np.ndarray:
        wx = (RADAR_H * 0.5 - float(ly)) / RADAR_SCALE
        wy = (RADAR_W * 0.5 - float(lx)) / RADAR_SCALE
        return np.array([wx, wy, TABLE_Z + 0.015], dtype=float)

    def _queue_spawn_at(self, xy: np.ndarray) -> None:
        r = float(np.hypot(xy[0], xy[1]))
        if r < 0.155 or r > 0.275:
            self._set_notice("SPAWN INSIDE RING (155-275 mm)")
            return
        for c in COLORS:
            if float(np.linalg.norm(xy - ZONE_TARGETS[c][:2])) < 0.072:
                self._set_notice("TOO CLOSE TO BIN WALL")
                return

        edge = self.brush_size_mm / 1000.0
        xyz = np.array([xy[0], xy[1], TABLE_Z + 0.5 * edge + 0.002], dtype=float)
        self.spawn_counter += 1
        name = f"cube_{self.brush_color}_{self.spawn_counter}"
        self.tracked_models.append(name)
        self.spawned_markers.append((self.brush_color, xy.copy()))
        self.recently_sorted.discard(self.brush_color)
        self.gz_queue.put(("spawn", name, self.brush_color, edge, xyz))
        self.last_spawn_wall = time.monotonic()
        self.watch_pending = True
        self._set_notice(
            f"SPAWNED {self.brush_color.upper()} {self.brush_size_mm}mm ({xy[0]:+.2f},{xy[1]:+.2f})"
        )

    def _queue_clear(self) -> None:
        self.abort_task = True
        self.pending_cmd = None
        self.cube_map.clear()
        self.spawned_markers.clear()
        self.recently_sorted.clear()
        self.custom_goal = None
        self.watch_pending = False
        old_names = list(self.tracked_models)
        self.tracked_models = []
        self.gz_queue.put(("clear", old_names))
        self._set_notice("CLEARED ALL CUBES")

    def _queue_scatter(self) -> None:
        self.abort_task = True
        self.pending_cmd = ("home",)
        self.cube_map.clear()
        self.spawned_markers.clear()
        self.recently_sorted.clear()
        self.custom_goal = None
        old_names = list(self.tracked_models)
        layout = sample_layout(self.rng)
        new_items = []
        new_names = []
        for c in COLORS:
            xyz, edge = layout[c]
            self.spawn_counter += 1
            name = f"cube_{c}_{self.spawn_counter}"
            new_names.append(name)
            new_items.append((name, c, edge, xyz))
            self.spawned_markers.append((c, xyz[:2].copy()))
        self.tracked_models = new_names
        self.gz_queue.put(("scatter", old_names, new_items))
        self.last_spawn_wall = time.monotonic()
        self.watch_pending = True
        self._set_notice("SCATTERED 4 RANDOM CUBES")

    def _trigger_button(self, action_id: str) -> None:
        if action_id.startswith("brush_"):
            self.brush_color = action_id.split("_", 1)[1]
            self._set_notice(f"BRUSH: {self.brush_color.upper()} {self.brush_size_mm}mm")
        elif action_id == "size_down":
            self.brush_size_mm = max(18, self.brush_size_mm - 2)
        elif action_id == "size_up":
            self.brush_size_mm = min(34, self.brush_size_mm + 2)
        elif action_id == "cmd_scan":
            self.manual_mode = False
            self.abort_task = True
            self.pending_cmd = ("scan",)
        elif action_id == "cmd_sort_all":
            self.manual_mode = False
            self.abort_task = True
            self.pending_cmd = ("sort_all",)
        elif action_id == "cmd_scatter":
            self.manual_mode = False
            self._queue_scatter()
        elif action_id == "cmd_clear":
            self._queue_clear()
        elif action_id == "toggle_watch":
            self.auto_watch = not self.auto_watch
            if self.auto_watch and (self.spawned_markers or self.cube_map):
                self.watch_pending = True
                self.last_spawn_wall = time.monotonic() - 0.8
            self._set_notice(f"AUTO-WATCH: {'ON' if self.auto_watch else 'OFF'}")
        elif action_id == "cmd_home":
            self.manual_mode = False
            self.abort_task = True
            self.custom_goal = None
            self.pending_cmd = ("home",)

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if y >= CAM_H:
                for x1, y1, x2, y2, _, action_id, _ in self.buttons:
                    if x1 <= x <= x2 and y1 <= y <= y2:
                        self._trigger_button(action_id)
                        return
                return

            if x < CAM_W:
                for color, det in self.last_detections.items():
                    bx, by, bw, bh = det.bbox
                    if bx - 6 <= x <= bx + bw + 6 and by - 6 <= y <= by + bh + 6:
                        self.cube_map[color] = (det.pos.copy(), det.edge)
                        self.manual_mode = False
                        self.abort_task = True
                        self.pending_cmd = ("sort", color)
                        return
            else:
                pt = self._radar_to_world(x - CAM_W, y)
                self._queue_spawn_at(pt[:2])

        elif event == cv2.EVENT_RBUTTONDOWN and y < CAM_H and x >= CAM_W:
            pt = self._radar_to_world(x - CAM_W, y)
            r = float(np.hypot(pt[0], pt[1]))
            if 0.15 <= r <= 0.28:
                self.custom_goal = pt
                self._set_notice(f"CUSTOM DROP ({pt[0]:+.2f}, {pt[1]:+.2f})")
            else:
                self.custom_goal = None
                self._set_notice("CUSTOM DROP CLEARED")

    def _draw_radar(self) -> np.ndarray:
        panel = np.full((RADAR_H, RADAR_W, 3), (22, 24, 28), dtype=np.uint8)
        cx, cy = RADAR_W // 2, RADAR_H // 2

        cv2.circle(panel, (cx, cy), int(0.285 * RADAR_SCALE), (52, 58, 68), 1)
        cv2.circle(panel, (cx, cy), int(0.150 * RADAR_SCALE), (52, 58, 68), 1)
        cv2.circle(panel, (cx, cy), 14, (85, 92, 105), -1)

        for c in COLORS:
            bx, by = self._world_to_radar(ZONE_TARGETS[c][:2])
            s = int(0.042 * RADAR_SCALE)
            cv2.rectangle(panel, (bx - s, by - s), (bx + s, by + s), BGR_COLORS[c], 1)

        for c, xy in self.spawned_markers:
            px, py = self._world_to_radar(xy)
            cv2.circle(panel, (px, py), 8, BGR_COLORS[c], 1)

        for c, (pos, _) in self.cube_map.items():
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

        _, q, _, _ = self.node.get_state()
        p_pinch = self.sorter._get_pinch_pos(q)
        ex, ey = self._world_to_radar(p_pinch[:2])
        cv2.line(panel, (cx, cy), (ex, ey), (120, 220, 235), 1)
        cv2.circle(panel, (ex, ey), 4, (120, 220, 235), -1)

        ctrl_tag = "MANUAL" if self.manual_mode else ("RESIDUAL RL" if self.use_residual else "CLASSICAL IK")
        cv2.putText(
            panel,
            f"360 BOARD | {ctrl_tag}",
            (8, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (225, 232, 240),
            1,
            cv2.LINE_AA,
        )

        status_line = f"MAPPED: {len(self.cube_map)}  SORTED: {self.sorted_count}"
        if self.auto_watch:
            status_line += "  [WATCH]"
        cv2.putText(
            panel,
            status_line,
            (8, RADAR_H - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (180, 200, 215),
            1,
            cv2.LINE_AA,
        )
        return panel

    def _draw_hud(self) -> np.ndarray:
        mode_tag = "MAN" if self.manual_mode else ("RL" if self.use_residual else "IK")
        banner = self.notice_text if time.monotonic() < self.notice_until else self.state_text
        cam_bgr = self.sorter.detector.draw_hud(
            self.last_rgb,
            self.last_detections,
            banner,
            self.active_color,
            self.recently_sorted,
            mode_tag=mode_tag,
        )
        radar_bgr = self._draw_radar()
        top = np.hstack([cam_bgr, radar_bgr])

        bar = np.full((BAR_H, CAM_W + RADAR_W, 3), (16, 18, 22), dtype=np.uint8)
        for x1, y1, x2, y2, label, action_id, col in self.buttons:
            by1, by2 = y1 - CAM_H, y2 - CAM_H
            active = (
                (action_id == f"brush_{self.brush_color}")
                or (action_id == "toggle_watch" and self.auto_watch)
            )
            fill = col if active else (34, 38, 46)
            border = (245, 245, 245) if active else col
            cv2.rectangle(bar, (x1, by1), (x2, by2), fill, -1)
            cv2.rectangle(bar, (x1, by1), (x2, by2), border, 2 if active else 1)
            txt_col = (15, 15, 15) if (active and self.brush_color == "yellow" and action_id == "brush_yellow") else (238, 242, 246)
            cv2.putText(
                bar,
                label,
                (x1 + 6, by2 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                txt_col,
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            bar,
            f"{self.brush_size_mm}mm",
            (231, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (225, 232, 240),
            1,
            cv2.LINE_AA,
        )

        if self.manual_mode:
            l1 = "MANUAL JOG: W/S (+/-X)  A/D (+/-Y)  I/K (+/-Z)  SPACE (Grip)  H (Home)  M (Exit)"
            l2 = "L-Click Board: Spawn Cube | N: Scatter | X: Clear | Q/ESC: Quit"
        else:
            l1 = "BOARD: L-Click=Spawn Cube | R-Click=Custom Drop | CAM: L-Click Cube=Pick"
            l2 = "KEYS: [S] Scan [A] SortAll [1-4] R/G/B/Y [N] Scatter [X] Clear [O] Watch [V] RL/IK [M] Manual [C] Stop"

        cv2.putText(bar, l1, (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 210, 235), 1, cv2.LINE_AA)
        cv2.putText(bar, l2, (8, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (205, 215, 225), 1, cv2.LINE_AA)
        return np.vstack([top, bar])

    def _refresh_camera(self, require_new: bool = False) -> tuple[bool, dict[str, Detection]]:
        rgb, depth, r_seq, d_seq = self.node.get_rgbd_with_seq()
        if rgb is None or depth is None:
            return False, self.last_detections
        self.last_rgb = rgb
        if require_new and (r_seq <= self.sorter.last_vis_seq[0] or d_seq <= self.sorter.last_vis_seq[1]):
            return False, self.last_detections

        self.sorter.last_vis_seq = (r_seq, d_seq)
        _, q, _, _ = self.node.get_state()
        cam_pos, cam_rot = self.sorter._get_cam_pose(q)
        dets = self.sorter.detector.detect(rgb, depth, cam_pos, cam_rot, self.sorter.bin_xy_list)
        self.last_detections = dets
        return True, dets

    def _poll_ui(self) -> int:
        cv2.imshow(WIN_NAME, self._draw_hud())
        key = cv2.waitKey(1) & 0xFF
        if key == 255:
            return -1

        if key in (27, ord("q"), ord("Q")):
            self.running = False
            self.abort_task = True
        elif key in (ord("m"), ord("M")):
            self.manual_mode = not self.manual_mode
            self.abort_task = True
            _, q, _, grip = self.node.get_state()
            self.manual_pos = self.sorter._get_pinch_pos(q)
            self.grip_hold = float(grip[0])
            self.state_text = "MANUAL TELEOP" if self.manual_mode else "READY"
        elif key in (ord("v"), ord("V")):
            if self.policy is not None:
                self.use_residual = not self.use_residual
                self._set_notice(f"MODE: {'RESIDUAL RL' if self.use_residual else 'CLASSICAL IK'}")
        elif key in (ord("o"), ord("O")):
            self._trigger_button("toggle_watch")
        elif key in (ord("n"), ord("N")):
            self._queue_scatter()
        elif key in (ord("x"), ord("X")):
            self._queue_clear()
        elif key == ord("["):
            self._trigger_button("size_down")
        elif key == ord("]"):
            self._trigger_button("size_up")
        elif key in (ord("c"), ord("C")):
            self.manual_mode = False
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

    def _step_control(
        self, dq: np.ndarray, grip_cmd: float, update_vision: bool = False, hold_q: np.ndarray | None = None
    ) -> int:
        _, q, _, _ = self.node.get_state()
        if hold_q is not None:
            self.sorter.q_ref = np.clip(hold_q.copy(), JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)
        else:
            self.sorter.q_ref = 0.75 * self.sorter.q_ref + 0.25 * q + dq
            self.sorter.q_ref = np.clip(self.sorter.q_ref, q - 0.18, q + 0.18)
            self.sorter.q_ref = np.clip(self.sorter.q_ref, JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)

        self.node.send_cmd(self.sorter.q_ref, grip_cmd)
        if update_vision:
            self._refresh_camera(require_new=False)
        key = self._poll_ui()
        self.sorter._sleep_sim_dt(self.sorter.dt)
        return key

    def move_to_joints(self, q_goal: np.ndarray, grip_val: float = GRIP_OPEN, steps: int = 32) -> None:
        _, q0, _, _ = self.node.get_state()
        for i in range(steps):
            if self.abort_task or not self.running:
                return
            u = (i + 1) / steps
            s = 0.5 - 0.5 * np.cos(np.pi * u)
            q_des = q0 + (q_goal - q0) * s
            self._step_control(np.zeros(NUM_DOF), grip_val, update_vision=(i % 4 == 0), hold_q=q_des)
        self.q_hold = self.sorter.q_ref.copy()
        self.grip_hold = grip_val

    def move_home(self) -> None:
        self.active_color = None
        self.state_text = "MOVING HOME"
        self.move_to_joints(self.sorter.q_ready, GRIP_OPEN, steps=32)
        if not self.abort_task:
            self.state_text = "READY - CLICK BOARD TO SPAWN"

    def retract_smooth(self, z_lift: float = 0.16, steps: int = 24) -> None:
        _, q_cur, _, _ = self.node.get_state()
        xy_hold = self.sorter._get_pinch_pos(q_cur)[:2].copy()
        p_des = np.array([xy_hold[0], xy_hold[1], TABLE_Z + z_lift], dtype=float)
        for st in range(steps):
            if self.abort_task or not self.running:
                return
            _, q, _, _ = self.node.get_state()
            dq = self.sorter._ik_step(q, p_des, w_ori=0.10, max_dq=0.090)
            self._step_control(dq, GRIP_OPEN, update_vision=(st % 4 == 0))
            if self.sorter._get_pinch_pos(q)[2] >= p_des[2] - 0.015 and st >= 10:
                break

    def _wait_stationary_frames(self, q_hold: np.ndarray, n_frames: int = 2) -> list[dict[str, Detection]]:
        for _ in range(4):
            if self.abort_task or not self.running:
                return []
            self._step_control(np.zeros(NUM_DOF), GRIP_OPEN, update_vision=False, hold_q=q_hold)

        _, _, r0, d0 = self.node.get_rgbd_with_seq()
        self.sorter.last_vis_seq = (r0, d0)
        captured: list[dict[str, Detection]] = []
        t0 = time.monotonic()

        while len(captured) < n_frames and (time.monotonic() - t0) < 2.2:
            if self.abort_task or not self.running:
                break
            self.node.send_cmd(q_hold, GRIP_OPEN)
            is_new, dets = self._refresh_camera(require_new=True)
            self._poll_ui()
            if is_new:
                captured.append(dets)
            else:
                time.sleep(0.015)
        return captured

    def scan_360(self, needed: set[str] | None = None) -> dict[str, tuple[np.ndarray, float]]:
        self.active_color = None
        target_set = set(COLORS) if needed is None else needed
        samples: dict[str, list[tuple[np.ndarray, float]]] = {c: [] for c in COLORS}

        z_scan = TABLE_Z + 0.225
        r_scan = 0.185
        stops = [-2.75, -1.96, -1.18, -0.39, 0.39, 1.18, 1.96, 2.75]

        _, q_cur, _, _ = self.node.get_state()
        p_cur = self.sorter._get_pinch_pos(q_cur)
        if float(np.arctan2(p_cur[1], p_cur[0])) > 0.0:
            stops = list(reversed(stops))

        for idx, th in enumerate(stops):
            if self.abort_task or not self.running:
                break
            p_tgt = np.array([r_scan * np.cos(th), r_scan * np.sin(th), z_scan], dtype=float)
            self.state_text = f"SCAN {idx + 1}/{len(stops)} ({int(np.rad2deg(th)):+4d} deg)"

            for st in range(36):
                if self.abort_task or not self.running:
                    break
                _, q, _, _ = self.node.get_state()
                p_now = self.sorter._get_pinch_pos(q)
                arc_pt, ang_err = self.sorter._arc_waypoint(p_now, p_tgt[:2], z_scan, max_dth=0.45)
                p_des = arc_pt if ang_err > 0.32 else p_tgt
                dq = self.sorter._ik_step(q, p_des, w_ori=0.16, max_dq=0.095)
                self._step_control(dq, GRIP_OPEN, update_vision=(st % 4 == 0))
                if np.linalg.norm(self.sorter._get_pinch_pos(q) - p_tgt) < 0.016 and st >= 8:
                    break

            frames = self._wait_stationary_frames(self.sorter.q_ref, n_frames=2)
            for dets in frames:
                for c, det in dets.items():
                    if c in target_set:
                        samples[c].append((det.pos.copy(), det.edge))

            if needed is not None and all(len(samples[c]) >= 2 for c in target_set):
                break

        found: dict[str, tuple[np.ndarray, float]] = {}
        for c in target_set:
            if len(samples[c]) >= 2:
                found[c] = (
                    np.median(np.array([s[0] for s in samples[c]]), axis=0),
                    float(np.median([s[1] for s in samples[c]])),
                )
                self.cube_map[c] = found[c]
            elif needed is None:
                self.cube_map.pop(c, None)

        self.spawned_markers.clear()
        self.q_hold = self.sorter.q_ref.copy()
        self.grip_hold = GRIP_OPEN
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
        self.sorter.cube_half_sizes[color] = 0.5 * est_edge
        self.sorter.phase = 0
        self.sorter.phase_timer = 0
        self.sorter.close_timer = 0
        self.sorter.lifted = False
        self.sorter.prev_action = np.zeros(6, dtype=float)
        self.sorter.prev_q = None
        self.sorter.prev_q_t = None
        self.sorter.qd_filt = np.zeros(NUM_DOF, dtype=float)

        cube_est = est_pos.copy()
        edge_est = float(est_edge)
        goal_pos = ZONE_TARGETS[color] if custom_goal is None else custom_goal.copy()
        release_timer = 0
        completed = False

        for step in range(max_steps):
            if self.abort_task or not self.running:
                break
            _, q, qd_msg, grip = self.node.get_state()
            qd = self.sorter._get_clean_qd(q, qd_msg)
            p_pinch = self.sorter._get_pinch_pos(q)

            if self.sorter.phase == 0 and np.linalg.norm(qd) < 0.40:
                is_new, dets = self._refresh_camera(require_new=True)
                if is_new:
                    det = dets.get(color)
                    if det is not None and np.linalg.norm(det.pos[:2] - cube_est[:2]) < 0.065:
                        cube_est = 0.70 * cube_est + 0.30 * det.pos
                        edge_est = 0.80 * edge_est + 0.20 * det.edge
                        self.sorter.cube_half_sizes[color] = 0.5 * edge_est
                        self.cube_map[color] = (cube_est.copy(), edge_est)
            elif self.sorter.phase >= 2:
                cube_est = p_pinch.copy()

            phase_names = ("APPROACH", "GRASP", "TRANSPORT", "RELEASE")
            dst = "CUSTOM" if custom_goal is not None else "BIN"
            self.state_text = f"{color.upper()}->{dst} | {phase_names[min(self.sorter.phase, 3)]}"

            dq_base, grip_nom = self.sorter._nominal_controller(q, cube_est, goal_pos, color)

            if self.sorter.phase == 3 and (grip_nom == GRIP_OPEN or release_timer > 0):
                release_timer += 1
                dq = dq_base
                grip_cmd = GRIP_OPEN
                self.sorter.prev_action = np.zeros(6, dtype=float)
            elif self.use_residual and self.policy is not None:
                obs = self.sorter._build_obs(q, qd, grip, cube_est, goal_pos)
                action = self.policy.predict(obs)
                dq = dq_base + action[:5] * 0.12
                grip_cmd = float(np.clip(grip_nom + action[5] * 0.015, 0.0, 0.025))
                self.sorter.prev_action = action.copy()
            else:
                dq = dq_base
                grip_cmd = grip_nom
                self.sorter.prev_action = np.zeros(6, dtype=float)

            if grip_cmd < 0.015 and self.sorter.phase in (1, 2):
                grip_pinch = float(
                    np.clip(0.5 * (edge_est - 0.0013) - self.sorter.pinch_margin, 0.0, 0.022)
                )
                grip_cmd = max(grip_cmd, grip_pinch)

            self._step_control(dq, grip_cmd, update_vision=(step % 4 == 0))

            if release_timer >= 18:
                completed = True
                self.retract_smooth(z_lift=0.16, steps=24)
                break

        if completed:
            if custom_goal is None:
                self.cube_map.pop(color, None)
                self.recently_sorted.add(color)
                self.sorted_count += 1
            else:
                self.cube_map[color] = (custom_goal.copy(), edge_est)
                self.custom_goal = None

        self.active_color = None
        self.q_hold = self.sorter.q_ref.copy()
        self.grip_hold = GRIP_OPEN
        if not self.abort_task:
            self.state_text = f"{color.upper()} DELIVERED" if completed else f"{color.upper()} TIMEOUT"
        return completed

    def sort_all(self) -> None:
        self.custom_goal = None
        for _ in range(3):
            if self.abort_task or not self.running:
                return
            if not self.cube_map:
                found = self.scan_360()
                if not found:
                    break
            while not self.abort_task and self.running and self.cube_map:
                _, q_cur, _, _ = self.node.get_state()
                p_cur = self.sorter._get_pinch_pos(q_cur)
                th_cur = float(np.arctan2(p_cur[1], p_cur[0]))
                next_c = min(
                    list(self.cube_map.keys()),
                    key=lambda c: abs(np.arctan2(self.cube_map[c][0][1], self.cube_map[c][0][0]) - th_cur),
                )
                ok = self.sort_cube(next_c)
                if not ok:
                    self.cube_map.pop(next_c, None)
            if self.abort_task or not self.running:
                return
            if not self.spawned_markers:
                found_check = self.scan_360()
                if not found_check:
                    break

        self.watch_pending = False
        if not self.abort_task and self.running:
            self.move_home()
            self.state_text = f"ALL SORTED (TOTAL: {self.sorted_count})"

    def _handle_manual_key(self, key: int) -> None:
        step_xy = 0.015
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
            mid = 0.5 * (GRIP_OPEN + GRIP_CLOSED)
            self.grip_hold = GRIP_CLOSED if self.grip_hold >= mid else GRIP_OPEN
        elif key in (ord("h"), ord("H")):
            self.manual_pos = np.array([0.20, 0.0, TABLE_Z + 0.19], dtype=float)
            self.grip_hold = GRIP_OPEN

        r = float(np.hypot(self.manual_pos[0], self.manual_pos[1]))
        if r < 0.145:
            scale = 0.145 / max(r, 1e-6)
            self.manual_pos[0] *= scale
            self.manual_pos[1] *= scale
        elif r > 0.285:
            scale = 0.285 / r
            self.manual_pos[0] *= scale
            self.manual_pos[1] *= scale
        self.manual_pos[2] = float(np.clip(self.manual_pos[2], TABLE_Z + 0.014, TABLE_Z + 0.26))

    def run(self) -> None:
        self.sorter.wait_ready()
        self.move_home()

        step_i = 0
        while self.running:
            if self.pending_cmd is not None:
                cmd = self.pending_cmd
                self.pending_cmd = None
                self.abort_task = False
                if cmd[0] == "scan":
                    self.scan_360()
                elif cmd[0] == "sort_all":
                    self.sort_all()
                elif cmd[0] == "sort":
                    self.sort_cube(cmd[1], custom_goal=self.custom_goal)
                elif cmd[0] == "home":
                    self.move_home()
                continue

            if (
                self.auto_watch
                and self.watch_pending
                and not self.manual_mode
                and not self.gz_busy
                and (time.monotonic() - self.last_spawn_wall) > 1.2
            ):
                self.watch_pending = False
                self.abort_task = False
                self.sort_all()
                continue

            self.abort_task = False
            if self.manual_mode:
                _, q, _, _ = self.node.get_state()
                p_cur = self.sorter._get_pinch_pos(q)
                arc_pt, ang_err = self.sorter._arc_waypoint(
                    p_cur, self.manual_pos[:2], max(self.manual_pos[2], TABLE_Z + 0.12)
                )
                p_des = arc_pt if ang_err > 0.45 else self.manual_pos
                dq = self.sorter._ik_step(q, p_des, w_ori=0.12, max_dq=0.085)
                key = self._step_control(dq, self.grip_hold, update_vision=(step_i % 3 == 0))
                self.q_hold = self.sorter.q_ref.copy()
                if key != -1 and self.manual_mode:
                    self._handle_manual_key(key)
            else:
                self._step_control(
                    np.zeros(NUM_DOF),
                    self.grip_hold,
                    update_vision=(step_i % 3 == 0),
                    hold_q=self.q_hold,
                )
            step_i += 1

        self.close()

    def close(self) -> None:
        self.gz_stop.set()
        self.gz_thread.join(timeout=1.5)
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["residual", "classical"], default="residual")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--rate", type=float, default=25.0)
    parser.add_argument("--pinch-margin", type=float, default=0.0035)
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = GazeboArmInterface()
    stop_ev = threading.Event()
    spin_thread = threading.Thread(target=_spin_loop, args=(node, stop_ev), daemon=True)
    spin_thread.start()

    try:
        app = ArmControlCommander(
            node=node,
            weights_path=args.weights,
            start_mode=args.mode,
            rate_hz=args.rate,
            pinch_margin=args.pinch_margin,
        )
        app.run()
    finally:
        stop_ev.set()
        spin_thread.join(timeout=1.5)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
