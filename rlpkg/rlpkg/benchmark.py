import argparse
from pathlib import Path
import re
import subprocess
import threading
import time
import numpy as np
import rclpy

from rlpkg.ros2nodes import (
    COLORS,
    DEFAULT_WEIGHTS,
    GazeboArmInterface,
    GazeboZeroShotSorter,
    TABLE_Z,
    ZONE_TARGETS,
    _spin_loop,
)


CUBE_RGBA = {
    "red": ("0.90 0.15 0.15 1", "0.95 0.18 0.18 1"),
    "green": ("0.15 0.80 0.24 1", "0.18 0.85 0.26 1"),
    "blue": ("0.15 0.45 0.92 1", "0.18 0.48 0.96 1"),
    "yellow": ("0.92 0.80 0.10 1", "0.96 0.84 0.12 1"),
}


def make_cube_sdf(name: str, color: str, edge: float, xyz: np.ndarray) -> str:
    amb, diff = CUBE_RGBA[color]
    mass = 0.05 * ((edge / 0.024) ** 2)
    inertia = (1.0 / 6.0) * mass * (edge ** 2)
    return (
        f"<?xml version='1.0'?><sdf version='1.9'>"
        f"<model name='{name}'>"
        f"<pose>{xyz[0]:.5f} {xyz[1]:.5f} {xyz[2]:.5f} 0 0 0</pose>"
        f"<link name='link'>"
        f"<inertial><mass>{mass:.5f}</mass>"
        f"<inertia><ixx>{inertia:.7f}</ixx><iyy>{inertia:.7f}</iyy><izz>{inertia:.7f}</izz>"
        f"<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>"
        f"<collision name='col'><geometry><box><size>{edge:.4f} {edge:.4f} {edge:.4f}</size></box></geometry>"
        f"<surface><friction><ode><mu>1.6</mu><mu2>1.6</mu2></ode></friction></surface></collision>"
        f"<visual name='vis'><geometry><box><size>{edge:.4f} {edge:.4f} {edge:.4f}</size></box></geometry>"
        f"<material><ambient>{amb}</ambient><diffuse>{diff}</diffuse><specular>0.06 0.06 0.06 1</specular></material></visual>"
        f"</link></model></sdf>"
    )


def remove_cube(name: str) -> None:
    req = f'name: "{name}" type: MODEL'
    subprocess.run(
        [
            "gz", "service", "-s", "/world/gazeboworld/remove",
            "--reqtype", "gz.msgs.Entity",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "2000",
            "--req", req,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def spawn_cube(name: str, color: str, edge: float, xyz: np.ndarray) -> None:
    sdf = make_cube_sdf(name, color, edge, xyz).replace('"', '\\"')
    req = f'sdf: "{sdf}"'
    subprocess.run(
        [
            "gz", "service", "-s", "/world/gazeboworld/create",
            "--reqtype", "gz.msgs.EntityFactory",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "3000",
            "--req", req,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def sample_layout(rng: np.random.Generator) -> dict[str, tuple[np.ndarray, float]]:
    bin_xy = [ZONE_TARGETS[c][:2] for c in COLORS]
    placed = []
    out = {}
    fallbacks = [0.78, -0.78, -2.35, 2.35]

    for i, c in enumerate(COLORS):
        edge = float(rng.uniform(0.018, 0.034))
        z_spawn = TABLE_Z + 0.5 * edge + 0.002
        for _ in range(80):
            r = float(rng.uniform(0.185, 0.255))
            th = float(rng.uniform(-2.90, 2.90))
            xy = np.array([r * np.cos(th), r * np.sin(th)], dtype=float)
            if any(np.linalg.norm(xy - b) < 0.095 for b in bin_xy):
                continue
            if any(np.linalg.norm(xy - p[:2]) < 0.075 for p in placed):
                continue
            xyz = np.array([xy[0], xy[1], z_spawn], dtype=float)
            placed.append(xyz)
            out[c] = (xyz, edge)
            break
        else:
            th = fallbacks[i]
            xyz = np.array([0.22 * np.cos(th), 0.22 * np.sin(th), z_spawn], dtype=float)
            placed.append(xyz)
            out[c] = (xyz, edge)
    return out


def read_cube_pose_gz(name: str) -> np.ndarray | None:
    res = subprocess.run(
        ["gz", "model", "-m", name, "-p"],
        capture_output=True,
        text=True,
        timeout=3,
        check=False,
    )
    m = re.search(r"\[\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\]", res.stdout)
    if m:
        return np.array([float(m.group(1)), float(m.group(2)), float(m.group(3))], dtype=float)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["residual", "classical"], default="residual")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hud", action="store_true")
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = GazeboArmInterface()
    stop_ev = threading.Event()
    spin_thread = threading.Thread(target=_spin_loop, args=(node, stop_ev), daemon=True)
    spin_thread.start()

    rng = np.random.default_rng(args.seed)
    per_color = {c: [] for c in COLORS}
    all_ok = []
    all_errs = []

    try:
        for t in range(args.trials):
            layout = sample_layout(rng)
            print(f"\n--- Gazebo Zero-Shot Trial {t + 1}/{args.trials} ({args.mode}) ---")
            for c in COLORS:
                remove_cube(f"cube_{c}")
            time.sleep(0.4)
            for c in COLORS:
                xyz, edge = layout[c]
                spawn_cube(f"cube_{c}", c, edge, xyz)
                print(f"  Spawned {c:6s}: ({xyz[0]:+.3f}, {xyz[1]:+.3f}) | size={edge*1000:4.1f} mm")
            time.sleep(0.6)

            sorter = GazeboZeroShotSorter(
                node=node,
                mode=args.mode,
                weights_path=args.weights,
                show_hud=args.hud,
            )
            sorter.run_once()
            time.sleep(0.4)

            for c in COLORS:
                p_final = read_cube_pose_gz(f"cube_{c}")
                goal = ZONE_TARGETS[c]
                if p_final is None:
                    ok, err_mm = False, 999.0
                else:
                    err_mm = float(np.linalg.norm(p_final[:2] - goal[:2]) * 1000.0)
                    ok = bool(err_mm < 45.0 and p_final[2] < TABLE_Z + 0.050)
                per_color[c].append(ok)
                all_ok.append(ok)
                if err_mm < 500.0:
                    all_errs.append(err_mm)
                print(f"  Grade {c:6s} | in_bin={str(ok):5s} | bin_err={err_mm:5.1f} mm")

        total_cubes = len(all_ok)
        print("\n=== Gazebo Harmonic Zero-Shot Benchmark Summary ===")
        print(f"  Mode         : {args.mode} (zero retraining)")
        print(f"  Success Rate : {100.0 * np.mean(all_ok):.1f}% ({sum(all_ok)}/{total_cubes} cubes)")
        for c in COLORS:
            print(f"    - {c:6s}   : {100.0 * np.mean(per_color[c]):5.1f}% ({sum(per_color[c])}/{len(per_color[c])})")
        if all_errs:
            print(f"  Mean Bin Err : {np.mean(all_errs):.1f} mm")
    finally:
        stop_ev.set()
        spin_thread.join(timeout=1.5)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()