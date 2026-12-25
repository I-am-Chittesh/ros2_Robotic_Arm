"""Workspace analysis, DLS damping ablation, and Custom DLS vs. MoveIt KDL benchmark."""

import argparse
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from custom_kin.arm_deets import (
    ACTIVE_JOINTS,
    BASE_FRAME,
    EE_FRAME,
    JOINT_LOWER_LIMITS,
    JOINT_UPPER_LIMITS,
)
from custom_kin.fk import compute_fk, compute_manipulability
from custom_kin.ik import solve_ik


def rotmat_to_quat(R: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert 3x3 rotation matrix to unit quaternion (x, y, z, w) for ROS 2."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=float)
    q /= np.linalg.norm(q)
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def run_workspace_analysis(num_samples: int, out_dir: Path, seed: int = 42) -> None:
    """Sample valid joint space and plot 3D workspace + radial cross-section colored by manipulability."""
    rng = np.random.default_rng(seed)
    qs = rng.uniform(JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS, size=(num_samples, len(ACTIVE_JOINTS)))

    pts = np.zeros((num_samples, 3))
    manips = np.zeros(num_samples)
    for i, q in enumerate(qs):
        pts[i] = compute_fk(q)[:3, 3]
        manips[i] = compute_manipulability(q, position_only=True)

    r_xy = np.hypot(pts[:, 0], pts[:, 1])

    print(f"\n=== Workspace Envelope ({num_samples} valid joint samples) ===")
    print(f"  X range      : [{pts[:, 0].min():.3f}, {pts[:, 0].max():.3f}] m")
    print(f"  Y range      : [{pts[:, 1].min():.3f}, {pts[:, 1].max():.3f}] m")
    print(f"  Z range      : [{pts[:, 2].min():.3f}, {pts[:, 2].max():.3f}] m")
    print(f"  Max radial R : {r_xy.max():.3f} m")
    print(f"  Manipulability: mean={manips.mean():.5f}, max={manips.max():.5f}")

    fig = plt.figure(figsize=(13, 5.5), dpi=160)

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    sc1 = ax1.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=manips, cmap="viridis", s=4, alpha=0.65)
    ax1.set_title("3D Reachable Workspace (Manipulability Heatmap)")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    fig.colorbar(sc1, ax=ax1, shrink=0.65, pad=0.1, label="Yoshikawa w(q)")

    ax2 = fig.add_subplot(1, 2, 2)
    sc2 = ax2.scatter(r_xy, pts[:, 2], c=manips, cmap="viridis", s=5, alpha=0.7)
    ax2.set_title("Radial Cross-Section (Reach vs. Height)")
    ax2.set_xlabel("Radial Distance sqrt(X² + Y²) (m)")
    ax2.set_ylabel("Height Z (m)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    fig.colorbar(sc2, ax=ax2, label="Yoshikawa w(q)")

    plt.tight_layout()
    save_path = out_dir / "workspace_manipulability.png"
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved plot -> {save_path}")


def run_damping_ablation(num_trials: int, out_dir: Path, seed: int = 101) -> None:
    """Sweep DLS damping factor lambda to quantify accuracy, speed, and convergence trade-offs."""
    rng = np.random.default_rng(seed)
    lambdas = [0.001, 0.005, 0.01, 0.05, 0.10, 0.25]

    targets = [
        compute_fk(rng.uniform(JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS))[:3, 3]
        for _ in range(num_trials)
    ]

    success_rates, mean_iters, median_ms = [], [], []

    print(f"\n=== DLS Damping Ablation ({num_trials} reachable poses per lambda) ===")
    print(f"  {'Lambda':<8} {'Success %':<12} {'Mean Iters':<12} {'Median (ms)':<12} {'Mean Err (mm)'}")
    for lam in lambdas:
        sub_rng = np.random.default_rng(seed + 1)
        ok_count = 0
        iters_list, ms_list, err_mm_list = [], [], []
        for target in targets:
            res = solve_ik(target, damping=lam, restarts=4, rng=sub_rng)
            ms_list.append(res.solve_time_ms)
            iters_list.append(res.iterations)
            if res.success:
                ok_count += 1
                err_mm_list.append(res.pos_error_m * 1000.0)

        sr = 100.0 * ok_count / num_trials
        mi = float(np.mean(iters_list))
        mm = float(np.median(ms_list))
        me = float(np.mean(err_mm_list)) if err_mm_list else float("nan")
        success_rates.append(sr)
        mean_iters.append(mi)
        median_ms.append(mm)
        print(f"  {lam:<8.3f} {sr:<12.1f} {mi:<12.1f} {mm:<12.2f} {me:.4f}")

    x_labels = [str(l) for l in lambdas]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=160)

    axes[0].bar(x_labels, success_rates, color="#2a9d8f")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("Success Rate (%)")
    axes[0].set_xlabel("Damping Factor λ")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].plot(x_labels, mean_iters, marker="o", linewidth=2, color="#e76f51")
    axes[1].set_title("Mean Iterations to Converge")
    axes[1].set_xlabel("Damping Factor λ")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    axes[2].plot(x_labels, median_ms, marker="s", linewidth=2, color="#264653")
    axes[2].set_title("Median Solve Latency (ms)")
    axes[2].set_xlabel("Damping Factor λ")
    axes[2].grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    save_path = out_dir / "damping_ablation.png"
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved plot -> {save_path}")


def run_kdl_comparison(num_trials: int, out_dir: Path, ik_link: str, seed: int = 7) -> None:
    """Head-to-head benchmark: Custom DLS IK vs. MoveIt 2 KDL (/compute_ik)."""
    import rclpy
    from rclpy.node import Node
    from builtin_interfaces.msg import Duration
    from moveit_msgs.srv import GetPositionIK

    rclpy.init()
    node = Node("ik_benchmarker")
    client = node.create_client(GetPositionIK, "/compute_ik")

    print("\nWaiting for MoveIt 2 /compute_ik service (launch moveit_gazebo.launch.py first)...")
    if not client.wait_for_service(timeout_sec=10.0):
        print("ERROR: /compute_ik service not available. Start MoveIt 2 first, then rerun with --compare-kdl.")
        node.destroy_node()
        rclpy.shutdown()
        return

    rng = np.random.default_rng(seed)
    q_seeds = rng.uniform(JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS, size=(num_trials, len(ACTIVE_JOINTS)))
    q_targets = rng.uniform(JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS, size=(num_trials, len(ACTIVE_JOINTS)))

    dls_ok, dls_ms, dls_err_mm = [], [], []
    kdl_ok, kdl_ms, kdl_err_mm = [], [], []

    print(f"Running {num_trials} identical reachable-pose trials against MoveIt KDL...")
    for i in range(num_trials):
        T_goal = compute_fk(q_targets[i])
        p_goal = T_goal[:3, 3]
        qx, qy, qz, qw = rotmat_to_quat(T_goal[:3, :3])
        q_seed = q_seeds[i]

        # 1. Custom DLS IK (3D position)
        res = solve_ik(p_goal, q_seed=q_seed, damping=0.05, restarts=6, rng=rng)
        dls_ok.append(res.success)
        dls_ms.append(res.solve_time_ms)
        if res.success:
            dls_err_mm.append(res.pos_error_m * 1000.0)

        # 2. MoveIt 2 KDL (/compute_ik, full reachable 6D pose from FK)
        req = GetPositionIK.Request()
        req.ik_request.group_name = "arm"
        req.ik_request.ik_link_name = ik_link
        req.ik_request.avoid_collisions = False
        req.ik_request.timeout = Duration(sec=0, nanosec=50_000_000)
        req.ik_request.robot_state.joint_state.name = list(ACTIVE_JOINTS)
        req.ik_request.robot_state.joint_state.position = [float(v) for v in q_seed]
        req.ik_request.pose_stamped.header.frame_id = BASE_FRAME
        req.ik_request.pose_stamped.pose.position.x = float(p_goal[0])
        req.ik_request.pose_stamped.pose.position.y = float(p_goal[1])
        req.ik_request.pose_stamped.pose.position.z = float(p_goal[2])
        req.ik_request.pose_stamped.pose.orientation.x = qx
        req.ik_request.pose_stamped.pose.orientation.y = qy
        req.ik_request.pose_stamped.pose.orientation.z = qz
        req.ik_request.pose_stamped.pose.orientation.w = qw

        t0 = time.perf_counter()
        fut = client.call_async(req)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=1.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        kdl_ms.append(elapsed_ms)

        resp = fut.result()
        if resp is not None and resp.error_code.val == 1:
            name_map = dict(zip(resp.solution.joint_state.name, resp.solution.joint_state.position))
            q_kdl = np.array([name_map[j] for j in ACTIVE_JOINTS], dtype=float)
            p_kdl = compute_fk(q_kdl)[:3, 3]
            kdl_ok.append(True)
            kdl_err_mm.append(float(np.linalg.norm(p_kdl - p_goal) * 1000.0))
        else:
            kdl_ok.append(False)

    node.destroy_node()
    rclpy.shutdown()

    def _stats(oks: List[bool], ms: List[float], errs: List[float]) -> Dict[str, float]:
        return {
            "sr": 100.0 * sum(oks) / len(oks),
            "med_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95)),
            "mean_err": float(np.mean(errs)) if errs else float("nan"),
            "max_err": float(np.max(errs)) if errs else float("nan"),
        }

    sd = _stats(dls_ok, dls_ms, dls_err_mm)
    sk = _stats(kdl_ok, kdl_ms, kdl_err_mm)

    print(f"\n=== Benchmark Summary ({num_trials} Reachable Poses) — Paste into README.md ===\n")
    print("| Solver | Mode | Success Rate | Median Latency | P95 Latency | Mean Pos Error | Max Pos Error |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    print(
        f"| **Custom DLS IK (NumPy)** | 3D Position | **{sd['sr']:.1f}%** | {sd['med_ms']:.2f} ms | "
        f"{sd['p95_ms']:.2f} ms | {sd['mean_err']:.4f} mm | {sd['max_err']:.4f} mm |"
    )
    print(
        f"| **MoveIt 2 KDL (`/compute_ik`)** | 6D Pose (ROS Svc) | **{sk['sr']:.1f}%** | {sk['med_ms']:.2f} ms | "
        f"{sk['p95_ms']:.2f} ms | {sk['mean_err']:.4f} mm | {sk['max_err']:.4f} mm |"
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=160)
    labels = ["Custom DLS\n(NumPy)", "MoveIt 2 KDL\n(/compute_ik)"]
    colors = ["#2a9d8f", "#457b9d"]

    axes[0].bar(labels, [sd["sr"], sk["sr"]], color=colors, width=0.5)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_title(f"Convergence Rate (N={num_trials})")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].boxplot([dls_ms, kdl_ms], tick_labels=labels, showfliers=False)
    axes[1].set_ylabel("Latency (ms)")
    axes[1].set_title("Solve Latency Distribution")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    err_series = [dls_err_mm if dls_err_mm else [0.0], kdl_err_mm if kdl_err_mm else [0.0]]
    axes[2].boxplot(err_series, tick_labels=labels, showfliers=False)
    axes[2].set_ylabel("Position Error (mm)")
    axes[2].set_title("Position Accuracy (Successful Solves)")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    save_path = out_dir / "kdl_comparison.png"
    fig.savefig(save_path)
    plt.close(fig)
    print(f"\nSaved comparison chart -> {save_path}")


def main() -> None:
    default_out = Path(__file__).resolve().parent.parent / "plots"
    parser = argparse.ArgumentParser(description="Benchmark custom_kin workspace, DLS ablation, and MoveIt KDL.")
    parser.add_argument("--samples", type=int, default=4000, help="Workspace FK samples (default: 4000)")
    parser.add_argument("--trials", type=int, default=200, help="IK trials for ablation / KDL benchmark (default: 200)")
    parser.add_argument("--compare-kdl", action="store_true", help="Also benchmark against live MoveIt 2 /compute_ik")
    parser.add_argument("--ik-link", type=str, default=EE_FRAME, help=f"Tip link for MoveIt KDL (default: {EE_FRAME})")
    parser.add_argument("--out-dir", type=Path, default=default_out, help="Directory to save PNG plots")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_workspace_analysis(args.samples, args.out_dir)
    run_damping_ablation(args.trials, args.out_dir)
    if args.compare_kdl:
        run_kdl_comparison(args.trials, args.out_dir, ik_link=args.ik_link)


if __name__ == "__main__":
    main()
