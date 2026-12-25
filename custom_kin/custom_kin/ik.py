"""Pure-NumPy Damped Least-Squares (DLS) Inverse Kinematics and Cartesian path planner."""

from dataclasses import dataclass
import time
from typing import List, Optional, Tuple
import numpy as np

from custom_kin.arm_deets import (
    JOINT_LOWER_LIMITS,
    JOINT_UPPER_LIMITS,
    NUM_DOF,
)
from custom_kin.fk import compute_fk, compute_jacobian, compute_manipulability


@dataclass
class IKResult:
    success: bool
    q: np.ndarray
    pos_error_m: float
    iterations: int
    manipulability: float
    solve_time_ms: float


def _dls_single_attempt(
    target_pos: np.ndarray,
    q_init: np.ndarray,
    max_iters: int,
    tol: float,
    damping: float,
    max_step: float,
) -> Tuple[bool, np.ndarray, float, int]:
    """Run one Damped Least-Squares IK attempt from a single starting seed."""
    q = np.clip(np.asarray(q_init, dtype=float).copy(), JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)
    eye3 = np.eye(3)
    err_norm = float("inf")

    for it in range(1, max_iters + 1):
        p_now = compute_fk(q)[:3, 3]
        err = target_pos - p_now
        err_norm = float(np.linalg.norm(err))

        if err_norm < tol:
            return True, q, err_norm, it

        # Top 3x5 position Jacobian J_v
        Jv = compute_jacobian(q)[:3, :]

        # Damped Least-Squares update: dq = Jv^T * (Jv * Jv^T + lambda^2 * I)^-1 * err
        A = Jv @ Jv.T + (damping ** 2) * eye3
        dq = Jv.T @ np.linalg.solve(A, err)

        # Cap single-iteration angular step so solver never overshoots wildly
        step_norm = float(np.linalg.norm(dq))
        if step_norm > max_step:
            dq *= max_step / step_norm

        q = np.clip(q + dq, JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)

    # Final error check after last update
    err_norm = float(np.linalg.norm(target_pos - compute_fk(q)[:3, 3]))
    return (err_norm < tol), q, err_norm, max_iters


def solve_ik(
    target_pos: np.ndarray,
    q_seed: Optional[np.ndarray] = None,
    max_iters: int = 150,
    tol: float = 1e-4,
    damping: float = 0.05,
    max_step: float = 0.25,
    restarts: int = 8,
    rng: Optional[np.random.Generator] = None,
) -> IKResult:
    """
    Solve 3D position IK for ee_link in base_link frame using Damped Least-Squares.

    Starts from `q_seed` first (keeps posture smooth and close to current arm state).
    If stuck on a joint limit or local minimum, retries up to `restarts` random seeds.
    """
    t0 = time.perf_counter()
    target = np.asarray(target_pos, dtype=float).reshape(3)

    if q_seed is None:
        q_seed = 0.5 * (JOINT_LOWER_LIMITS + JOINT_UPPER_LIMITS)
    else:
        q_seed = np.asarray(q_seed, dtype=float).reshape(NUM_DOF)

    if rng is None:
        rng = np.random.default_rng()

    best_q = q_seed.copy()
    best_err = float("inf")
    total_iters = 0

    for attempt in range(restarts + 1):
        seed = q_seed if attempt == 0 else rng.uniform(JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)
        ok, q_sol, err, iters = _dls_single_attempt(
            target, seed, max_iters, tol, damping, max_step
        )
        total_iters += iters

        if err < best_err:
            best_err = err
            best_q = q_sol

        if ok:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return IKResult(
                success=True,
                q=q_sol,
                pos_error_m=err,
                iterations=total_iters,
                manipulability=compute_manipulability(q_sol),
                solve_time_ms=elapsed_ms,
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return IKResult(
        success=False,
        q=best_q,
        pos_error_m=best_err,
        iterations=total_iters,
        manipulability=compute_manipulability(best_q),
        solve_time_ms=elapsed_ms,
    )


def plan_cartesian_path(
    waypoints: np.ndarray,
    q_start: np.ndarray,
    tol: float = 5e-4,
    damping: float = 0.05,
) -> Tuple[bool, List[np.ndarray], float]:
    """
    Solve a continuous sequence of XYZ waypoints by chaining each solution
    as the seed for the next waypoint (prevents sudden arm flips).
    """
    waypoints = np.asarray(waypoints, dtype=float)
    q_curr = np.asarray(q_start, dtype=float).copy()
    trajectory: List[np.ndarray] = []
    max_err_m = 0.0

    for idx, wp in enumerate(waypoints):
        # Allow restarts only on the first point; subsequent points stay smooth
        res = solve_ik(wp, q_seed=q_curr, tol=tol, damping=damping, restarts=(5 if idx == 0 else 0))
        max_err_m = max(max_err_m, res.pos_error_m)
        if not res.success:
            return False, trajectory, max_err_m
        trajectory.append(res.q)
        q_curr = res.q

    return True, trajectory, max_err_m


def generate_circle_waypoints(
    center: Tuple[float, float, float] = (0.22, 0.0, 0.30),
    radius: float = 0.06,
    num_points: int = 40,
) -> np.ndarray:
    """Vertical circle in the YZ plane directly in front of the arm."""
    cx, cy, cz = center
    angles = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=True)
    xs = np.full_like(angles, cx)
    ys = cy + radius * np.cos(angles)
    zs = cz + radius * np.sin(angles)
    return np.column_stack([xs, ys, zs])


def generate_square_waypoints(
    center: Tuple[float, float, float] = (0.22, 0.0, 0.30),
    side: float = 0.10,
    points_per_edge: int = 12,
) -> np.ndarray:
    """Vertical square in the YZ plane directly in front of the arm."""
    cx, cy, cz = center
    h = side / 2.0
    corners = np.array([
        [cx, cy - h, cz - h],
        [cx, cy + h, cz - h],
        [cx, cy + h, cz + h],
        [cx, cy - h, cz + h],
        [cx, cy - h, cz - h],
    ])
    segments = [
        np.linspace(corners[i], corners[i + 1], points_per_edge, endpoint=(i == 3))
        for i in range(4)
    ]
    return np.vstack(segments)


def _self_test() -> None:
    """Test DLS IK on 100 random reachable targets generated via FK."""
    rng = np.random.default_rng(42)
    n_trials = 100
    successes = 0
    errors_mm = []
    times_ms = []

    for _ in range(n_trials):
        q_true = rng.uniform(JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS)
        target_xyz = compute_fk(q_true)[:3, 3]
        res = solve_ik(target_xyz, rng=rng)
        times_ms.append(res.solve_time_ms)
        if res.success:
            successes += 1
            errors_mm.append(res.pos_error_m * 1000.0)

    print(f"DLS IK Self-Test ({n_trials} random reachable poses):")
    print(f"  Success rate : {successes}/{n_trials} ({100.0 * successes / n_trials:.1f}%)")
    print(f"  Mean error   : {np.mean(errors_mm):.4f} mm (max {np.max(errors_mm):.4f} mm)")
    print(f"  Mean latency : {np.mean(times_ms):.2f} ms (median {np.median(times_ms):.2f} ms)")


if __name__ == "__main__":
    _self_test()
