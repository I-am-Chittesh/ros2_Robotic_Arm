"""Pure-NumPy Forward Kinematics, Geometric Jacobian, and Manipulability solver."""

from typing import Dict, List, Tuple
import numpy as np
from custom_kin.arm_deets import KINEMATIC_CHAIN, NUM_DOF


def rpy_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis XYZ (intrinsic ZYX) roll-pitch-yaw -> 3x3 rotation matrix."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def axis_angle_to_rotmat(axis: Tuple[float, float, float], angle: float) -> np.ndarray:
    """Rodrigues' rotation formula for rotating by `angle` (rad) about `axis`."""
    w = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(w)
    if norm < 1e-12:
        raise ValueError("Joint rotation axis cannot be the zero vector.")
    w = w / norm

    wx, wy, wz = w
    K = np.array([
        [0.0, -wz, wy],
        [wz, 0.0, -wx],
        [-wy, wx, 0.0],
    ])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def origin_transform(xyz: Tuple[float, float, float], rpy: Tuple[float, float, float]) -> np.ndarray:
    """Build 4x4 homogeneous transform for a URDF <origin xyz rpy> tag."""
    T = np.eye(4)
    T[:3, :3] = rpy_to_rotmat(*rpy)
    T[:3, 3] = np.asarray(xyz, dtype=float)
    return T


def revolute_transform(axis: Tuple[float, float, float], angle: float) -> np.ndarray:
    """Build 4x4 pure rotation transform for a revolute joint angle."""
    T = np.eye(4)
    T[:3, :3] = axis_angle_to_rotmat(axis, angle)
    return T


def compute_fk_detailed(q: np.ndarray) -> Dict[str, object]:
    """
    Compute full forward kinematics from base_link to ee_link.

    Returns dict with:
      - T_ee: 4x4 homogeneous transform of ee_link in base_link frame
      - position: (3,) ee_link XYZ in meters
      - rotation: (3, 3) ee_link orientation matrix
      - joint_positions: list of five (3,) active joint origins in base_link frame
      - joint_axes: list of five (3,) active joint unit axes in base_link frame
    """
    q = np.asarray(q, dtype=float)
    if q.shape != (NUM_DOF,):
        raise ValueError(f"Expected q of shape ({NUM_DOF},), got {q.shape}")

    T = np.eye(4)
    joint_positions: List[np.ndarray] = []
    joint_axes: List[np.ndarray] = []
    q_idx = 0

    for spec in KINEMATIC_CHAIN:
        # 1. Rigid link offset + frame tilt from URDF <origin>
        T = T @ origin_transform(spec.xyz, spec.rpy)

        if spec.joint_type == "revolute":
            # Joint origin and axis in base_link frame (invariant under rotation about axis)
            axis_local = np.asarray(spec.axis, dtype=float)
            axis_local = axis_local / np.linalg.norm(axis_local)
            joint_positions.append(T[:3, 3].copy())
            joint_axes.append(T[:3, :3] @ axis_local)

            # 2. Apply motor angle rotation about local joint axis
            T = T @ revolute_transform(spec.axis, float(q[q_idx]))
            q_idx += 1

    return {
        "T_ee": T,
        "position": T[:3, 3].copy(),
        "rotation": T[:3, :3].copy(),
        "joint_positions": joint_positions,
        "joint_axes": joint_axes,
    }


def compute_fk(q: np.ndarray) -> np.ndarray:
    """Return 4x4 homogeneous transform T_base_ee(q)."""
    return compute_fk_detailed(q)["T_ee"]


def compute_jacobian(q: np.ndarray) -> np.ndarray:
    """
    Compute the 6x5 Geometric Jacobian J(q) in base_link frame.
      Top 3 rows (J_v): linear velocity of ee_link (m/s per rad/s)
      Bottom 3 rows (J_w): angular velocity of ee_link (rad/s per rad/s)
    """
    fk = compute_fk_detailed(q)
    p_ee = fk["position"]
    J = np.zeros((6, NUM_DOF), dtype=float)

    for i in range(NUM_DOF):
        p_i = fk["joint_positions"][i]
        z_i = fk["joint_axes"][i]
        J[:3, i] = np.cross(z_i, p_ee - p_i)
        J[3:, i] = z_i

    return J


def compute_manipulability(q: np.ndarray, position_only: bool = True) -> float:
    """
    Yoshikawa manipulability index:
      position_only=True  -> sqrt(det(J_v @ J_v.T))  (3D translational dexterity)
      position_only=False -> sqrt(det(J.T @ J))      (full 5-DOF dexterity)
    """
    J = compute_jacobian(q)
    if position_only:
        Jv = J[:3, :]
        val = np.linalg.det(Jv @ Jv.T)
    else:
        val = np.linalg.det(J.T @ J)
    return float(np.sqrt(max(val, 0.0)))


def _self_test() -> None:
    """Verify FK at zero pose and cross-check analytical Jacobian vs finite differences."""
    q_zero = np.zeros(NUM_DOF)
    T0 = compute_fk(q_zero)
    print("Zero-pose ee_link position (m):", np.round(T0[:3, 3], 6))
    print("Zero-pose manipulability (pos):", round(compute_manipulability(q_zero), 6))

    # Numerical finite-difference check on J_v at a non-singular test pose
    q_test = np.array([0.4, -0.3, -0.5, 0.6, 0.25])
    J_ana = compute_jacobian(q_test)[:3, :]
    J_num = np.zeros_like(J_ana)
    eps = 1e-6
    for i in range(NUM_DOF):
        dq = np.zeros(NUM_DOF)
        dq[i] = eps
        p_plus = compute_fk(q_test + dq)[:3, 3]
        p_minus = compute_fk(q_test - dq)[:3, 3]
        J_num[:, i] = (p_plus - p_minus) / (2.0 * eps)

    max_err = float(np.max(np.abs(J_ana - J_num)))
    print(f"Analytical vs Numerical Jacobian max error: {max_err:.3e}")
    assert max_err < 1e-6, "Jacobian finite-difference check failed!"
    print("Self-test PASSED.")


if __name__ == "__main__":
    _self_test()
