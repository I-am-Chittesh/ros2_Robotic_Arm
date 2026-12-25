"""Live ROS 2 node verifying custom FK equations against /tf ground truth."""

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import tf2_ros

from custom_kin.arm_deets import ACTIVE_JOINTS, BASE_FRAME, EE_FRAME
from custom_kin.fk import compute_fk, compute_manipulability


def quat_to_rotmat(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Convert unit quaternion (x, y, z, w) to 3x3 rotation matrix."""
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])


def rotation_error_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Geodesic angle (degrees) between two 3x3 rotation matrices."""
    trace = np.trace(R_a.T @ R_b)
    cos_angle = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


class FKVerifierNode(Node):
    def __init__(self) -> None:
        super().__init__("fk_verifier")
        self.latest_q = None
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.create_subscription(JointState, "/joint_states", self._joint_cb, 10)
        self.create_timer(1.0, self._check_fk)
        self.get_logger().info(
            f"FK Verifier running. Comparing custom_kin.fk against TF ({BASE_FRAME} -> {EE_FRAME})..."
        )

    def _joint_cb(self, msg: JointState) -> None:
        name_to_pos = dict(zip(msg.name, msg.position))
        if all(j in name_to_pos for j in ACTIVE_JOINTS):
            self.latest_q = np.array([name_to_pos[j] for j in ACTIVE_JOINTS], dtype=float)

    def _check_fk(self) -> None:
        if self.latest_q is None:
            self.get_logger().warn("Waiting for /joint_states with joint1..joint5...")
            return

        try:
            tf_msg = self.tf_buffer.lookup_transform(BASE_FRAME, EE_FRAME, rclpy.time.Time())
        except tf2_ros.TransformException as exc:
            self.get_logger().warn(f"Waiting for TF {BASE_FRAME} -> {EE_FRAME}: {exc}")
            return

        # 1. Custom FK
        T_custom = compute_fk(self.latest_q)
        p_custom = T_custom[:3, 3]
        R_custom = T_custom[:3, :3]

        # 2. Ground truth from ROS 2 /tf
        t = tf_msg.transform.translation
        r = tf_msg.transform.rotation
        p_tf = np.array([t.x, t.y, t.z], dtype=float)
        R_tf = quat_to_rotmat(r.x, r.y, r.z, r.w)

        # 3. Errors & manipulability
        pos_err_mm = float(np.linalg.norm(p_custom - p_tf) * 1000.0)
        rot_err_deg = rotation_error_deg(R_custom, R_tf)
        manip = compute_manipulability(self.latest_q)

        self.get_logger().info(
            f"\n  q (rad)    : {np.round(self.latest_q, 4).tolist()}"
            f"\n  Custom XYZ : {np.round(p_custom, 6).tolist()} m"
            f"\n  ROS TF XYZ : {np.round(p_tf, 6).tolist()} m"
            f"\n  Pos Error  : {pos_err_mm:.4f} mm | Rot Error: {rot_err_deg:.4f} deg | Manipulability: {manip:.5f}"
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FKVerifierNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
