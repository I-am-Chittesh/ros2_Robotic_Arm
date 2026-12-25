"""Direct Gazebo arm controller powered by custom_kin.ik (bypasses MoveIt 2)."""

import argparse
import sys
from typing import List, Optional
import numpy as np

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

from custom_kin.arm_deets import ACTIVE_JOINTS
from custom_kin.fk import compute_fk
from custom_kin.ik import (
    generate_circle_waypoints,
    generate_square_waypoints,
    plan_cartesian_path,
    solve_ik,
)


def _float_to_duration(seconds: float) -> Duration:
    sec = int(seconds)
    nanosec = int(round((seconds - sec) * 1e9))
    return Duration(sec=sec, nanosec=nanosec)


class CustomIKController(Node):
    def __init__(self) -> None:
        super().__init__("custom_ik_controller")
        self.current_q: Optional[np.ndarray] = None
        self.create_subscription(JointState, "/joint_states", self._joint_cb, 10)
        self.arm_client = ActionClient(
            self,
            FollowJointTrajectory,
            "/arm_controller/follow_joint_trajectory",
        )

    def _joint_cb(self, msg: JointState) -> None:
        name_to_pos = dict(zip(msg.name, msg.position))
        if all(j in name_to_pos for j in ACTIVE_JOINTS):
            self.current_q = np.array([name_to_pos[j] for j in ACTIVE_JOINTS], dtype=float)

    def wait_for_ready(self, timeout_sec: float = 10.0) -> bool:
        self.get_logger().info("Waiting for /joint_states and /arm_controller action server...")
        if not self.arm_client.wait_for_server(timeout_sec=timeout_sec):
            self.get_logger().error("Action server /arm_controller/follow_joint_trajectory not available.")
            return False

        deadline = self.get_clock().now().nanoseconds + int(timeout_sec * 1e9)
        while self.current_q is None and self.get_clock().now().nanoseconds < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)

        if self.current_q is None:
            self.get_logger().error("Timed out waiting for /joint_states.")
            return False
        return True

    def send_trajectory(self, q_points: List[np.ndarray], timestamps_sec: List[float]) -> bool:
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(ACTIVE_JOINTS)

        for q_pt, t_sec in zip(q_points, timestamps_sec):
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q_pt]
            pt.time_from_start = _float_to_duration(t_sec)
            goal.trajectory.points.append(pt)

        send_future = self.arm_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()

        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("Trajectory goal was rejected by arm_controller.")
            return False

        self.get_logger().info(
            f"Executing {len(q_points)}-point trajectory ({timestamps_sec[-1]:.1f}s) in Gazebo..."
        )
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)

        # Refresh /joint_states after execution
        for _ in range(5):
            rclpy.spin_once(self, timeout_sec=0.05)

        return True

    def move_to_xyz(self, xyz: np.ndarray, duration_sec: float = 2.5) -> None:
        res = solve_ik(xyz, q_seed=self.current_q)
        if not res.success:
            self.get_logger().error(
                f"IK failed for {np.round(xyz, 4).tolist()} "
                f"(closest error: {res.pos_error_m * 1000:.2f} mm, {res.solve_time_ms:.2f} ms)"
            )
            return

        self.get_logger().info(
            f"IK solved in {res.solve_time_ms:.2f} ms ({res.iterations} iters) | "
            f"solver err: {res.pos_error_m * 1000:.4f} mm | manip: {res.manipulability:.5f}"
        )
        if self.send_trajectory([res.q], [duration_sec]):
            actual_xyz = compute_fk(self.current_q)[:3, 3]
            track_err_mm = float(np.linalg.norm(actual_xyz - xyz) * 1000.0)
            self.get_logger().info(
                f"Done! Target: {np.round(xyz, 4).tolist()} | "
                f"Actual: {np.round(actual_xyz, 4).tolist()} | Gazebo err: {track_err_mm:.3f} mm"
            )

    def run_shape_demo(self, shape: str, total_time: float = 8.0) -> None:
        if shape == "circle":
            waypoints = generate_circle_waypoints(center=(0.22, 0.0, 0.30), radius=0.06, num_points=40)
        else:
            waypoints = generate_square_waypoints(center=(0.22, 0.0, 0.30), side=0.10, points_per_edge=12)

        ok, q_path, max_err_m = plan_cartesian_path(waypoints, q_start=self.current_q)
        if not ok:
            self.get_logger().error(
                f"Cartesian {shape} path failed (max err: {max_err_m * 1000:.2f} mm)."
            )
            return

        self.get_logger().info(
            f"Planned {len(q_path)}-point {shape} path | max IK error: {max_err_m * 1000:.4f} mm"
        )

        # First 2.5s smoothly approaches the start point, then traces the shape
        approach_time = 2.5
        trace_times = np.linspace(approach_time, approach_time + total_time, len(q_path)).tolist()
        self.send_trajectory(q_path, trace_times)
        self.get_logger().info(f"{shape.capitalize()} demo complete!")


def main(args=None) -> None:
    rclpy.init(args=args)
    clean_args = remove_ros_args(sys.argv)[1:]

    parser = argparse.ArgumentParser(description="Control the arm in Gazebo using custom DLS IK.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--xyz", nargs=3, type=float, metavar=("X", "Y", "Z"), help="Target XYZ in meters")
    group.add_argument("--demo", choices=["circle", "square"], help="Trace a 3D shape in Gazebo")
    parser.add_argument("--time", type=float, default=2.5, help="Duration in seconds (default: 2.5 for xyz, 8.0 for demo)")
    parsed = parser.parse_args(clean_args)

    node = CustomIKController()
    try:
        if node.wait_for_ready():
            if parsed.xyz is not None:
                node.move_to_xyz(np.array(parsed.xyz, dtype=float), duration_sec=parsed.time)
            else:
                dur = 8.0 if parsed.time == 2.5 else parsed.time
                node.run_shape_demo(parsed.demo, total_time=dur)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
