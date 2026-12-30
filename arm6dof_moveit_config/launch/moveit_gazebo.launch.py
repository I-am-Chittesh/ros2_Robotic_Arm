'''
moveit file for arm for inital arm in gazebo
'''


import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    pkg_desc = get_package_share_directory('arm6dof_description')
    pkg_moveit = get_package_share_directory('arm6dof_moveit_config')

    urdf_path = os.path.join(pkg_desc, 'urdf', 'arm6dof.urdf.xacro')
    rviz_config = os.path.join(pkg_moveit, 'config', 'moveit.rviz')

    moveit_config = (
        MoveItConfigsBuilder('arm6dof', package_name='arm6dof_moveit_config')
        .robot_description(file_path=urdf_path)
        .robot_description_semantic(file_path='config/arm6dof.srdf')
        .robot_description_kinematics(file_path='config/kinematics.yaml')
        .joint_limits(file_path='config/joint_limits.yaml')
        .trajectory_execution(file_path='config/moveit_controllers.yaml')
        .planning_pipelines(pipelines=['ompl'])
        .to_moveit_configs()
    )

    move_group_node = Node(
        package='moveit_ros_move_group',
        executable='move_group',
        output='screen',
        parameters=[
            moveit_config.to_dict(),
            {
                'use_sim_time': True,
                # Gives Gazebo on WSL2 breathing room if real-time factor dips below 1.0x
                'trajectory_execution.allowed_execution_duration_scaling': 2.0,
                'trajectory_execution.allowed_goal_duration_margin': 1.0,
            },
        ],
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config],
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.planning_pipelines,
            moveit_config.robot_description_kinematics,
            moveit_config.joint_limits,
            {'use_sim_time': True},
        ],
    )

    return LaunchDescription([
        move_group_node,
        rviz_node,
    ])
