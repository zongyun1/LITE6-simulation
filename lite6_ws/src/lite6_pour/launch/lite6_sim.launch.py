"""Launch Lite6 in Gazebo with MoveIt 2 + RViz.

Thin wrapper over xarm_moveit_config's upstream launcher; pins the arguments
this project expects (Lite6 + gripper) so the task launch file always matches
the simulated robot.
"""
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    add_gripper = LaunchConfiguration('add_gripper')

    # xarm_moveit_config ships a Gazebo+MoveIt launcher parameterized by
    # robot family. We select lite6 and forward gripper selection.
    upstream = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('xarm_moveit_config'),
            'launch',
            'lite6_moveit_gazebo.launch.py',
        ])),
        launch_arguments={
            'add_gripper': add_gripper,
            'no_gui_ctrl': 'false',
        }.items(),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'add_gripper', default_value='true',
            description='Attach the Lite6 gripper end-effector.'),
        upstream,
    ])
