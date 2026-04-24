"""Launch the grasp-and-pour demo node against an already-running sim."""
from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    task_params = PathJoinSubstitution([
        FindPackageShare('lite6_pour'), 'config', 'task.yaml',
    ])

    return LaunchDescription([
        Node(
            package='lite6_pour',
            executable='grasp_pour_demo',
            name='grasp_pour_demo',
            output='screen',
            parameters=[task_params],
        ),
    ])
