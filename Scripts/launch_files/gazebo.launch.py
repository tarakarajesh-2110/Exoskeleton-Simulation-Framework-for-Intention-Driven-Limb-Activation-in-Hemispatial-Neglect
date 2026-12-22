import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import xacro

def generate_launch_description():
    pkg_share = get_package_share_directory('exoskeleton')
    urdf_path = os.path.join(pkg_share, 'urdf', 'exoskeleton.urdf')
    robot_description = xacro.process_file(urdf_path).toxml()

    # Lets Gazebo Fortress find package://exoskeleton/meshes/...
    ign_resource_path = SetEnvironmentVariable(
        name='IGN_GAZEBO_RESOURCE_PATH',
        value=[os.path.dirname(pkg_share)]
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_ign_gazebo'), 'launch', 'ign_gazebo.launch.py')
        ),
        launch_arguments={'ign_args': '-r empty.sdf'}.items()
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description, 'use_sim_time': True}]
    )

    spawn_entity = Node(
        package='ros_ign_gazebo',
        executable='create',
        arguments=['-topic', 'robot_description', '-name', 'exoskeleton'],
        output='screen'
    )

    clock_bridge = Node(
        package='ros_ign_bridge',
        executable='parameter_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock'],
        output='screen'
    )

    joint_state_broadcaster = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster']
    )

    exo_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['exo_gravity_pd_controller', '--controller-manager', '/controller_manager'],
        parameters=[{'robot_description': robot_description}],
        output='screen'
    )

    # Load controllers only after spawn_entity finishes
    load_controllers_after_spawn = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=spawn_entity,
            on_exit=[joint_state_broadcaster, exo_controller_spawner],
        )
    )

    return LaunchDescription([
        ign_resource_path,
        gazebo,
        robot_state_publisher,
        spawn_entity,
        clock_bridge,
        load_controllers_after_spawn
    ])

