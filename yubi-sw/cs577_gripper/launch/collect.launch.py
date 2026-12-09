from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import AndSubstitution, EqualsSubstitution, LaunchConfiguration, NotEqualsSubstitution, OrSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from cs577_gripper import DEFAULT_OUTPUT_DIR
from cs577_gripper.transforms import urdf_grip_from_vr_controller


def generate_launch_description():
    options = {"bind_address": "127.0.0.1", "port": "5577", "calibration_file": "",
               "teensy_port": "", "gopro_address": "",
               "d405_serial": "", "d405_width": "640", "d405_height": "480", "d405_fps": "30",
               # PICO grip pose -> controller STL frame, from the pico_grip link of handheld_gripper.urdf
               "grip_from_vr_controller": str(urdf_grip_from_vr_controller()),
               "output_dir": DEFAULT_OUTPUT_DIR, "experiment_name": "",
               "start_tag_id": "-1", "start_tag_family": "tag36h11", "start_tag_tolerance": "0.25",
               "required_inputs": "['pico']", "recording_ui": "true"}
    camera_source = LaunchConfiguration("camera_source")
    gopro_enabled = AndSubstitution(EqualsSubstitution(camera_source, "gopro"),
                                    NotEqualsSubstitution(LaunchConfiguration("gopro_address"), ""))
    d405_enabled = EqualsSubstitution(camera_source, "d405")
    return LaunchDescription([
        DeclareLaunchArgument("camera_source", default_value="gopro", choices=["gopro", "d405"]),
        *[DeclareLaunchArgument(key, default_value=value) for key, value in options.items()],
        Node(package="cs577_gripper", executable="sensor_bridge", output="screen", parameters=[{
            "bind_address": ParameterValue(LaunchConfiguration("bind_address"), value_type=str),
            "port": ParameterValue(LaunchConfiguration("port"), value_type=int),
            "calibration_file": ParameterValue(LaunchConfiguration("calibration_file"), value_type=str),
            "grip_from_vr_controller": LaunchConfiguration("grip_from_vr_controller"),
        }]),
        Node(package="cs577_gripper", executable="teensy_reader", output="screen",
             condition=IfCondition(NotEqualsSubstitution(LaunchConfiguration("teensy_port"), "")),
             parameters=[{
                 "serial_port": ParameterValue(LaunchConfiguration("teensy_port"), value_type=str),
                 "bridge_address": ParameterValue(LaunchConfiguration("bind_address"), value_type=str),
                 "port": ParameterValue(LaunchConfiguration("port"), value_type=int),
             }]),
        Node(package="cs577_gripper", executable="episode_recorder", output="screen", parameters=[{
            "output_dir": ParameterValue(LaunchConfiguration("output_dir"), value_type=str),
            "experiment_name": ParameterValue(LaunchConfiguration("experiment_name"), value_type=str),
            "required_inputs": LaunchConfiguration("required_inputs"),
            "camera_enabled": ParameterValue(OrSubstitution(gopro_enabled, d405_enabled), value_type=bool),
            "start_tag_id": ParameterValue(LaunchConfiguration("start_tag_id"), value_type=int),
            "start_tag_family": ParameterValue(LaunchConfiguration("start_tag_family"), value_type=str),
            "start_tag_tolerance": ParameterValue(LaunchConfiguration("start_tag_tolerance"), value_type=float),
        }]),
        Node(package="cs577_gripper", executable="recording_ui", output="screen",
             condition=IfCondition(LaunchConfiguration("recording_ui")), parameters=[{
                 "camera_source": ParameterValue(camera_source, value_type=str),
             }]),
        Node(package="cs577_gripper", executable="gopro_receiver", output="screen",
             condition=IfCondition(gopro_enabled), parameters=[{
                 "address": ParameterValue(LaunchConfiguration("gopro_address"), value_type=str),
             }]),
        Node(package="cs577_gripper", executable="d405_receiver", output="screen",
             condition=IfCondition(d405_enabled), parameters=[{
                 "serial": ParameterValue(LaunchConfiguration("d405_serial"), value_type=str),
                 "width": ParameterValue(LaunchConfiguration("d405_width"), value_type=int),
                 "height": ParameterValue(LaunchConfiguration("d405_height"), value_type=int),
                 "fps": ParameterValue(LaunchConfiguration("d405_fps"), value_type=int),
             }]),
    ])
