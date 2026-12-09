from setuptools import setup

package_name = "cs577_gripper"

setup(
    name=package_name,
    version="0.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/collect.launch.py", "launch/collect_d405.launch.py"]),
        ("share/" + package_name + "/config", ["config/policy_dataset.yaml"]),
        ("share/" + package_name + "/pico", ["pico/Assets/PicoPoseSender.cs"]),
    ],
    install_requires=["setuptools"],
    maintainer="CS577 Gripper Team",
    maintainer_email="cs577@example.invalid",
    description="Data collection for the CS577 handheld gripper.",
    license="Apache-2.0",
    entry_points={"console_scripts": [
        "sensor_bridge = cs577_gripper.bridge:main",
        "teensy_reader = cs577_gripper.teensy:main",
        "gopro_receiver = cs577_gripper.gopro:main",
        "d405_receiver = cs577_gripper.d405_receiver:main",
        "episode_recorder = cs577_gripper.episode:main",
        "recording_ui = cs577_gripper.recording_ui:main",
        "import_gopro = cs577_gripper.media:main",
        "export_lerobot = cs577_gripper.export_lerobot:main",
        "policy_dataset = cs577_gripper.policy_dataset:main",
        "train_relative = cs577_gripper.train_relative:main",
        "calibrate_dock = cs577_gripper.calibrate:main",
        "camera_calibration = cs577_gripper.camera_calibration:main",
    ]},
)
