"""Map recorded Small Screw trajectories into the current board's robot frame."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from .franka_tcp import DESK_FROM_POLICY_AXES
from .relative import vector_to_rotation
from .transforms import compose, inverse, pose, tcp_from_camera


def demo_reference(dataset, board, eye, handheld_urdf):
    metadata = json.loads((dataset / "dataset.json").read_text())
    if (metadata["tcp_pose_frame"], metadata["tag_pose_frame"], metadata["translation"],
            metadata["gripper_observation"]["reference"], metadata["gripper_observation"]["motor_ids"]) != (
            "pico_origin", "tcp", "metres", "dynamixel_absolute", [1, 2, 3, 4]):
        raise ValueError("Expected Pico poses, metric TCP tags and absolute motor radians in ID order")
    offset = 11 * metadata["tag_ids"].index(5)
    camera_from_handheld = inverse(tcp_from_camera(handheld_urdf, "handheld_root"))
    poses, starts, motors, tag_rows = [], [], [], {}
    with np.load(dataset / "episodes.npz", allow_pickle=False) as archive:
        for key in sorted(k for k in archive.files if k.endswith("/state")):
            episode = key.split("/", 1)[0]
            rows = archive[key].astype(float)
            tags = archive[key.removesuffix("state") + "tags"][:, offset:offset + 11]
            hits = np.flatnonzero(tags[:, 9] > .5)
            if episode in tag_rows or not len(hits):
                raise ValueError(f"{episode}: a contiguous trajectory with a visible board tag is required")
            index = int(hits[0])
            tag = (tags[index, :3], vector_to_rotation(tags[index, 3:9], "rot6d")[0])
            demo_camera_from_tag = compose(camera_from_handheld, tag)
            base_from_demo_tcp = compose(board, inverse(compose(eye, demo_camera_from_tag)))
            base_from_pico = compose(base_from_demo_tcp, inverse(pose(rows[index, :7].tolist())))
            xyz, axes = compose(base_from_pico, (rows[:, :3], Rotation.from_quat(rows[:, 3:7])))
            desk = np.c_[xyz, (axes * DESK_FROM_POLICY_AXES.inv()).as_quat()]
            poses.append(desk)
            starts.append(desk[0])
            motors.append(rows[0, 7:])
            tag_rows[episode] = index
    starts = np.asarray(starts)
    mean_rotation = Rotation.from_quat(starts[:, 3:]).mean().as_quat()
    if mean_rotation[np.argmax(np.abs(mean_rotation))] < 0:
        mean_rotation = -mean_rotation
    start = [*starts[:, :3].mean(axis=0).tolist(), *mean_rotation.tolist()]
    return np.concatenate(poses), start, np.degrees(np.mean(motors, axis=0)), tag_rows
