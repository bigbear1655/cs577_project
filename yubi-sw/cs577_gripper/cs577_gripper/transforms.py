"""Rigid poses in ROS axes. A_from_B maps points expressed in B into A."""

import math
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation


IDENTITY = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def numbers(values, length):
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"expected {length} numbers")
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        raise ValueError("expected finite numbers")
    return values


def pose(values):
    values = numbers(values, 7)
    return values[:3], Rotation.from_quat(values[3:])


def compose(parent, child):
    translation, rotation = parent
    return translation + rotation.apply(child[0]), rotation * child[1]


def inverse(transform):
    xyz, rotation = transform
    inverse_rotation = rotation.inv()
    return inverse_rotation.apply(-np.asarray(xyz)), inverse_rotation


def fixed_chain(model, parent, child):
    """parent_from_child through fixed URDF joints (child must hang below parent)."""
    joints = {j.find("child").get("link"): j for j in model.findall("joint")}
    transform, link = pose(IDENTITY), child
    while link != parent:
        joint = joints.get(link)
        if joint is None:
            raise ValueError(f"URDF link {child} is not below {parent}")
        if joint.get("type") != "fixed":
            raise ValueError(f"URDF joint {joint.get('name')} between {parent} and {child} is not fixed")
        origin = joint.find("origin")
        xyz = [float(v) for v in (origin.get("xyz") or "0 0 0").split()] if origin is not None else [0.0] * 3
        rpy = [float(v) for v in (origin.get("rpy") or "0 0 0").split()] if origin is not None else [0.0] * 3
        transform = compose((xyz, Rotation.from_euler("xyz", rpy)), transform)
        link = joint.find("parent").get("link")
    return transform


def handheld_model():
    from ament_index_python.packages import get_package_share_directory

    share = Path(get_package_share_directory("handheld_gripper_description"))
    return ElementTree.parse(share / "urdf" / "handheld_gripper.urdf")


def handheld_root_from_tcp():
    """The TCP defined by the tcp link of handheld_gripper.urdf, in handheld_root."""
    return fixed_chain(handheld_model(), "handheld_root", "tcp")


def tcp_from_camera(urdf, root):
    """Nominal optical camera pose expressed at the tool TCP."""
    model = ElementTree.parse(urdf).getroot()
    return compose(inverse(fixed_chain(model, root, "tcp")),
                   fixed_chain(model, root, "gopro_optical_frame"))


def urdf_grip_from_vr_controller():
    """[x, y, z, qx, qy, qz, qw] of vr_controller in the PICO pose frame (pico_grip link of the URDF).

    PICO reports the OpenXR grip pose, whose origin and axes differ from the controller STL frame by ~86 deg;
    see hardware/tools/pico_grip_alignment.py.
    """
    xyz, rotation = inverse(fixed_chain(handheld_model(), "vr_controller", "pico_grip"))
    return [float(v) for v in (*xyz, *rotation.as_quat())]


def grip_from_handheld_root(grip_from_vr_controller):
    model = handheld_model()
    root_from_controller = pose(IDENTITY)
    for name, parent, child in (
        ("root_to_device", "handheld_root", "base_link"),
        ("vr_controller_mount", "base_link", "vr_controller"),
    ):
        joint = model.find(f"./joint[@name='{name}'][@type='fixed']")
        if (joint is None or joint.find("parent").get("link") != parent
                or joint.find("child").get("link") != child):
            raise ValueError(f"Expected fixed URDF joint {name}: {parent} -> {child}")
        origin = joint.find("origin")
        xyz = [float(v) for v in origin.attrib["xyz"].split()]
        rpy = [float(v) for v in origin.attrib["rpy"].split()]
        root_from_controller = compose(root_from_controller, (xyz, Rotation.from_euler("xyz", rpy)))
    return compose(pose(grip_from_vr_controller), inverse(root_from_controller))
