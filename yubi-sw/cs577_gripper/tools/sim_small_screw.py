"""Build and view the Panda, custom gripper and Small Screw fixture in MuJoCo."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.franka_tcp import FLANGE_FROM_POLICY_AXES  # noqa: E402

PANDA = ROOT.parents[1] / "sim_sources/mujoco_menagerie/franka_emika_panda/panda_nohand.xml"
GRIPPER = Path.home() / "Downloads/robot_gripper_franka_description/urdf/robot_gripper_franka.urdf"
CAMERA = ROOT / "hardware/robot_gripper_description/urdf/robot_gripper.urdf"
OUTPUT = ROOT / "reviews/jy/small_screw_mujoco"
GO_PRO_CALIBRATION = ROOT / "reviews/jy/robot_camera_calibration/20261206T122328Z/calibration.json"
ARM_SEED = np.array([.021, .280, .059, -2.133, -.023, 2.332, .908])
GRIPPER_MOUNT_YAW_DEG = -45.0
RACK_JOINTS = ("grasp", "vertical", "L_tip", "R_tip")
SCREW_XY = (.554, .0555)  # Near the initial tag 4 position in the recorded setup.
TABLE_Z = .0175  # The tag 5 plane was about 27.5 mm above the robot base.
LEAD_M = .003
ENGAGED_LENGTH_M = .018
PITCH_PER_RAD = LEAD_M / (2 * np.pi)
# Axial dimensions in 03_small_screw.stl, measured from the flat head face.
HEAD_HEIGHT_M = .012
SCREW_LENGTH_M = .028


def values(numbers):
    return " ".join(f"{value:.12g}" for value in numbers)


def quaternion(rotation):
    return values(np.roll(rotation.as_quat(), 1))


def urdf_transform(element):
    origin = element.find("origin")
    if origin is None:
        return {}
    rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
    return {"pos": origin.get("xyz", "0 0 0"), "quat": quaternion(Rotation.from_euler("xyz", rpy))}


def add_gripper(root, parent, urdf):
    robot = ET.parse(urdf).getroot()
    camera = ET.parse(CAMERA).getroot()
    links = {link.get("name"): (link, urdf) for link in robot.findall("link")}
    camera_link = camera.find("link[@name='gopro_link']")
    links["gopro_link"] = (camera_link, CAMERA)
    joints = defaultdict(list)
    for joint in [*robot.findall("joint"), camera.find("joint[@name='gopro_mount']")]:
        joints[joint.find("parent").get("link")].append(joint)
    materials = {row.get("name"): row.find("color").get("rgba")
                 for row in [*robot.findall("material"), *camera.findall("material")] if row.find("color") is not None}
    ET.SubElement(ET.SubElement(root.find("default"), "default", {"class": "custom_gripper"}), "joint",
                  damping="1", armature="0.001")
    asset, actuator = root.find("asset"), root.find("actuator")
    equality = ET.SubElement(root, "equality")
    meshes = set()
    mimics = []

    def add_link(body, name):
        link, description = links[name]
        inertial = link.find("inertial")
        if inertial is not None:
            inertia = inertial.find("inertia")
            ET.SubElement(body, "inertial", mass=inertial.find("mass").get("value"),
                          pos=inertial.find("origin").get("xyz"),
                          fullinertia=" ".join(inertia.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            filename = Path(mesh.get("filename")).name
            mesh_name = f"gripper_{Path(filename).stem}"
            if mesh_name not in meshes:
                ET.SubElement(asset, "mesh", name=mesh_name, file=str(description.parent.parent / "meshes" / filename),
                              scale=mesh.get("scale", "1 1 1"))
                meshes.add(mesh_name)
            pose = urdf_transform(visual)
            ET.SubElement(body, "geom", name=visual.get("name"), type="mesh", mesh=mesh_name, group="2",
                          rgba=materials.get(visual.find("material").get("name"), "0.18 0.18 0.2 1"),
                          contype="0", conaffinity="0", mass="0", **pose)
            if name in ("L_tip", "R_tip") and filename.endswith("__printed.stl"):
                ET.SubElement(body, "geom", name=f"{name}_contact", type="mesh", mesh=mesh_name, group="3",
                              contype="2", conaffinity="5", friction="1.0 0.008 0.001", condim="4",
                              mass="0", rgba="0.4 0.4 0.4 0.25", **pose)
        for joint in joints[name]:
            child = joint.find("child").get("link")
            frame = ET.SubElement(body, "body", name=child, **urdf_transform(joint))
            kind = joint.get("type")
            joint_name = joint.get("name")
            if kind != "fixed":
                fields = {"name": joint_name, "axis": joint.find("axis").get("xyz")}
                if kind == "prismatic":
                    limit = joint.find("limit")
                    interval = f"{limit.get('lower')} {limit.get('upper')}"
                    ET.SubElement(frame, "joint", type="slide", range=interval, **fields)
                    if joint_name in RACK_JOINTS:
                        ET.SubElement(actuator, "position", name=f"gripper_{joint_name}", joint=joint_name,
                                      ctrlrange=interval, kp="2000", kv="18", forcerange="-20 20")
                else:
                    ET.SubElement(frame, "joint", type="hinge", limited="false", damping=".001", armature="1e-6", **fields)
                mimic = joint.find("mimic")
                if mimic is not None:
                    master, ratio, offset = mimic.get("joint"), float(mimic.get("multiplier")), float(mimic.get("offset"))
                    ET.SubElement(equality, "joint", name=f"mimic_{joint_name}", joint1=joint_name, joint2=master,
                                  polycoef=values((offset, ratio, 0, 0, 0)), solref=".006 1")
                    mimics.append((joint_name, master, ratio, offset))
            if child == "tcp":
                ET.SubElement(frame, "site", name="policy_tcp", size=".002", rgba="0.22 .8 .45 .8")
            add_link(frame, child)

    flange = ET.SubElement(parent, "body", name="franka_flange", pos="0 0 .107", childclass="custom_gripper")
    desk_origin = np.array([.000069, .000284, .172950])
    ET.SubElement(flange, "site", name="desk_tcp", size=".0018", pos=values(desk_origin),
                  quat=quaternion(Rotation.from_euler("z", -45, degrees=True)), rgba=".2 .7 .4 0")
    calibrated = json.loads(GO_PRO_CALIBRATION.read_text())["tcp_from_gopro_optical"]
    optical_xyz = desk_origin + FLANGE_FROM_POLICY_AXES.apply(calibrated[:3])
    optical_rot = FLANGE_FROM_POLICY_AXES * Rotation.from_quat(calibrated[3:])
    ET.SubElement(flange, "site", name="gopro_optical", pos=values(optical_xyz), quat=quaternion(optical_rot),
                  size=".001", rgba=".12 .6 .9 0")
    ET.SubElement(flange, "camera", name="gopro", pos=values(optical_xyz),
                  quat=quaternion(optical_rot * Rotation.from_euler("x", 180, degrees=True)), fovy="63")
    # The real GoPro side is perpendicular to the Panda wrist protrusion.
    # This is the physical tool mounting rotation on the flange.
    mount = ET.SubElement(flange, "body", name="gripper_mount_frame",
                          quat=quaternion(Rotation.from_euler("z", GRIPPER_MOUNT_YAW_DEG, degrees=True)))
    add_link(mount, "franka_flange")
    return mimics


def add_fixture(root, screw_file, base_file, output, screw_xy, table_z, fixture_yaw):
    base = trimesh.load_mesh(base_file)
    parts = base.split(only_watertight=False)
    if len(parts) != 2:
        raise ValueError("Expected the supplied base STL to contain a separate plate and nut block")
    block, plate = sorted(parts, key=lambda part: part.extents[2])
    asset, world = root.find("asset"), root.find("worldbody")
    for name, mesh in (("plate", plate), ("nut_block", block)):
        file = output / f"{name}.stl"
        mesh.export(file)
        ET.SubElement(asset, "mesh", name=name, file=str(file), scale=".001 .001 .001")
    ET.SubElement(asset, "mesh", name="screw_stl", file=str(screw_file), scale=".001 .001 .001")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1=".27 .31 .39", rgb2=".10 .12 .16",
                  width="256", height="256")
    ET.SubElement(world, "light", name="ceiling", pos=".3 -.3 1.1", dir="0 .15 -1",
                  diffuse=".73 .73 .73", specular=".25 .25 .25", directional="true")
    ET.SubElement(world, "light", name="fill", pos="-.15 .7 .7", dir=".3 -.5 -.6",
                  diffuse=".50 .50 .50", ambient=".24 .24 .24", directional="true", castshadow="false")
    ET.SubElement(world, "geom", name="floor_visual", type="plane", pos="0 0 -.004", size="1.5 1.5 .025",
                  rgba=".32 .37 .44 1", contype="0", conaffinity="0")
    ET.SubElement(world, "geom", name="table", type="box", pos=values((*screw_xy, table_z-.015)),
                  size=".34 .32 .015", rgba=".24 .27 .31 1", friction=".8 .02 .001")
    fixture = ET.SubElement(world, "body", name="screw_base", pos=values((*screw_xy, table_z)),
                            quat=quaternion(Rotation.from_euler("z", fixture_yaw, degrees=True)))
    plate_rotation = Rotation.from_euler("x", 90, degrees=True)
    plate_pos = np.array([0., 0., .005]) - plate_rotation.apply(plate.bounds.mean(axis=0) * .001)
    ET.SubElement(fixture, "geom", name="plate_visual", type="mesh", mesh="plate", pos=values(plate_pos),
                  quat=quaternion(plate_rotation), rgba=".86 .86 .81 1", contype="0", conaffinity="0")
    ET.SubElement(fixture, "geom", name="block_visual", type="mesh", mesh="nut_block", pos=".035 -.019 .010",
                  rgba=".89 .88 .83 1", contype="0", conaffinity="0")
    ET.SubElement(fixture, "geom", name="plate_collision", type="box", pos="0 0 .005", size=".070 .055 .005",
                  rgba=".82 .82 .76 .35", group="3")
    # Support the head and leave the threaded bore open for the shaft.
    bore, half_side = .0079, .024
    center = (half_side + bore) / 2
    half_width = (half_side - bore) / 2
    for label, xy, size in (("left", (-center, 0), (half_width, half_side)),
                            ("right", (center, 0), (half_width, half_side)),
                            ("front", (0, -center), (bore, half_width)),
                            ("back", (0, center), (bore, half_width))):
        ET.SubElement(fixture, "geom", name=f"bore_{label}", type="box", pos=values((*xy, .025)),
                      size=values((*size, .015)), group="3", rgba=".7 .7 .6 .3")

    head_z = table_z + .010 + .030 + HEAD_HEIGHT_M + .0002
    screw = ET.SubElement(world, "body", name="small_screw", pos=values((*screw_xy, head_z)))
    ET.SubElement(screw, "joint", name="screw_lift", type="slide", axis="0 0 1", damping=".05")
    ET.SubElement(screw, "joint", name="screw_turn", type="hinge", axis="0 0 1",
                  range=values((0, ENGAGED_LENGTH_M / PITCH_PER_RAD)), damping=".0004", frictionloss=".002")
    ET.SubElement(screw, "geom", name="screw_visual", type="mesh", mesh="screw_stl", quat="0 1 0 0",
                  mass="0", contype="0", conaffinity="0", rgba="0.09 .24 .62 1")
    shaft_height = SCREW_LENGTH_M - HEAD_HEIGHT_M
    for name, offset, radius, half_height in (
        ("head", -HEAD_HEIGHT_M / 2, .009, HEAD_HEIGHT_M / 2),
        ("shaft", -HEAD_HEIGHT_M - shaft_height / 2, .0075, shaft_height / 2),
    ):
        ET.SubElement(screw, "geom", name=f"screw_{name}", type="cylinder", pos=values((0, 0, offset)),
                      size=values((radius, half_height)), group="3", density="1200", condim="4",
                      contype="4", conaffinity="1", friction=".8 .004 .001", rgba=".2 .4 .6 .3")
    ET.SubElement(root.find("equality"), "joint", name="thread_lead", joint1="screw_lift", joint2="screw_turn",
                  polycoef=values((0, PITCH_PER_RAD, 0, 0, 0)), solref=".002 1", solimp=".9999 .9999 .001")
    return head_z


def make_scene(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(args.panda)
    root = tree.getroot()
    root.set("model", "Small Screw | Panda with custom gripper")
    meshdir = root.find("compiler").attrib.pop("meshdir")
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", str((args.panda.parent / meshdir / mesh.get("file")).resolve()))
    root.remove(root.find("keyframe"))
    root.find("option").set("timestep", ".001")
    root.find("option").set("iterations", "100")
    ET.SubElement(ET.SubElement(root, "visual"), "global", offwidth="1280", offheight="800")
    wrist = root.find(".//body[@name='link7']")
    wrist.remove(wrist.find("body[@name='attachment']"))
    mimics = add_gripper(root, wrist, args.gripper_urdf.resolve())
    # Franka pose control compensates for the arm and payload's static weight.
    for body in root.find("worldbody/body[@name='link0']").iter("body"):
        body.set("gravcomp", "1")
    head_z = add_fixture(root, args.screw.resolve(), args.base.resolve(), output, args.screw_xy, args.table_z, args.fixture_yaw)
    if args.board_tag_pose is not None:
        ET.SubElement(ET.SubElement(root, "custom"), "numeric", name="world_from_board_tag", data=values(args.board_tag_pose))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    head_lift = 0.0 if args.screw_top_z is None else float(np.clip(args.screw_top_z - head_z, 0., ENGAGED_LENGTH_M))
    home = fit_home(model, data, [*args.screw_xy, head_z + head_lift + .034], mimics)
    data.joint("screw_lift").qpos[0] = head_lift
    data.joint("screw_turn").qpos[0] = head_lift / PITCH_PER_RAD
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="home", qpos=values(data.qpos), ctrl=values(data.ctrl))
    ET.indent(tree)
    scene = output / "scene.xml"
    tree.write(scene, encoding="unicode")
    return scene, home


def fit_home(model, data, tcp_xyz, mimics):
    set_tcp_pose(model, data, tcp_xyz)
    for name, position in zip(RACK_JOINTS, (-.010, 0., 0., 0.), strict=True):
        data.joint(name).qpos[0] = position
        data.actuator(f"gripper_{name}").ctrl[0] = position
    for slave, master, ratio, offset in mimics:
        data.joint(slave).qpos[0] = ratio * data.joint(master).qpos[0] + offset
    mujoco.mj_forward(model, data)
    return data.site("desk_tcp").xpos.copy()


def set_tcp_pose(model, data, tcp_xyz):
    ids = [model.joint(f"joint{i}").id for i in range(1, 8)]
    q_indices = model.jnt_qposadr[ids]
    q_range = model.jnt_range[ids]
    desired_rotation = Rotation.from_euler("x", 180, degrees=True)

    def residual(q):
        data.qpos[q_indices] = q
        mujoco.mj_forward(model, data)
        tcp = data.site("desk_tcp")
        rot_error = (desired_rotation.inv() * Rotation.from_matrix(tcp.xmat.reshape(3, 3))).as_rotvec()
        return np.r_[tcp.xpos - tcp_xyz, .2 * rot_error, .0003 * (q - ARM_SEED)]

    result = least_squares(residual, ARM_SEED, bounds=(q_range[:, 0], q_range[:, 1]), max_nfev=150)
    if np.linalg.norm(residual(result.x)[:3]) > .0005:
        raise ValueError("The requested TCP position cannot be reached")
    for index, target in enumerate(result.x, 1):
        data.actuator(f"actuator{index}").ctrl[0] = target


def set_camera(camera, screw_xy, close=False):
    camera.lookat[:] = (*screw_xy, .12) if close else (.34, .045, .26)
    camera.distance = .33 if close else 1.32
    camera.azimuth = 135
    camera.elevation = -24


def render(model, data, args):
    from PIL import Image

    camera, option = mujoco.MjvCamera(), mujoco.MjvOption()
    option.geomgroup[3] = 0
    with mujoco.Renderer(model, width=1280, height=800) as renderer:
        for name, close in (("overview", False), ("work_area", True)):
            set_camera(camera, args.screw_xy, close)
            renderer.update_scene(data, camera=camera, scene_option=option)
            Image.fromarray(renderer.render()).save(args.output / f"{name}.png")


def check(model, data):
    data.joint("screw_lift").qpos[0] = 0.
    data.joint("screw_turn").qpos[0] = 0.
    mujoco.mj_forward(model, data)
    initial_tcp = data.site("desk_tcp").xpos.copy()
    mujoco.mj_step(model, data, nstep=1000)
    arm_drift = float(np.linalg.norm(data.site("desk_tcp").xpos - initial_tcp))
    if not np.isfinite(data.qpos).all() or arm_drift > .001:
        raise RuntimeError(f"Unstable simulated home pose, TCP drift {arm_drift * 1000:.1f} mm")
    before = float(data.joint("grasp").qpos[0])
    data.actuator("gripper_grasp").ctrl[0] = -.006
    mujoco.mj_step(model, data, nstep=700)
    after = float(data.joint("grasp").qpos[0])
    if after - before < .002 or abs(after - data.joint("grasp_R").qpos[0]) > .0004:
        raise RuntimeError("The jaws did not follow the closure command together")
    data.qfrc_applied[model.jnt_dofadr[model.joint("screw_turn").id]] = .008
    mujoco.mj_step(model, data, nstep=1400)
    turn = float(data.joint("screw_turn").qpos[0])
    lift = float(data.joint("screw_lift").qpos[0])
    if lift < .0005 or abs(lift - turn * PITCH_PER_RAD) > .0003:
        raise RuntimeError("Screw joint did not follow the intended lift per turn")
    print(f"Home drift {arm_drift * 1000:.2f} mm, jaw travel {(after-before)*1000:.2f} mm each, "
          f"screw lift {lift*1000:.2f} mm after {turn/(2*np.pi):.2f} turns")
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    contact_pose = data.body("small_screw").xpos.copy()
    contact_pose[2] -= .003
    set_tcp_pose(model, data, contact_pose)
    data.actuator("gripper_grasp").ctrl[0] = -.002
    mujoco.mj_step(model, data, nstep=700)
    screw = model.geom("screw_head").id
    tips = {model.geom(f"{side}_tip_contact").id for side in ("L", "R")}
    contacts = {g for contact in data.contact for g in (contact.geom1, contact.geom2)
                if screw in (contact.geom1, contact.geom2)}
    if not tips.issubset(contacts):
        raise RuntimeError("The lower-and-close test did not bring both tips into contact with the screw head")
    print("Both fingertip collision meshes contacted the screw head.")
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)


def view(model, data, args):
    import mujoco.viewer as viewer

    with viewer.launch_passive(model, data) as window:
        with window.lock():
            set_camera(window.cam, args.screw_xy)
            window.opt.geomgroup[3] = 0
        steps = round(.010 / model.opt.timestep)
        try:
            while window.is_running():
                start = time.monotonic()
                mujoco.mj_step(model, data, nstep=steps)
                window.sync()
                time.sleep(max(0, steps * model.opt.timestep - (time.monotonic() - start)))
        except KeyboardInterrupt:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda", type=Path, default=PANDA)
    parser.add_argument("--gripper-urdf", type=Path, default=GRIPPER)
    parser.add_argument("--screw", type=Path, default=Path.home() / "03_small_screw.stl")
    parser.add_argument("--base", type=Path, default=Path.home() / "04_small_screw_base.stl")
    alignment_file = OUTPUT / "scene_alignment.json"
    parser.add_argument("--scene-alignment", type=Path, default=alignment_file if alignment_file.is_file() else None)
    parser.add_argument("--screw-xy", type=float, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true", help="run a headless physics check")
    parser.add_argument("--render", action="store_true", help="save overview and work-area PNGs")
    parser.add_argument("--viewer", action="store_true", help="open MuJoCo's interactive viewer")
    args = parser.parse_args()
    alignment = json.loads(args.scene_alignment.read_text()) if args.scene_alignment else {}
    original_xy = np.asarray(alignment.get("screw_xy_m", SCREW_XY))
    args.screw_xy = original_xy if args.screw_xy is None else np.asarray(args.screw_xy)
    args.table_z = alignment.get("table_z_m", TABLE_Z)
    args.fixture_yaw = alignment.get("fixture_yaw_deg", -90.)
    args.screw_top_z = alignment.get("screw_top_z_m")
    args.board_tag_pose = alignment.get("base_from_tag5")
    if args.board_tag_pose is not None:
        args.board_tag_pose = np.asarray(args.board_tag_pose, dtype=float)
        args.board_tag_pose[:2] += args.screw_xy - original_xy
    if not np.isfinite(args.screw_xy).all():
        parser.error("--screw-xy must contain finite coordinates")
    scene, home = make_scene(args)
    print(f"{scene}\nDesk TCP at startup (m): {home.round(5).tolist()}", flush=True)
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    if args.check:
        check(model, data)
    if args.render:
        render(model, data, args)
    if args.viewer:
        view(model, data, args)


if __name__ == "__main__":
    main()
