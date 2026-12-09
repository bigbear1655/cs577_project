"""Build a millimetre-scale docking jig for the shared housing and screw plate."""

import json
from pathlib import Path
from xml.etree import ElementTree

from manifold3d import Manifold, Mesh
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
HANDHELD = PROJECT / "hardware/handheld_gripper_description"
ROBOT = Path.home() / "Downloads/robot_gripper_franka_description"
CAMERA = PROJECT / "hardware/robot_gripper_description"
PLATE_STL = Path.home() / "04_small_screw_base.stl"

# Plate frame: +X toward the tower, +Y toward the short corner stop,
# +Z up from the underside of the white plate.
PLATE_R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
PLATE_T = np.array([0, 55, 51])
# G is the base_link mesh frame, with CAD +X pointing along the fingers.
TOOL_R = np.diag([-1, -1, 1])
TOOL_T = np.array([48.0, 45.4, 45.634])

SHIM_THICKNESS = 2.0
PAD_Z = 97.0
END_X = 70.4475
SIDE_Y = 28.0685
BOLTS = [(96, -18), (96, 29)]
PAD_FOOTPRINTS = [(73.3, 75.6, -6, -1),
                  (73.3, 75.6, 17, 22),
                  (76.9, 79.2, 5, 11)]


def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube((x1-x0, y1-y0, z1-z0)).translate((x0, y0, z0))


def loft(bottom, top):
    return Manifold.hull_points(np.array([
        [x, y, z] for x0, x1, y0, y1, z in (bottom, top)
        for x in (x0, x1) for y in (y0, y1)
    ], dtype=float))


def bore(x, y, z0, z1, diameter):
    return Manifold.cylinder(z1-z0, diameter/2, -1.0, 48).translate((x, y, z0))


def shoe():
    # Two separated stops on the long face establish yaw. The short stop
    # and the underside of the shelf complete the plate registration.
    part = box(75, 114, -30, 41, 10, 19)
    part += box(53, 79, -39, 52, 10, 19)
    part += box(52, 72.8, 43, 63, 10, 19)
    for low, high in ((-37, -23), (24, 42)):
        part += box(70.0, 76.8, low, high, 4.2, 12.0)
    part += box(53, 65, 55, 62.5, 4.2, 12.0)
    for x, y in BOLTS:
        part -= bore(x, y, 9, 20, 4.6)
    return part


def tower():
    part = box(76, 113, -29, 40, 19, 27)
    part += box(95.5, 112, -12, 25, 26, 86.5)
    part += loft((95.5, 112, -12, 25, 56), (69.4, 112, -11.5, 32, 83.4))
    part += box(69.4, 112, -11.5, 32, 83.2, 86.5)
    part += box(69.4, 79.25, -11.5, 32, 86.2, 96.2)
    for footprint in PAD_FOOTPRINTS:
        part += box(*footprint, 96.0, PAD_Z)

    # The low front fence touches the front of the end cap, above the racks.
    part += box(69.1, END_X, -6.9, 22.9, 95.6, 100.25)
    part += box(76.5, 79.1, SIDE_Y+.35, 32, 95.7, 102)
    part += box(76.5, 79.1, SIDE_Y, 32, 101.4, 107.0)
    part += loft((76.5, 79.1, SIDE_Y, 32, 106.8),
                 (76.5, 79.1, SIDE_Y+.8, 32, 108.0))
    # The spacer seats against the front datum. The open slot lets it
    # drop straight down and keeps its lower edge captive.
    part -= box(END_X, END_X+2.45, -6.45, 22.45, 93.0, 97.35)
    # The rack tooth sweeps past the outside of the fence during landing.
    part -= box(68, 69.92, 20.0, 24.7, 77, 102)
    for x, y in BOLTS:
        # Vertical bolt holes sit outside the column so the nuts are accessible.
        part -= bore(x, y, 18, 28, 4.65)
    return part


def shim():
    return box(END_X, END_X+SHIM_THICKNESS, -6.0, 22.0, 93.0, 100.25)


def mesh(solid):
    if solid.status().name != "NoError" or solid.is_empty():
        raise ValueError(f"Invalid CAD solid {solid.status()}")
    data = solid.to_mesh()
    return trimesh.Trimesh(np.array(data.vert_properties[:, :3]), np.array(data.tri_verts), process=True)


def print_file(name, solid, rotation=None):
    m = mesh(solid)
    if rotation is not None:
        angle, axis = rotation
        m.apply_transform(trimesh.transformations.rotation_matrix(angle, axis))
    m.apply_translation(-m.bounds[0])
    if not m.is_volume or len(m.split()) != 1:
        raise ValueError(f"{name} must be one watertight part")
    m.export(OUT / (name + ".stl"))
    return {"dimensions_mm": m.extents.round(3).tolist(), "solid_volume_cm3": round(m.volume/1000, 3)}


def transform(m, r, t):
    m.vertices = m.vertices @ r.T + t
    return m


def joint_pose(node):
    origin = node.find("origin")
    if origin is None:
        return np.eye(3), np.zeros(3)
    rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
    xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ") * 1000
    return Rotation.from_euler("xyz", rpy).as_matrix(), xyz


def gripper_parts(folder, name, grasp=0.0, vertical=0.0, tips=0.0):
    urdf = ElementTree.parse(folder / "urdf" / name).getroot()
    links = {link.get("name"): (link, folder) for link in urdf.findall("link")}
    joints = list(urdf.findall("joint"))
    if "gopro_link" not in links:
        camera_urdf = ElementTree.parse(CAMERA/"urdf/robot_gripper.urdf").getroot()
        links["gopro_link"] = (camera_urdf.find("link[@name='gopro_link']"), CAMERA)
        joints.append(camera_urdf.find("joint[@name='gopro_mount']"))
    def visit(link, rotation, translation):
        if link not in links:
            return
        node, root = links[link]
        for visual in node.findall("visual"):
            filename = Path(visual.find("geometry/mesh").get("filename")).name
            m = trimesh.load_mesh(root/"meshes"/filename)
            m.apply_scale(1000)
            r, t = joint_pose(visual)
            yield filename, transform(m, rotation@r, rotation@t+translation)
        for joint in joints:
            if joint.find("parent").get("link") != link:
                continue
            r, t = joint_pose(joint)
            if joint.get("type") == "prismatic":
                name = joint.get("name")
                mimic = joint.find("mimic")
                master = name if mimic is None else mimic.get("joint")
                val = {"grasp": grasp, "vertical": vertical, "L_tip": tips, "R_tip": tips}.get(master, 0)
                t += np.fromstring(joint.find("axis").get("xyz"), sep=" ") * val
            yield from visit(joint.find("child").get("link"), rotation@r, rotation@t+translation)
    return list(visit("base_link", TOOL_R, TOOL_T))


def tube(parts):
    for name, part in parts:
        # Treat each solid independently. Some of the motor models are
        # open surfaces, so check those against their conservative hulls.
        for component in part.split(only_watertight=False):
            if not component.is_volume:
                if len(component.vertices) < 4:
                    continue
                try:
                    component = component.convex_hull
                except (ValueError, RuntimeError):
                    continue
            candidate = Manifold(Mesh(np.array(component.vertices, dtype=np.float32),
                                      np.array(component.faces, dtype=np.uint32)))
            if not candidate.is_empty():
                yield name, candidate


def overlaps(fixture, solids):
    hits = {}
    for name, solid in solids:
        volume = (fixture ^ solid).volume()
        if volume > 0.002:
            hits[name] = hits.get(name, 0) + volume
    return {k: round(v, 3) for k, v in hits.items()}


def main():
    base, upright, spacer = shoe(), tower(), shim()
    parts = {"base_shoe": print_file("base_shoe", base, (np.pi, [1, 0, 0])),
             "docking_tower": print_file("docking_tower", upright),
             "robot_shim_2mm": print_file("robot_shim_2mm", spacer, (np.pi/2, [0, 1, 0]))}
    plate = transform(trimesh.load_mesh(PLATE_STL), PLATE_R, PLATE_T)
    toolsets = {"handheld": gripper_parts(HANDHELD, "handheld_gripper.urdf"),
                "robot": gripper_parts(ROBOT, "robot_gripper_franka.urdf")}
    archive = {"parts": parts, "plate_mm": [140, 110, 10],
               "assembled_size_mm": mesh(base+upright).extents.round(3).tolist(),
               "plate_from_shared_housing_translation_mm": TOOL_T.tolist(),
               "plate_from_shared_housing_rotation": TOOL_R.tolist(),
               "nominal_tcp_location_in_plate_mm": (TOOL_T + TOOL_R @ [94.5, 37.4, 90.9]).tolist(),
               "plate_overlap_mm3": overlaps(base+upright, tube([("screw_base_stl", plate)])),
               "handheld_overlap_mm3": overlaps(base+upright, tube(toolsets["handheld"])),
               "robot_overlap_mm3": overlaps(base+upright+spacer, tube(toolsets["robot"]))}
    approach = {}
    for name, tool in toolsets.items():
        fixture = base+upright if name == "handheld" else base+upright+spacer
        solids = list(tube(tool))
        approach[name] = {
            str(lift): overlaps(fixture, ((key, solid.translate((.5, -.5, lift)))
                                          for key, solid in solids))
            for lift in (1, 3, 8, 15, 30, 60, 90)}
    archive["nominal_tool_approach_clearance_mm3"] = approach
    (OUT/"geometry.json").write_text(json.dumps(archive,indent=2)+"\n")
    print(json.dumps(archive,indent=2))


if __name__ == "__main__":
    main()
