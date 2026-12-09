"""One-piece, plate-bolted calibration nest around the common finger profiles."""

import importlib.util
import json
from pathlib import Path

from manifold3d import CrossSection, Manifold, OpType
import numpy as np
import trimesh

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "shallow_jig", OUT.with_name("small_screw_fingertip_jig") / "build.py"
)
shallow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shallow)
cad = shallow.cad
box, loft = cad.box, cad.loft

X = shallow.CENTER_X
FLOOR = shallow.FLOOR_Z
DEPTH = 20.0
TOP = FLOOR + DEPTH
RIB = shallow.DIVIDER
BOLTS = shallow.HOLES
GRASP = shallow.PARK_GRASP
TIP_SLIDE_MM = 0.0
TIP_ADVANCE_MM = TIP_SLIDE_MM + 15.0
MARK_HEIGHT = .65

# The first 8 mm of each finger is straight. The shared shoulder widens
# further up, then the handheld-only linkage grows out at around 22 mm.
# Each row is depth, half the center rib, outside X, low Y, high Y.
PROFILE = (
    (0.0, 2.5, 24.85, -3.53, 3.71),
    (7.75, 2.5, 24.85, -3.53, 3.71),
    (18.9, 2.5, 24.85, -17.05, 17.24),
    (20.05, 1.65, 25.85, -18.15, 18.34),
)


def cavity(sign):
    sections = []
    for depth, rib, outer, y0, y1 in PROFILE:
        x0, x1 = sorted((X+sign*rib, X+sign*outer))
        sections.append((x0, x1, y0, y1, FLOOR+depth))
    result = loft(sections[0], sections[1])
    for low, high in zip(sections[1:-1], sections[2:]):
        result += loft((*low[:4], low[4]-.04), high)
    return result


def body():
    # Retain the mounting interface and pedestal from the shallow jig.
    mounting_limit = FLOOR - 4.0
    jig = shallow.body() ^ box(40, 140, -60, 70, 0, mounting_limit)
    jig += loft((67.7, 126.3, -13.0, 13.0, mounting_limit-.1),
                (67.7, 126.3, -23.0, 23.0, TOP-.2))
    jig += box(67.7, 126.3, -23.0, 23.0, TOP-.3, TOP)
    for sign in (-1, 1):
        jig -= cavity(sign)

    # Arrow serves as an orientation mark even though the pockets are symmetric.
    arrow = CrossSection([np.array([[X-3.5, 19.0], [X+3.5, 19.0], [X, 22.5]])])
    jig += arrow.extrude(MARK_HEIGHT+.1).translate((0, 0, TOP-.1))
    return jig


def finger_sections(mesh):
    """Conservative piecewise hull over the precise distal CAD surface."""
    limits = [FLOOR-.15, FLOOR+7.95, FLOOR+18.98, TOP+MARK_HEIGHT+.2]
    intersections = [trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, z]).reshape(-1, 3)
                     for z in limits]
    solids = []
    for lower, upper, cut0, cut1 in zip(limits, limits[1:], intersections, intersections[1:]):
        xyz = mesh.vertices
        between = (xyz[:, 2] >= lower) & (xyz[:, 2] <= upper)
        vertices = np.vstack((xyz[between], cut0, cut1))
        solids.append(Manifold.hull_points(vertices))
    return Manifold.batch_boolean(solids, OpType.Add)


def device_parts(device, grasp=GRASP, *, tip_slide_mm=TIP_SLIDE_MM):
    filename, folder = {
        "handheld": ("handheld_gripper.urdf", cad.HANDHELD),
        "robot": ("robot_gripper_franka.urdf", cad.ROBOT),
    }[device]
    meshes = cad.gripper_parts(folder, filename, grasp=grasp, vertical=0, tips=tip_slide_mm)
    rotation, translation = shallow.tool_frame(device)
    translation[2] += tip_slide_mm + 15.0
    common_from_old = rotation @ cad.TOOL_R.T
    return [(name, cad.transform(mesh, common_from_old, translation-common_from_old@cad.TOOL_T))
            for name, mesh in meshes]


def collision_tools(device, grasp):
    regular = []
    fingertips = []
    for name, mesh in device_parts(device, grasp):
        if name.endswith("tip__printed.stl"):
            fingertips.append((name, finger_sections(mesh)))
        else:
            regular.append((name, mesh))
    return list(cad.tube(regular)) + fingertips


def overlaps(jig, solids, offset=(0, 0, 0)):
    return cad.overlaps(jig, ((key, solid.translate(offset)) for key, solid in solids))


def main():
    jig = body()
    cad.OUT = OUT
    printed = cad.print_file("finger_rest_one_piece", jig)
    plate = max(trimesh.load_mesh(cad.PLATE_STL).split(), key=lambda mesh: mesh.extents[0])
    plate = cad.transform(plate, cad.PLATE_R, cad.PLATE_T)
    plate_solid = next(cad.tube([("plate", plate)]))[1]
    results = {
        "print": printed,
        "plate_dimensions_mm": [140, 110, 10],
        "plate_mount_hole_centers_mm": BOLTS,
        "m6_shaft_overlap_mm3": [round(((plate_solid+jig) ^ cad.bore(x, y, -1, 20, 6)).volume(), 6)
                                for x, y in BOLTS],
        "plate_overlap_mm3": (jig ^ plate_solid).volume(),
        "finger_depth_mm": DEPTH,
        "divider_mm": RIB,
        "finger_slide_urdf_mm": TIP_SLIDE_MM,
        "finger_advance_from_urdf_min_mm": TIP_ADVANCE_MM,
        "profile_mm": PROFILE,
        "cad": {},
    }
    for name in ("handheld", "robot"):
        seated = collision_tools(name, GRASP)
        opened = collision_tools(name, GRASP-.68)
        samples = np.r_[np.arange(0, 31.5, .5), 40, 55, 80]
        results["cad"][name] = {
            "insert_overlap_mm3": {str(z): hit for z in samples
                                  if (hit := overlaps(jig, opened, (0, 0, float(z))))},
            "seated_overlap_mm3": overlaps(jig, seated),
            "close_overlap_mm3": {str(delta): hit for delta in (-.50, -.30, -.1)
                                 if (hit := overlaps(jig, collision_tools(name, GRASP+delta)))},
            "floor_contact_probe_mm3": overlaps(jig, seated, (0, 0, -.1)),
            "divider_contact_probe_mm3": overlaps(jig, collision_tools(name, GRASP+.1)),
            "nominal_tcp_in_plate_mm": (shallow.tool_frame(name)[1] + [0, 0, TIP_ADVANCE_MM]
                                        + shallow.DOCK_R @ [94.5, 37.4, 90.9]).tolist(),
            "finger_projection_from_moving_hand_mm": {
                tag: round(float(mesh.bounds[0, 2]-FLOOR), 3)
                for tag, mesh in device_parts(name) if tag.endswith("hand__printed.stl")
            },
        }
    (OUT / "geometry.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
