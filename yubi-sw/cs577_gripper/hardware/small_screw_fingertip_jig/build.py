"""One-piece, corner-bolted fingertip dock for the small screw plate."""

import importlib.util
import json
from pathlib import Path

from manifold3d import CrossSection
import numpy as np
import trimesh


OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "side_dock", OUT.with_name("small_screw_docking_jig") / "build.py"
)
cad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cad)
box, loft = cad.box, cad.loft

CENTER_X = 97.0
FLOOR_Z = 75.0
TOP_Z = 81.0
DIVIDER = 5.0
POCKET_X = 22.25
POCKET_Y = (-3.40, 3.55)
HOLES = ((60.0, -45.0), (60.0, 45.0))
TIP_GAP_AT_ZERO = 4.85
PARK_GRASP = (TIP_GAP_AT_ZERO - DIVIDER) / 2

# The fingertips point down. Positive Y is the robot GoPro side in CAD.
DOCK_R = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
CAMERA_MARK_RISE = 0.65


def tool_frame(device):
    # Adjust the nominal arm height to seat both models at their actual CAD flats.
    tip_height = {"handheld": 79.4834255, "robot": 79.51763893}[device]
    return DOCK_R, np.array([CENTER_X-90.866046, -37.4, FLOOR_Z+tip_height])


def fingertip_tools(device, grasp=PARK_GRASP):
    if device == "handheld":
        folder, filename = cad.HANDHELD, "handheld_gripper.urdf"
    else:
        folder, filename = cad.ROBOT, "robot_gripper_franka.urdf"
    parts = cad.gripper_parts(folder, filename, grasp=grasp, vertical=0, tips=-15)
    rotation, translation = tool_frame(device)
    return [(name, cad.transform(mesh, rotation@cad.TOOL_R.T,
                               translation-rotation@cad.TOOL_R.T@cad.TOOL_T))
            for name, mesh in parts]


def pocket(sign):
    def bounds(half_rib, face, y0, y1, z):
        x0, x1 = sorted((CENTER_X+sign*half_rib, CENTER_X+sign*face))
        return x0, x1, y0, y1, z

    half_rib = DIVIDER/2
    face = half_rib + POCKET_X
    base = bounds(half_rib, face, *POCKET_Y, FLOOR_Z)
    lip = bounds(half_rib, face, *POCKET_Y, TOP_Z-2)
    mouth = bounds(half_rib-0.9, face+1.0, POCKET_Y[0]-1, POCKET_Y[1]+1, TOP_Z+0.05)
    return loft(base, lip) + loft((*lip[:4], lip[4]-.05), mouth)


def body():
    # The larger assembly flange sits on the plate. The datum stops contact its
    # outer right edge twice and its short edge once, before the bolts go in.
    part = box(52.2, 79.0, -52.0, 53.5, 10, 18)
    part += box(52.2, 72.5, 49.0, 61.7, 10, 18)
    for y0, y1 in ((-38, -23), (20, 36)):
        part += box(70.0, 77.5, y0, y1, 5.0, 12)
    part += box(53, 64, 55.0, 61.7, 5.0, 12)
    part += box(72.0, 124.4, -15.0, 15.0, 5.0, 18)
    # The tool seats outside the plate, clear of the screw and its support.
    part += box(77, 117, -10.5, 10.5, 17.8, 70)
    part += loft((77, 117, -10.5, 10.5, 57.0),
                 (67.7, 126.3, -15.0, 15.0, 69.0))
    part += box(67.7, 126.3, -15.0, 15.0, 68.9, TOP_Z)
    for x, y in HOLES:
        part -= cad.bore(x, y, 8, 22, 7.2)
    for sign in (-1, 1):
        part -= pocket(sign)
    # An asymmetric arrow on the top deck distinguishes the two orientations.
    mark = CrossSection([np.array([[CENTER_X-4, 7.0], [CENTER_X+4, 7.0], [CENTER_X, 13.7]])])
    part += mark.extrude(CAMERA_MARK_RISE+.1).translate((0, 0, TOP_Z-.1))
    return part


def check(fixture, components, offset=(0, 0, 0)):
    return cad.overlaps(fixture, ((tag, solid.translate(offset)) for tag, solid in components))


def collision_tools(device, grasp=PARK_GRASP):
    full = []
    tips = []
    distal_limit = TOP_Z + CAMERA_MARK_RISE + .2
    for name, mesh in fingertip_tools(device, grasp):
        if name.endswith("tip__printed.stl"):
            # These CAD solids are rectangular at their ends. Bound only the
            # distal section that can enter the dock. The convex hull of the
            # full open handheld STL includes its distant linkage.
            cut = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, distal_limit])
            end_vertices = np.vstack((mesh.vertices[mesh.vertices[:, 2] <= distal_limit], cut.reshape(-1, 3)))
            lo, hi = end_vertices.min(axis=0), end_vertices.max(axis=0)
            tips.append((name, box(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])))
        else:
            full.append((name, mesh))
    return list(cad.tube(full)) + tips


def main():
    jig = body()
    cad.OUT = OUT
    printed = cad.print_file("fingertip_jig_one_piece", jig)
    source = trimesh.load_mesh(cad.PLATE_STL)
    plate = max(source.split(), key=lambda mesh: mesh.extents[0])
    plate = cad.transform(plate, cad.PLATE_R, cad.PLATE_T)
    data = {
        "units": "mm",
        "print": printed,
        "plate_dimensions_mm": [140, 110, 10],
        "plate_mount_hole_centers_mm": HOLES,
        "plate_overlap_mm3": check(jig, list(cad.tube([("plate", plate)]))),
        "pockets": {"depth_mm": TOP_Z-FLOOR_Z, "bottom_dimensions_mm": [POCKET_X, round(POCKET_Y[1]-POCKET_Y[0], 3)],
                    "divider_contact_width_mm": DIVIDER, "entry_chamfer_mm": 2},
        "camera_mark": "Robot GoPro points toward the marked edge. Handheld GoPro is on the opposite side in these URDFs.",
        "cad": {},
    }
    plate_solid = next(cad.tube([("plate", plate)]))[1]
    data["m6_shaft_intersection_mm3"] = [
        round(((jig + plate_solid) ^ cad.bore(x, y, -1, 20, 6.0)).volume(), 6)
        for x, y in HOLES
    ]
    for device in ("handheld", "robot"):
        seated = collision_tools(device)
        # Start slightly open, lower straight down, then close onto the divider.
        opened = collision_tools(device, grasp=PARK_GRASP-.68)
        move = {str(float(z)): hits for z in np.r_[np.arange(0, 12.1, .5), 20, 40, 80]
                if (hits := check(jig, opened, (0, 0, float(z))))}
        frame_R, frame_t = tool_frame(device)
        closing = {}
        for relief in (-.55, -.40, -.25, -.10):
            overlaps = check(jig, collision_tools(device, grasp=PARK_GRASP+relief))
            if overlaps:
                closing[str(relief)] = overlaps
        data["cad"][device] = {
            "fully_retracted_insertion_overlap_mm3": move,
            "seated_overlap_mm3": check(jig, seated),
            "closing_overlap_mm3": closing,
            "floor_contact_probe_mm3": check(jig, seated, (0, 0, -.10)),
            "divider_contact_probe_mm3": check(jig, collision_tools(device, grasp=PARK_GRASP+.10)),
            "fixed_frame_in_plate_translation_mm": frame_t.tolist(),
            "fixed_frame_in_plate_rotation": frame_R.tolist(),
            "nominal_tcp_in_plate_mm": (frame_t + frame_R @ [94.5, 37.4, 90.9]).tolist(),
        }
    (OUT/"geometry.json").write_text(json.dumps(data, indent=2)+"\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
