"""Low one-piece rest with lateral guides at the common rectangular finger backs."""

import json
from pathlib import Path

from manifold3d import Manifold, OpType
import numpy as np
import trimesh

import build_low as low


OUT = Path(__file__).resolve().parent
tall = low.tall
cad = tall.cad
box, loft = tall.box, tall.loft
FLOOR = low.FLOOR_Z
GUIDE_Z = FLOOR + 30.0
TIP_SLIDE = 11.0
SCREW_AXIS_Z = FLOOR + 25.6
SCREW_X = (78.7, 115.3)
DATUM_Y = -16.42


def fastener_shaft(x, diameter=4.4, y0=12.0, y1=27.0):
    return Manifold.cylinder(y1-y0, diameter/2, -1.0, 32).rotate((-90, 0, 0)).translate(
        (x, y0, SCREW_AXIS_Z)
    )


def body():
    jig = low.body(tall.body())
    # The common back face along -Y and the central divider support both jaws.
    jig += box(67.7, 126.3, -23.0, -16.75, low.TOP_Z-1.4, low.TOP_Z+1.2)
    jig += loft((67.7, 126.3, -23.0, -16.75, low.TOP_Z+1.1),
                (67.7, 126.3, -23.0, DATUM_Y, low.TOP_Z+2.0))
    jig += box(67.7, 126.3, -23.0, DATUM_Y, low.TOP_Z+1.9, GUIDE_Z)
    jig += box(94.5, 99.5, -17.4, 13.5, low.TOP_Z-1.5, GUIDE_Z-1.0)
    jig += loft((94.5, 99.5, -17.4, 13.5, GUIDE_Z-1.1),
                (95.1, 98.9, -17.4, 13.5, GUIDE_Z))
    for x0, x1 in ((67.7, 72.35), (121.65, 126.3)):
        jig += box(x0, x1, -18.0, 22.95, low.TOP_Z-1.4, GUIDE_Z)
    # Leave the +Y inner corners open for the handheld linkage. Place both
    # optional M4 preload screws where the outer finger faces are shared.
    for x0, x1 in ((67.7, 83.45), (110.55, 126.3)):
        jig += loft((x0, x1, 17.05, 22.95, low.TOP_Z-1.5),
                    (x0, x1, 17.05, 26.0, low.TOP_Z+2.0))
        jig += box(x0, x1, 17.05, 26.0, low.TOP_Z+1.9, GUIDE_Z)
    for x in SCREW_X:
        jig -= fastener_shaft(x)
        jig -= box(x-3.63, x+3.63, 21.0, 24.5, SCREW_AXIS_Z-4.2, GUIDE_Z+1)
    return jig


def mesh_slice(mesh, normal, origin):
    vertices, faces, _ = trimesh.intersections.slice_faces_plane(
        mesh.vertices, mesh.faces, normal, origin
    )
    return trimesh.Trimesh(vertices, faces, process=False)


def finger_solids(mesh):
    # Bound the first 20 mm with the validated tapered profile. Isolate the
    # protruding linkage in the upper section before taking hulls, so its
    # silhouette does not bridge across the shared outer reference faces.
    dz = (0, 0, low.DROP_MM)
    raised = mesh.copy().apply_translation(dz)
    lower = tall.finger_sections(raised).translate((0, 0, -low.DROP_MM))
    upper = mesh_slice(mesh, [0, 0, 1], [0, 0, FLOOR+20.4])
    upper = mesh_slice(upper, [0, 0, -1], [0, 0, GUIDE_Z+.2])
    split = 109.55 if mesh.bounds[:, 0].mean() > tall.X else 84.45
    regions = [
        mesh_slice(upper, [sign, 0, 0], [split, 0, 0])
        for sign in (-1, 1)
    ]
    return Manifold.batch_boolean([lower, *(Manifold.hull_points(part.vertices) for part in regions)], OpType.Add)


def parts(device, grasp):
    result = tall.device_parts(device, grasp, tip_slide_mm=TIP_SLIDE)
    for _, m in result:
        m.apply_translation((0, 0, -low.DROP_MM))
    return result


def solids(device, grasp):
    regular, fingers = [], []
    for name, mesh in parts(device, grasp):
        if name.endswith("tip__printed.stl"):
            fingers.append((name, finger_solids(mesh)))
        else:
            regular.append((name, mesh))
    return list(cad.tube(regular)) + fingers


def check_gripper(jig, obstacles, device):
    seated = solids(device, tall.GRASP)
    opened = solids(device, tall.GRASP-.68)
    samples = np.r_[np.arange(0, 36.5, .5), 45, 60, 80]
    noses = [(name, solid) for name, solid in seated if name.endswith("tip__printed.stl")]
    return {
        "seated_overlap_mm3": tall.overlaps(jig, seated),
        "insertion_overlap_mm3": {str(z): hit for z in samples
                                 if (hit := tall.overlaps(jig, opened, (0, 0, float(z))))},
        "surroundings_overlap_mm3": {str(z): hit for z in samples
                                    if (hit := tall.overlaps(obstacles, opened, (0, 0, float(z))))},
        "closing_overlap_mm3": {str(d): hit for d in (-.5, -.25, -.1)
                               if (hit := tall.overlaps(jig, solids(device, tall.GRASP+d)))},
        "projection_from_moving_hand_mm": {
            name: round(float(mesh.bounds[0, 2]-FLOOR), 3)
            for name, mesh in parts(device, tall.GRASP) if name.endswith("hand__printed.stl")
        },
        "floor_contact_probe_mm3": tall.overlaps(jig, noses, (0, 0, -.1)),
        "back_guide_contact_probe_mm3": tall.overlaps(
            jig ^ box(67, 127, -24, -15, low.TOP_Z+2, GUIDE_Z), noses, (0, -.7, 0)
        ),
        "preload_contact_probe_mm3": {
            str(x): tall.overlaps(fastener_shaft(x, 3.8, 13.65, 14.1), noses)
            for x in SCREW_X
        },
    }


def main():
    jig = body()
    cad.OUT = OUT
    printed = cad.print_file("finger_rest_low_guided", jig)
    surroundings = low.screw_fixture()
    obstacles = Manifold.batch_boolean(list(surroundings.values()), OpType.Add)
    report = {
        "print": printed,
        "upper_guide_from_pocket_floor_mm": GUIDE_Z-FLOOR,
        "guide_floor_above_plate_top_mm": FLOOR-10,
        "finger_slide_urdf_mm": TIP_SLIDE,
        "mount_holes_mm": tall.BOLTS,
        "m6_shaft_overlap_mm3": [
            round(((surroundings["plate"]+jig) ^ cad.bore(x, y, -1, 20, 6)).volume(), 6)
            for x, y in tall.BOLTS
        ],
        "m4_shaft_overlap_mm3": [round((jig ^ fastener_shaft(x, 4.0)).volume(), 6) for x in SCREW_X],
        "fixture_overlap_mm3": {name: round((jig ^ part).volume(), 6) for name, part in surroundings.items()},
        "grippers": {device: check_gripper(jig, obstacles, device) for device in ("handheld", "robot")},
    }
    (OUT/"geometry_guided.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
