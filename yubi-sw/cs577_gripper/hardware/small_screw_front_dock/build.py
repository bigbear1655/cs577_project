"""Printable common front-face dock for the handheld and Franka grippers."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import trimesh

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "side_dock", OUT.with_name("small_screw_docking_jig") / "build.py"
)
side = importlib.util.module_from_spec(spec)
spec.loader.exec_module(side)

box = side.box
loft = side.loft

# The TCP points across the white plate, with the lower housing end at z=97.
TOOL_R = side.TOOL_R
TOOL_T = np.array([62.0, 45.4, 45.634])
FRONT_X = 64.4475
SEAT_Z = 97.0
WIDTH_SHIFT = TOOL_T[0] - side.TOOL_T[0]
SIDE_Y = side.SIDE_Y
PADS_FRONT = [
    (-12.85, -11.15, 111.8, 115.0),
    (27.4, 29.0, 111.8, 115.9),
]


def socket():
    part = box(76, 113, -29, 40, 19, 27)
    part += box(95.5, 112, -12, 25, 26, 86.5)
    part += loft((95.5, 112, -12, 25, 70), (83.4, 112, -11.5, 32, 83.4))
    part += box(83.4, 112, -11.5, 32, 83.2, 86.5)
    part += box(84.0, 93.25, -11.5, 32, 86.2, 96.2)

    for x0, x1, y0, y1 in side.PAD_FOOTPRINTS:
        part += box(x0+WIDTH_SHIFT, x1+WIDTH_SHIFT, y0, y1, 96, SEAT_Z)
    part += box(88.9, 91.1, 17, 22, 96, SEAT_Z)
    part += box(90.5, 93.1, SIDE_Y+.35, 31.5, 95.7, 102)
    part += box(90.5, 93.1, SIDE_Y, 31.5, 101.4, 107.0)
    part += loft((90.5, 93.1, SIDE_Y, 31.5, 106.8),
                 (90.5, 93.1, SIDE_Y+.8, 31.5, 108.0))

    # Two stops on the common front face, reached outside the moving jaws.
    for y0, y1, z0, z1 in PADS_FRONT:
        bearing = (y0-.8, y1+.2)
        part += loft((95.5, 111, min(bearing[0],24), max(bearing[1],-11), 31),
                     (50.3, 104, *bearing, 79))
        part += box(50.3, 59.5, *bearing, 78.5, z1)
        part += loft((50.3, 59.5, y0, y1, z0-5),
                     (50.3, FRONT_X, y0, y1, z0))
        part += box(50.3, FRONT_X, y0, y1, z0-.05, z1)
    # Clear the two published rack silhouettes during the vertical insertion.
    part -= box(82, 87.1, -7.3, 1.0, 77.5, 96.35)
    part -= box(81, 88.8, 12.5, 26.5, 92.6, 97.5)
    part -= box(49, 56.0, -14.5, -10.3, 113.2, 116)
    for x, y in side.BOLTS:
        part -= side.bore(x, y, 18, 28, 4.65)
    return part


def parts_for(device, *, grasp=0, vertical=0, tips=-15):
    file, description = {
        "handheld": ("handheld_gripper.urdf", side.HANDHELD),
        "robot": ("robot_gripper_franka.urdf", side.ROBOT),
    }[device]
    parts = side.gripper_parts(description, file, grasp=grasp, vertical=vertical, tips=tips)
    for _, mesh in parts:
        mesh.apply_translation(TOOL_T - side.TOOL_T)
    return parts


def probe(fixture, bodies, path):
    return {str(offset): hits for offset in path
            if (hits := side.overlaps(fixture, ((key, s.translate(offset)) for key, s in bodies)))}


def main():
    side.OUT = OUT
    base = side.shoe()
    dock = socket()
    printed = {
        "base_shoe": side.print_file("base_shoe", base, (np.pi, [1, 0, 0])),
        "front_socket": side.print_file("front_socket", dock),
    }
    plate = side.transform(trimesh.load_mesh(side.PLATE_STL), side.PLATE_R, side.PLATE_T)
    assembly = base + dock
    report = {
        "parts": printed,
        "plate_dimensions_mm": [140, 110, 10],
        "housing_frame_in_plate_mm": TOOL_T.tolist(),
        "housing_rotation_in_plate": TOOL_R.tolist(),
        "nominal_tcp_position_in_plate_mm": (TOOL_T + TOOL_R @ [94.5, 37.4, 90.9]).tolist(),
        "base_intersection_mm3": side.overlaps(assembly, side.tube([("plate", plate)])),
        "nominal_overlaps_mm3": {},
        "near_closed_grasp_overlaps_mm3": {},
        "housing_contact_probe_mm3": {},
    }
    for device in ("handheld", "robot"):
        bodies = list(side.tube(parts_for(device)))
        placement = [(4.5, -.5, float(z)) for z in np.arange(0, 61, .5)]
        placement += [(100, -.5, 100), (4.5, -.5, 100)]
        placement += [(float(x), -.5, 0) for x in np.arange(0, 4.5, .25)]
        placement += [(0, -.25, 0), (0, 0, 0)]
        report["nominal_overlaps_mm3"][device] = probe(assembly, bodies, placement)
        for grasp in (-2, 2):
            near_closed = list(side.tube(parts_for(device, grasp=grasp)))
            report["near_closed_grasp_overlaps_mm3"].setdefault(device, {})[str(grasp)] = probe(
                assembly, near_closed, placement
            )
        housing = [(key, solid) for key, solid in bodies if key == "base_link__printed.stl"]
        stops = {"front": (-.1, 0, 0), "side": (0, .1, 0), "seat": (0, 0, -.1)}
        report["housing_contact_probe_mm3"][device] = {}
        for label, offset in stops.items():
            shifted = ((key, solid.translate(offset)) for key, solid in housing)
            report["housing_contact_probe_mm3"][device][label] = side.overlaps(dock, shifted).get(
                "base_link__printed.stl", 0
            )
    (OUT/"geometry.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
