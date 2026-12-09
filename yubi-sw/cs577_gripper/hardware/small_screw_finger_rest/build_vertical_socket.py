"""One-piece vertical socket for fully retracted gripper fingers."""

import json
from pathlib import Path

from manifold3d import Manifold, OpType
import numpy as np
import trimesh

import build_guided as guided


OUT = Path(__file__).resolve().parent
low, tall, cad = guided.low, guided.tall, guided.cad
box, loft = tall.box, tall.loft
FLOOR = low.FLOOR_Z
TOP = FLOOR + 23.5
TIP_SLIDE = -15.0
CLEARANCE = .45
# Split at the straight end, widening nose, face of the hand and hand motors.
DEPTH_CUTS = (-.02, 7.9, 9.2, 10.0, 12.3, 15.0, 18.9, 21.0, 22.0, 23.67)
OFFSETS = np.array([[x, y, 0] for x in (-CLEARANCE, CLEARANCE) for y in (-CLEARANCE, CLEARANCE)])


def tool_meshes(device):
    meshes = tall.device_parts(device, tall.GRASP, tip_slide_mm=TIP_SLIDE)
    for _, mesh in meshes:
        mesh.apply_translation((0, 0, -low.DROP_MM))
    return meshes


def clipped_slabs(mesh, name, depth_cuts=DEPTH_CUTS):
    # Each hull bounds the CAD vertices and edges between two cutting planes.
    # Disjoint components stay separate, so a motor relief stays local.
    zz = np.array(depth_cuts) + FLOOR
    for piece in mesh.split(only_watertight=False):
        if piece.bounds[0, 2] > zz[-1] or piece.bounds[1, 2] < zz[0]:
            continue
        if len(piece.vertices) < 4:
            continue
        cuts = [trimesh.intersections.mesh_plane(piece, [0, 0, 1], [0, 0, z]).reshape(-1, 3) for z in zz]
        for lo, hi, a, b in zip(zz, zz[1:], cuts, cuts[1:]):
            if piece.bounds[1, 2] <= lo or piece.bounds[0, 2] >= hi:
                continue
            in_slab = (piece.vertices[:, 2] >= lo) & (piece.vertices[:, 2] <= hi)
            points = np.vstack((piece.vertices[in_slab], a, b))
            if len(points) >= 4:
                base = Manifold.hull_points(points)
                if not base.is_empty():
                    yield name, base, points


def draw_clearance(points):
    # The mold opens up: material must clear the shape at its seated position
    # and every point swept along +Z during insertion/removal.
    shifted = (points[:, None, :]+OFFSETS[None, :, :]).reshape(-1, 3)
    cap = shifted.copy()
    cap[:, 2] += TOP-FLOOR+2
    return Manifold.hull_points(np.vstack((shifted, cap)))


def mold_solid(profiles):
    base = low.body(tall.body()) ^ box(45, 140, -62, 68, 0, 18.15)
    # The higher, wide cup overlaps the outboard foot. Its inboard underside
    # is flat on the white plate, with the screw block clear of the cup.
    base += box(47.0, 147.0, -20.7, 22.3, 10, 18.1)
    base += loft((47.0, 147.0, -20.7, 22.3, 17.9),
                 (42.4, 151.6, -22.3, 25.2, 31.8))
    base += box(42.4, 151.6, -22.3, 25.2, 31.7, TOP)
    void = Manifold.batch_boolean([draw_clearance(points) for points in profiles], OpType.Add)
    return base - void


def obstruction(jig, tool, offset=(0, 0, 0)):
    return tall.overlaps(jig, ((name, solid.translate(offset)) for name, solid in tool))


def main():
    meshsets = {d: tool_meshes(d) for d in ("handheld", "robot")}
    slabs = {d: [p for name, mesh in meshes for p in clipped_slabs(mesh, name)]
             for d, meshes in meshsets.items()}
    jig = mold_solid([p for rows in slabs.values() for _, _, p in rows])
    cad.OUT = OUT
    printed = cad.print_file("finger_rest_vertical_retracted", jig)
    surroundings = low.screw_fixture()
    obstacles = Manifold.batch_boolean(list(surroundings.values()), OpType.Add)
    report = {
        "print": printed,
        "tip_slide_urdf_mm": TIP_SLIDE,
        "tip_gap_mm": tall.RIB,
        "pocket_height_from_tip_floor_mm": TOP-FLOOR,
        "fit_allowance_per_side_mm": CLEARANCE,
        "mount_holes_mm": tall.BOLTS,
        "m6_shaft_overlap_mm3": [
            round(((surroundings["plate"]+jig) ^ cad.bore(x, y, -1, 20, 6)).volume(), 6)
            for x, y in tall.BOLTS
        ],
        "fixture_overlap_mm3": {name: round((jig ^ solid).volume(), 6) for name, solid in surroundings.items()},
        "devices": {},
    }
    for device, mesh_parts in meshsets.items():
        tool = [(name, solid) for name, solid, _ in slabs[device]]
        full_other_parts = [(name, mesh) for name, mesh in mesh_parts
                            if not name.endswith("tip__printed.stl")]
        with_surroundings = [*cad.tube(full_other_parts),
                             *((name, part) for name, part in tool if name.endswith("tip__printed.stl"))]
        upper = [(name, part) for name, part in tool if "hand__printed" in name]
        noses = [(name, part) for name, part in tool if name.endswith("tip__printed.stl")]
        horizontal = [(dx, dy, 0) for dx, dy in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)]]
        report["devices"][device] = {
            "seated_overlap_mm3": obstruction(jig, tool),
            "vertical_insertion_overlap_mm3": {str(z): h for z in np.r_[np.arange(0, 25.5, .5), 35, 55, 80]
                                               if (h := obstruction(jig, tool, (0, 0, float(z))))},
            "surrounding_overlap_mm3": {str(z): h for z in (0, 1, 5, 12, 20, 40, 80)
                                        if (h := obstruction(obstacles, with_surroundings, (0, 0, z)))},
            "upper_hand_contact_under_lateral_shift_mm3": {
                str(offset): obstruction(jig, upper, offset) for offset in horizontal
            },
            "tip_floor_contact_probe_mm3": obstruction(jig, noses, (0, 0, -.1)),
            "nominal_tcp_above_plate_top_mm": (FLOOR + shallow_tip_difference(device) - 10),
        }
    (OUT/"geometry_vertical_retracted.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


def shallow_tip_difference(device):
    return float(tall.shallow.tool_frame(device)[1][2] - tall.FLOOR - 94.5)


if __name__ == "__main__":
    main()
