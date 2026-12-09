"""Short, one-piece print of the same 20 mm finger rest."""

import json
from pathlib import Path

import numpy as np
import trimesh

import build as tall


OUT = Path(__file__).resolve().parent
FLOOR_Z = 22.0
TOP_Z = FLOOR_Z + tall.DEPTH
DROP_MM = tall.FLOOR-FLOOR_Z
BOX = tall.box


def body(tall_body):
    base = tall_body ^ BOX(45, 140, -62, 68, 0, 18.10)
    head = tall_body ^ BOX(64, 131, -24, 24, tall.FLOOR-4.0, tall.TOP+1)
    # The head starts at z=18 and joins the same outboard mounting foot.
    return base + head.translate((0, 0, -DROP_MM))


def screw_fixture():
    block, plate = sorted(trimesh.load_mesh(tall.cad.PLATE_STL).split(), key=lambda m: m.extents[0])
    plate = tall.cad.transform(plate, tall.cad.PLATE_R, tall.cad.PLATE_T)
    # Position the block and fully seated screw as in tools/sim_small_screw.py.
    block.apply_translation((35, -19, 10))
    screw = trimesh.load_mesh(Path.home()/"03_small_screw.stl")
    screw = tall.cad.transform(screw, np.diag([1, -1, -1]), [0, 0, 52])
    parts = dict(tall.cad.tube([("plate", plate), ("nut_block", block), ("screw", screw)]))
    parts["table"] = BOX(-300, 300, -300, 300, -20, 0)
    return parts


def sampled_insertion(jig, surroundings, device):
    seated = tall.collision_tools(device, tall.GRASP)
    opened = tall.collision_tools(device, tall.GRASP-.68)
    floor_change = (0, 0, -DROP_MM)
    seated = [(name, mesh.translate(floor_change)) for name, mesh in seated]
    opened = [(name, mesh.translate(floor_change)) for name, mesh in opened]
    obstacles = surroundings["plate"] + surroundings["nut_block"] + surroundings["screw"] + surroundings["table"]
    samples = np.r_[np.arange(0, 31.5, .5), 40, 55, 80]
    return {
        "jig_overlap_seated_mm3": tall.overlaps(jig, seated),
        "jig_overlap_insertion_mm3": {
            str(z): hit for z in samples if (hit := tall.overlaps(jig, opened, (0, 0, float(z))))
        },
        "surroundings_overlap_seated_mm3": tall.overlaps(obstacles, seated),
        "surroundings_overlap_insertion_mm3": {
            str(z): hit for z in samples if (hit := tall.overlaps(obstacles, opened, (0, 0, float(z))))
        },
        "floor_contact_probe_mm3": tall.overlaps(jig, seated, (0, 0, -.1)),
    }


def main():
    original = tall.body()
    jig = body(original)
    tall.cad.OUT = OUT
    printed = tall.cad.print_file("finger_rest_low_one_piece", jig)
    surroundings = screw_fixture()
    report = {
        "print": printed,
        "original_height_mm": round(tall.cad.mesh(original).extents[2], 2),
        "original_solid_volume_cm3": round(original.volume()/1000, 3),
        "floor_lowered_mm": DROP_MM,
        "pocket_depth_mm": tall.DEPTH,
        "pocket_floor_above_plate_top_mm": FLOOR_Z-10,
        "nominal_tcp_z_above_plate_top_mm": 12.0,
        "mount_holes_mm": tall.BOLTS,
        "fixture_overlap_mm3": {name: round((jig ^ part).volume(), 6) for name, part in surroundings.items()},
        "m6_shaft_overlap_mm3": [
            round(((surroundings["plate"]+jig) ^ tall.cad.bore(x, y, -1, 20, 6)).volume(), 6)
            for x, y in tall.BOLTS
        ],
        "grippers": {name: sampled_insertion(jig, surroundings, name) for name in ("handheld", "robot")},
    }
    (OUT / "geometry_low.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
