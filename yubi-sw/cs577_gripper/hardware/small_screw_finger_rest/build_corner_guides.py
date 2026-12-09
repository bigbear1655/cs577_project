"""One-piece vertical rest with long guides on the shared hand corners."""

import json
from pathlib import Path

from manifold3d import CrossSection, Manifold, OpType
import numpy as np

import build_vertical_socket as vertical


OUT = Path(__file__).resolve().parent
cad, box, loft = vertical.cad, vertical.box, vertical.loft
FLOOR = vertical.FLOOR
RAIL_BOTTOM = FLOOR + 7.75
RAIL_TOP = FLOOR + 34.0
MIRROR_X = 97.0
FIT_Y = 13.52
FIT_X_LEFT = 48.35
RAIL_CUTS = (*vertical.DEPTH_CUTS, 26., 29., 32., 34.2)


def rails():
    parts = []
    for side_x in (-1, 1):
        def xs(left, right):
            if side_x == -1:
                return left, right
            return 2*MIRROR_X-right, 2*MIRROR_X-left
        for side_y in (-1, 1):
            def ys(low, high):
                return (low, high) if side_y > 0 else (-high, -low)
            # The outer-X leg starts outside the motor's depth band. The
            # front/rear leg contacts only the end of the common flat face.
            specs = [
                (xs(43., FIT_X_LEFT), ys(11.38, 18.1),
                 xs(43., FIT_X_LEFT-.75), ys(11.38, 18.1)),
                (xs(47.9, 52.0), ys(FIT_Y, 18.1),
                 xs(47.9, 52.0), ys(FIT_Y+.75, 18.1)),
            ]
            for xx, yy, top_x, top_y in specs:
                parts.append(box(*xx, *yy, RAIL_BOTTOM, RAIL_TOP-1.3))
                parts.append(loft((*xx, *yy, RAIL_TOP-1.4), (*top_x, *top_y, RAIL_TOP)))
    return Manifold.batch_boolean(parts, OpType.Add)


def body(base_rows):
    previous = vertical.mold_solid(base_rows)
    # Preserve the nose seating surface and the lower taper. Above this cut
    # the four rails are the only enclosing geometry around the hand blocks.
    base = previous ^ box(40, 154, -58, 63, 0, FLOOR+9.05)
    arrow = CrossSection([np.array([[94., 20.0], [100., 20.0], [97., 23.]])])
    arrow = arrow.extrude(.7).translate((0, 0, FLOOR+8.95))
    return base + rails() + arrow


def contacts(part, device_slabs):
    hand = [(name, s) for name, s, _ in device_slabs if name.endswith("hand__printed.stl")]
    shifts = ((1.,0.,0.), (-1.,0.,0.), (0.,1.,0.), (0.,-1.,0.),
              (1.,1.,0.), (-1.,1.,0.), (1.,-1.,0.), (-1.,-1.,0.))
    return {str(d): vertical.obstruction(part, hand, d) for d in shifts}


def main():
    devices = {d: vertical.tool_meshes(d) for d in ("handheld", "robot")}
    base_rows = [p for models in devices.values() for tag, mesh in models
                 for _, _, p in vertical.clipped_slabs(mesh, tag)]
    jig = body(base_rows)
    cad.OUT = OUT
    printed = cad.print_file("finger_rest_vertical_corner_guides", jig)
    surroundings = vertical.low.screw_fixture()
    report = {
        "print": printed,
        "tip_configuration": "Maximum thumb/index retraction. Centered twist and 5 mm nominal tip gap.",
        "rail_top_above_finger_floor_mm": RAIL_TOP-FLOOR,
        "straight_rail_length_mm": round(RAIL_TOP-1.3-RAIL_BOTTOM, 3),
        "upper_openings": "Front/rear center and the motor's outward side band are open.",
        "fixture_overlap_mm3": {p: round((s ^ jig).volume(), 6) for p,s in surroundings.items()},
        "m6_shaft_overlap_mm3": [
            round(((surroundings["plate"]+jig) ^ cad.bore(x, y, -1, 20, 6)).volume(), 6)
            for x, y in vertical.tall.BOLTS
        ],
        "devices": {},
    }
    for name, meshes in devices.items():
        pieces = [r for tag, mesh in meshes for r in vertical.clipped_slabs(mesh,tag,RAIL_CUTS)]
        tool = [(tag, s) for tag, s, _ in pieces]
        tips = [(tag, s) for tag, s in tool if tag.endswith("tip__printed.stl")]
        insertion = np.r_[np.arange(0, 36.5, .5), 45., 60., 80.]
        report["devices"][name] = {
            "seated_overlap_mm3": vertical.obstruction(jig, tool),
            "vertical_overlap_mm3": {str(z): hit for z in insertion
                                    if (hit := vertical.obstruction(jig, tool, (0, 0, float(z))))},
            "lateral_rail_contacts_mm3": contacts(rails(), pieces),
            "tip_floor_contacts_mm3": vertical.obstruction(jig, tips, (0,0,-.1)),
        }
    (OUT/"geometry_vertical_corner_guides.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
