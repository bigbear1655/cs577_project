"""Guided one-piece rest with two raised datums for the shared hand blocks."""

import json
from pathlib import Path

import build_guided as guided


OUT = Path(__file__).resolve().parent
BOX = guided.box
BLOCK_FACE_Y = -16.35
BLOCK_FACE_BY_DEVICE = {"handheld": -16.06854, "robot": -15.92854}
TAB_X = ((76, 83), (111, 118))
TAB_TOP = 64.5


def tabs():
    left, right = [BOX(x0, x1, -21.15, BLOCK_FACE_Y, 51.5, TAB_TOP) for x0, x1 in TAB_X]
    return left + right


def body():
    return guided.body() + tabs()


def main():
    jig = body()
    upper_datums = tabs()
    guided.cad.OUT = OUT
    printed = guided.cad.print_file("finger_rest_with_hand_reference", jig)
    surrounding = guided.low.screw_fixture()
    obstacles = sum(list(surrounding.values())[1:], list(surrounding.values())[0])
    report = {
        "print": printed,
        "plate_fixture_overlap_mm3": {k: round((jig ^ v).volume(), 6) for k, v in surrounding.items()},
        "back_tab_height_above_finger_floor_mm": TAB_TOP-guided.FLOOR,
        "back_tab_contact_span_mm": [7., 7.],
        "devices": {},
    }
    for device, face in BLOCK_FACE_BY_DEVICE.items():
        check = guided.check_gripper(jig, obstacles, device)
        neutral = guided.solids(device, guided.tall.GRASP)
        blocks = [(tag, solid) for tag, solid in neutral if tag.endswith("hand__printed.stl")]
        settle_y = BLOCK_FACE_Y-face
        check["nominal_settle_y_mm"] = round(settle_y, 5)
        check["settle_overlap_mm3"] = guided.tall.overlaps(jig, neutral, (0, settle_y+.005, 0))
        check["hand_block_contacts_probe_mm3"] = guided.tall.overlaps(
            upper_datums, blocks, (0, settle_y-.10, 0)
        )
        report["devices"][device] = check
    (OUT / "geometry_hand_reference.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
