# -*- coding: utf-8 -*-
"""Where is the PICO 4 Ultra controller pose origin on our controller STL?

The PICO OpenXR Unity SDK renders its official controller model (PICO 4U R.prefab) directly under the tracked
controller with no offset, so that model's frame is the pose PicoPoseSender reads (devicePosition/deviceRotation,
the OpenXR grip pose). This script registers our controller STL (vr_controller frame of handheld_gripper.urdf)
onto that model and prints grip_T_vr_controller, i.e. the bridge parameter ``grip_from_vr_controller``.

Frame chain for a raw FBX vertex v (cm, FBX Y-up, right-handed), right-hand model:
  model node Lcl Rotation (-90, 0, 0)       f = (v_x, v_z, -v_y)
  Unity import (file units cm -> m, x flip)  u = (-f_x, f_y, f_z) / 100
  prefab child rotation 180 deg about y      g = (-u_x, u_y, -u_z) = (f_x, f_y, -f_z) / 100
  bridge Unity -> ROS (z, -x, y)            p = (g_z, -g_x, g_y) = (v_y, -v_x, v_z) / 100

Usage (from cs577_gripper/hardware):
  python tools/pico_grip_alignment.py [--write-mesh]
--write-mesh saves the official model, in the grip frame, to sim/generated/pico4u_right_grip.stl for the
comparison page. That file is derived from the PICO SDK and is not committed (sim/generated is gitignored).
"""
import argparse
import os
import struct
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fbx_binary  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # cs577_gripper/hardware
FBX = os.path.join(HERE, "..", "pico", "Packages", "com.unity.xr.openxr.picoxr", "Assets", "Resources",
                   "Controller", "PICO 4U", "Animation", "mesh", "o_com_PICO4U_right_01.fbx")
STL = os.path.join(HERE, "handheld_gripper_description", "meshes", "vr_controller__controller.stl")
OUT = os.path.join(HERE, "sim", "generated", "pico4u_right_grip.stl")
BODY_MESH = "o_com_sparrow_right"     # controller shell (the other mesh is the small power LED)


def official_mesh(path):
    nodes = {n.name: n for n in fbx_binary.read(path)}
    objects = nodes["Objects"].children
    models = {o.props[0]: o for o in objects if o.name == "Model"}
    geometries = {o.props[0]: o for o in objects if o.name == "Geometry"}
    links = [c.props for c in nodes["Connections"].children if c.props[0] == "OO"]
    model = next(m for m in models.values() if m.props[1].split("\x00")[0] == BODY_MESH)
    geo = next(geometries[child] for _, child, parent in links if parent == model.props[0] and child in geometries)
    rotation = fbx_binary.properties70(model).get("Lcl Rotation", (0.0, 0.0, 0.0))
    if not np.allclose(rotation, (-90.0, 0.0, 0.0), atol=1e-3):
        raise SystemExit(f"unexpected {BODY_MESH} node rotation {rotation}; re-derive the frame chain")
    v = geo.find("Vertices").props[0].reshape(-1, 3)
    points = np.c_[v[:, 1], -v[:, 0], v[:, 2]] / 100.0
    triangles, polygon = [], []
    for index in geo.find("PolygonVertexIndex").props[0]:
        polygon.append(index if index >= 0 else -index - 1)
        if index < 0:
            triangles += [(polygon[0], polygon[k], polygon[k + 1]) for k in range(1, len(polygon) - 1)]
            polygon = []
    return points, np.array(triangles)


def read_stl(path):
    data = open(path, "rb").read()
    (count,) = struct.unpack_from("<I", data, 80)
    rec = np.frombuffer(data[84:84 + count * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return np.unique(rec["v"].reshape(-1, 3).astype(float), axis=0)


def write_stl(path, points, triangles):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tri = points[triangles].astype(np.float32)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(tri), dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    rec["n"], rec["v"] = normals, tri.reshape(-1, 9)
    with open(path, "wb") as f:
        f.write(b"PICO 4U right controller, OpenXR grip frame in ROS axes, metres".ljust(80, b" "))
        f.write(struct.pack("<I", len(rec)))
        f.write(rec.tobytes())


def icp(src, dst_tree, dst, rotation, translation, iterations):
    for _ in range(iterations):
        moved = src @ rotation.T + translation
        target = dst[dst_tree.query(moved)[1]]
        mp, mq = moved.mean(0), target.mean(0)
        u, _, vt = np.linalg.svd((moved - mp).T @ (target - mq))
        fix = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
        step = vt.T @ fix @ u.T
        rotation, translation = step @ rotation, step @ (translation - mp) + mq
    return rotation, translation


def register(ours, official):
    """grip_T_vr_controller: rotation R, translation t with official ~= R @ ours + t."""
    tree = cKDTree(official)
    best = None
    for start in Rotation.create_group("O").as_matrix():     # 24 axis-aligned starts, keep the best fit
        r, t = icp(ours, tree, official, start, official.mean(0) - ours.mean(0) @ start.T, 40)
        moved = ours @ r.T + t
        score = tree.query(moved)[0].mean() + cKDTree(moved).query(official)[0].mean()
        if best is None or score < best[0]:
            best = (score, r, t)
    r, t = icp(ours, tree, official, best[1], best[2], 200)
    moved = ours @ r.T + t
    return r, t, tree.query(moved)[0], cKDTree(moved).query(official)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write-mesh", action="store_true", help=f"write {os.path.relpath(OUT, HERE)}")
    args = parser.parse_args()
    if not os.path.isfile(FBX):
        raise SystemExit(f"PICO SDK model not found: {FBX}\nOpen cs577_gripper/pico in Unity once to fetch the package.")
    official, triangles = official_mesh(FBX)
    rotation, translation, ours_to_official, official_to_ours = register(read_stl(STL), official)
    q = Rotation.from_matrix(rotation)
    mm = lambda a: np.round(np.asarray(a) * 1000, 2)
    print(f"fit: ours->official mean {ours_to_official.mean() * 1e3:.2f} mm (p95 {np.percentile(ours_to_official, 95) * 1e3:.2f}), "
          f"official->ours mean {official_to_ours.mean() * 1e3:.2f} mm (p95 {np.percentile(official_to_ours, 95) * 1e3:.2f})")
    print(f"grip_T_vr_controller: xyz_mm={mm(translation)} rpy_deg={np.round(q.as_euler('xyz', degrees=True), 2)} "
          f"angle={np.degrees(q.magnitude()):.2f} deg")
    print("grip_from_vr_controller (bridge parameter, xyz m + quat xyzw):")
    print("  [" + ", ".join(f"{x:.6f}" for x in np.r_[translation, q.as_quat()]) + "]")
    inv = q.inv()
    print("vr_controller_T_grip (URDF joint pico_grip_pose): xyz=\"%s\" rpy=\"%s\"" % (
        " ".join(f"{x:.6f}" for x in inv.apply(-translation)), " ".join(f"{x:.6f}" for x in inv.as_euler("xyz"))))
    if args.write_mesh:
        write_stl(OUT, official, triangles)
        print("wrote", os.path.relpath(OUT, HERE))


if __name__ == "__main__":
    main()
