"""Fit wrist-camera extrinsics from stationary poses of a fixed AprilTag."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .apriltag_pose import SQUARE
from .transforms import compose, inverse, pose


def pose_list(transform):
    xyz, r = transform
    q = r.as_quat()
    return [*map(float, xyz), *(q if q[3] >= 0 else -q).tolist()]


def mean_pose(transforms):
    xyz = np.array([value[0] for value in transforms])
    rotation = Rotation.from_quat([value[1].as_quat() for value in transforms])
    return xyz.mean(axis=0), rotation.mean()


def fixed_tag_estimates(hands, camera_tags, tcp_from_camera):
    return [compose(compose(hand, tcp_from_camera), tag) for hand, tag in zip(hands, camera_tags, strict=True)]


def motion_spread(hands):
    rotations = Rotation.from_quat([hand[1].as_quat() for hand in hands])
    relative = (rotations.mean().inv() * rotations).as_rotvec()
    return np.degrees(np.linalg.svd(relative, compute_uv=False) / np.sqrt(len(hands)))


def corner_errors(hands, points, tcp_from_camera, base_from_tag, square, matrix, distortion):
    errors = []
    for hand, measured in zip(hands, points, strict=True):
        xyz, rotation = compose(inverse(compose(hand, tcp_from_camera)), base_from_tag)
        pixels = cv2.fisheye.projectPoints(square, rotation.as_rotvec(), xyz, matrix, distortion)[0]
        errors.append(pixels.reshape(4, 2) - measured)
    return np.array(errors)


def fit(hands, camera_tags, points, square, matrix, distortion, nominal):
    if len(hands) < 3 or motion_spread(hands)[1] < 2:
        raise ValueError("손목 회전을 서로 다른 두 축에서 더 크게 바꾼 사진이 필요합니다.")
    rotation, xyz = cv2.calibrateHandEye(
        [r.as_matrix() for _, r in hands], [np.asarray(p).reshape(3, 1) for p, _ in hands],
        [r.as_matrix() for _, r in camera_tags], [np.asarray(p).reshape(3, 1) for p, _ in camera_tags],
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    starts = [nominal]
    if np.isfinite(rotation).all() and np.isfinite(xyz).all() and np.linalg.det(rotation) > 0:
        starts.append((xyz.ravel(), Rotation.from_matrix(rotation)))

    def unpack(parameters):
        return (parameters[:3], Rotation.from_rotvec(parameters[3:6])), (
            parameters[6:9], Rotation.from_rotvec(parameters[9:12]))

    def residual(parameters):
        eye, board = unpack(parameters)
        return corner_errors(hands, points, eye, board, square, matrix, distortion).ravel()

    fits = []
    for eye_xyz, eye_rotation in starts:
        board_xyz, board_rotation = mean_pose(fixed_tag_estimates(hands, camera_tags, (eye_xyz, eye_rotation)))
        initial = np.r_[eye_xyz, eye_rotation.as_rotvec(), board_xyz, board_rotation.as_rotvec()]
        fit_result = least_squares(residual, initial, loss="soft_l1", f_scale=1.5, max_nfev=160)
        if fit_result.success and np.isfinite(fit_result.x).all():
            eye, board = unpack(fit_result.x)
            if all(compose(inverse(compose(hand, eye)), board)[0][2] > 0 for hand in hands):
                fits.append(fit_result)
    if not fits:
        raise ValueError("태그 코너에 수렴하는 보정값을 찾지 못했습니다. 다른 각도의 사진을 추가하세요.")
    return unpack(min(fits, key=lambda result: result.cost).x)


def errors(hands, camera_tags, points, eye, board, square, matrix, distortion):
    reconstructed = fixed_tag_estimates(hands, camera_tags, eye)
    position = np.array([np.linalg.norm(p - board[0]) * 1000 for p, _ in reconstructed])
    angle = np.degrees([(board[1].inv() * r).magnitude() for _, r in reconstructed])
    pixels = np.linalg.norm(corner_errors(hands, points, eye, board, square, matrix, distortion), axis=-1)
    return {"position_rms_mm": float(np.sqrt(np.mean(position**2))), "position_max_mm": float(position.max()),
            "rotation_rms_deg": float(np.sqrt(np.mean(angle**2))), "reprojection_rms_px": float(np.sqrt(np.mean(pixels**2)))}


def solve_calibration(samples, camera, nominal):
    if len(samples) < 6:
        raise ValueError(f"서로 다른 자세의 사진이 최소 6장 필요합니다. 현재 {len(samples)}장입니다.")
    hands = [pose(sample["base_from_policy_tcp"]) for sample in samples]
    camera_tags = [pose(sample["camera_from_tag"]) for sample in samples]
    points = [np.asarray(sample["corners_px"], dtype=float) for sample in samples]
    square = (SQUARE * camera["tag_edge_m"])[None]
    matrix, distortion = (np.asarray(camera[k], dtype=float) for k in ("matrix", "distortion"))
    eye, board = fit(hands, camera_tags, points, square, matrix, distortion, nominal)
    nominal_board = mean_pose(fixed_tag_estimates(hands, camera_tags, nominal))
    report = {
        "pose_order": ["x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"], "camera": camera,
        "tcp_from_gopro_optical": pose_list(eye), "gopro_optical_from_tcp": pose_list(inverse(eye)),
        "base_from_tag": pose_list(board), "nominal_tcp_from_gopro_optical": pose_list(nominal),
        "calibrated_fit": errors(hands, camera_tags, points, eye, board, square, matrix, distortion),
        "nominal_fit": errors(hands, camera_tags, points, nominal, nominal_board, square, matrix, distortion),
        "samples": len(samples), "motion_spread_deg": motion_spread(hands).tolist(),
    }
    heldout = np.arange(3, len(samples), 4).tolist()
    train = [i for i in range(len(samples)) if i not in heldout]

    def subset(indices):
        return tuple([values[i] for i in indices] for values in (hands, camera_tags, points))

    ht, tt, pt = subset(train)
    try:
        val_eye, val_board = fit(ht, tt, pt, square, matrix, distortion, nominal)
    except ValueError as exc:
        report["heldout"] = {"reason": str(exc)}
    else:
        h, t, p = subset(heldout)
        val_nominal_board = mean_pose(fixed_tag_estimates(ht, tt, nominal))
        report["heldout"] = {"samples": [i + 1 for i in heldout],
                             "calibrated": errors(h, t, p, val_eye, val_board, square, matrix, distortion),
                             "nominal": errors(h, t, p, nominal, val_nominal_board, square, matrix, distortion)}
    return report
