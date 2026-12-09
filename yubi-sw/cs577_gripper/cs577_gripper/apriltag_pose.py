"""AprilTag36h11 detection and square pose estimation for the GoPro fisheye model."""

import cv2
import numpy as np


SQUARE = np.array([[-.5, .5, 0], [.5, .5, 0], [.5, -.5, 0], [-.5, -.5, 0]], dtype=np.float64)
APRILTAG3_MAX_HAMMING = 1
APRILTAG3_MIN_MARGIN = 40


def make_detector(backend="opencv"):
    if backend == "apriltag3":
        from apriltag import apriltag

        detector = apriltag("tag36h11", decimate=1.0, threads=1)

        def detect(frame):
            detections = [hit for hit in detector.detect(frame)
                          if hit["hamming"] <= APRILTAG3_MAX_HAMMING and hit["margin"] >= APRILTAG3_MIN_MARGIN]
            # Convert the binding's canonical corner indexing to the OpenCV convention.
            corners = [hit["lb-rb-rt-lt"][[1, 0, 3, 2]] for hit in detections]
            ids = np.array([hit["id"] for hit in detections], dtype=np.int32).reshape(-1, 1)
            return corners, ids, None

        return detect

    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
    params = aruco.DetectorParameters() if hasattr(aruco, "ArucoDetector") else aruco.DetectorParameters_create()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    params.adaptiveThreshWinSizeMax = 53
    if hasattr(aruco, "ArucoDetector"):
        return aruco.ArucoDetector(dictionary, params).detectMarkers
    return lambda frame: aruco.detectMarkers(frame, dictionary, parameters=params)


def solve_square(points, matrix, distortion, edge=1.0):
    """Return rotation vector, translation, and max pixel error if the pose is valid."""
    square = SQUARE * edge
    points = np.asarray(points, dtype=np.float64).reshape(4, 2)
    normalized = cv2.fisheye.undistortPoints(points[:, None], matrix, distortion)
    ok, rotation, translation = cv2.solvePnP(
        square, normalized, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok or not np.isfinite(np.r_[rotation.ravel(), translation.ravel()]).all() or translation[2, 0] <= 0:
        return None
    pixels, _ = cv2.fisheye.projectPoints(square[None], rotation, translation, matrix, distortion)
    error = float(np.max(np.linalg.norm(pixels.reshape(4, 2) - points, axis=1)))
    if error > 3 or not np.isfinite(error):
        return None
    return rotation.ravel(), translation.ravel(), error
