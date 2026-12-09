"""Compare the GoPro view of an AprilTag with a registered starting view."""

from dataclasses import dataclass
from math import isfinite
from time import monotonic

import numpy as np

TAG_FAMILIES = ("tag16h5", "tag25h9", "tag36h10", "tag36h11")
TAG_FRAME_TIMEOUT = 0.4


@dataclass(frozen=True)
class TagView:
    corners: np.ndarray
    size: tuple[int, int]

    def deviation_from(self, reference):
        corners = self.corners * (np.asarray(reference.size) / self.size)
        edge_vectors = reference.corners - np.roll(reference.corners, 1, axis=0)
        edge_length = np.linalg.norm(edge_vectors, axis=1).mean()
        return float(np.sqrt(np.mean(np.sum((corners - reference.corners) ** 2, axis=1))) / edge_length)


class StartTagGate:
    def __init__(self, tag_id, family, tolerance):
        if family not in TAG_FAMILIES:
            raise ValueError(f"start_tag_family accepts {', '.join(TAG_FAMILIES)}")
        if not isfinite(tolerance) or tolerance <= 0:
            raise ValueError("start_tag_tolerance must be finite and greater than zero")
        try:
            import cv2
            aruco = cv2.aruco
        except (ImportError, AttributeError) as error:
            raise RuntimeError("AprilTag detection requires OpenCV ArUco (python3-opencv)") from error
        dictionary = aruco.getPredefinedDictionary(getattr(aruco, f"DICT_APRILTAG_{family[3:]}"))
        if not 0 <= tag_id < len(dictionary.bytesList):
            raise ValueError(f"AprilTag ID {tag_id} is outside the {family} dictionary")
        if hasattr(aruco, "ArucoDetector"):
            parameters = aruco.DetectorParameters()
            parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
            self.detect_markers = aruco.ArucoDetector(dictionary, parameters).detectMarkers
        else:
            parameters = aruco.DetectorParameters_create()
            parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
            self.detect_markers = lambda image: aruco.detectMarkers(image, dictionary, parameters=parameters)
        self.cv2 = cv2
        self.tag_id = tag_id
        self.tolerance = tolerance
        self.references = {}
        self.pending_frame = None
        self.observation = None
        self.observed_at = float("-inf")

    def receive(self, jpeg, received_at):
        self.pending_frame = (jpeg, received_at)

    def detect(self, jpeg):
        try:
            image = self.cv2.imdecode(np.frombuffer(jpeg, np.uint8), self.cv2.IMREAD_GRAYSCALE)
            if image is None:
                return None
            corners, ids, _ = self.detect_markers(image)
        except self.cv2.error:
            return None
        if ids is None:
            return None
        matches = np.flatnonzero(ids.ravel() == self.tag_id)
        if len(matches) != 1:
            return None
        tag_corners = corners[matches[0]].reshape(4, 2)
        if not np.isfinite(tag_corners).all() or self.cv2.contourArea(tag_corners) <= 0:
            return None
        return TagView(tag_corners, (image.shape[1], image.shape[0]))

    def current(self):
        if self.pending_frame is not None:
            jpeg, self.observed_at = self.pending_frame
            self.pending_frame = None
            self.observation = self.detect(jpeg) if monotonic() - self.observed_at <= TAG_FRAME_TIMEOUT else None
        return self.observation if monotonic() - self.observed_at <= TAG_FRAME_TIMEOUT else None

    def register(self, experiment):
        current = self.current()
        if current is None:
            return False, f"GoPro 화면에 AprilTag {self.tag_id}가 보일 때 기준 위치를 등록하세요."
        self.references[experiment] = current
        return True, f"AprilTag {self.tag_id} 기준 위치를 등록했습니다."

    def status(self, experiment, *, check_current=True):
        current = self.current() if check_current else None
        reference = self.references.get(experiment)
        ready = False
        if not check_current:
            message = "기준 위치 고정"
        elif current is None:
            message = f"AprilTag {self.tag_id} 감지 대기"
        elif reference is None:
            message = f"태그 {self.tag_id} 감지 · 기준 위치를 등록하세요."
        else:
            deviation = current.deviation_from(reference)
            ready = deviation <= self.tolerance
            condition = "시작 가능" if ready else "기준 범위 밖"
            message = f"태그 {self.tag_id} · {condition} ({deviation:.0%} / 허용 {self.tolerance:.0%})"
        return {
            "ready": ready,
            "can_register": current is not None,
            "message": message,
            "reference": (reference.corners / reference.size).tolist() if reference is not None else None,
        }
