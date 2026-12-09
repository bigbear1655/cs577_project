"""Measure elapsed time from the workstation's QR clock to frame receipt."""

import math
import time

import cv2
import numpy as np


def rgb_frame(value):
    if isinstance(value, np.ndarray):
        return value
    bgr = cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def measure_camera(next_frame, clock_ns, seconds):
    detector = cv2.QRCodeDetector()
    earliest = {}
    deadline = time.monotonic() + seconds
    resolution = None
    while time.monotonic() < deadline:
        item = next_frame(.1)
        if item is None:
            continue
        stamp_ns, image = item
        receipt_ns = stamp_ns + time.monotonic_ns() - clock_ns()
        frame = rgb_frame(image)
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        resolution = [gray.shape[1], gray.shape[0]]
        if gray.shape[1] > 960:
            gray = cv2.resize(gray, (960, round(gray.shape[0] * 960 / gray.shape[1])))
        code, _, _ = detector.detectAndDecode(gray)
        if not code.startswith("CS577:") or not code[6:].isdigit():
            continue
        marked_ms = int(code[6:])
        lag_ms = receipt_ns / 1e6 - marked_ms
        if 0 <= lag_ms < 5000:
            earliest[marked_ms] = min(earliest.get(marked_ms, math.inf), lag_ms)
    if resolution is None:
        raise RuntimeError("No camera frames received during measurement")
    if len(earliest) < 10:
        raise RuntimeError(
            f"Read {len(earliest)} distinct clock codes. Point the camera at the QR clock on the capture workstation."
        )
    p05, p50, p95 = np.percentile(list(earliest.values()), [5, 50, 95])
    return {"resolution": resolution, "distinct_clock_codes": len(earliest), "camera_latency_ms": round(float(p50), 1),
            "latency_p05_ms": round(float(p05), 1), "latency_p95_ms": round(float(p95), 1)}
