"""GoPro intrinsic calibration with a printed checkerboard.

  board  — write a printable checkerboard PDF
  live   — show the GoPro stream (via gopro_receiver's ROS topic, i.e. the exact
           1080p Wide / JPEG pipeline used for recording), auto-capture varied
           still views, calibrate, preview undistortion and save YAML
  frames — recalibrate from frames saved by a previous live session

Both the OpenCV rational pinhole model (8 coefficients) and the fisheye
(equidistant) model are fitted and written; the YAML notes the lower-RMS one.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np
import yaml


TOPIC = "/cs577/camera/image_raw/compressed"
WINDOW = "cs577 camera calibration"
MIN_VIEWS = 15
TARGET_VIEWS = 25
STILL_PX = 1.5          # mean corner motion between detections to count as still
NOVELTY = 0.12          # minimum pose-feature distance to an already captured view
DETECT_WIDTH = 960      # live detection runs on a downscaled copy, capture refines at full res


# ---------------------------------------------------------------------------
# Board
# ---------------------------------------------------------------------------

def inner_corners(cols, rows):
    if cols < 3 or rows < 3:
        raise ValueError("the board needs at least 3x3 squares")
    return cols - 1, rows - 1


def object_points(cols, rows, square_m):
    nx, ny = inner_corners(cols, rows)
    grid = np.zeros((nx * ny, 3), np.float64)
    grid[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * square_m
    return grid


def write_board_pdf(path, cols, rows, square_mm, paper):
    from reportlab.lib.pagesizes import A3, A4, landscape
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas

    width, height = landscape({"A4": A4, "A3": A3}[paper])
    board_w, board_h = cols * square_mm * mm, rows * square_mm * mm
    quiet = square_mm * mm  # white border of one square keeps the detector reliable
    if board_w + 2 * quiet > width or board_h + 2 * quiet + 12 * mm > height:
        raise ValueError(f"{cols}x{rows} squares of {square_mm} mm do not fit on {paper} with a white border")
    pdf = canvas.Canvas(str(path), pagesize=(width, height))
    pdf.setTitle(f"Checkerboard {cols}x{rows} squares, {square_mm} mm")
    x0 = (width - board_w) / 2
    y0 = (height - board_h) / 2 + 4 * mm
    pdf.setFillColorRGB(0, 0, 0)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                pdf.rect(x0 + c * square_mm * mm, y0 + board_h - (r + 1) * square_mm * mm,
                         square_mm * mm, square_mm * mm, stroke=0, fill=1)
    nx, ny = inner_corners(cols, rows)
    pdf.setFont("Helvetica", 8)
    text_y = y0 - quiet + 2 * mm
    pdf.drawString(x0, text_y, f"{cols} x {rows} squares, {square_mm} mm each, inner corners {nx} x {ny}. "
                               "Print at 100% / Actual size (no fit-to-page).")
    bar = 100 * mm  # check the printed scale with a ruler: this bar must measure 100 mm
    bar_x = x0 + board_w - bar
    pdf.setLineWidth(0.6)
    pdf.line(bar_x, text_y - 3 * mm, bar_x + bar, text_y - 3 * mm)
    for tick in (bar_x, bar_x + bar):
        pdf.line(tick, text_y - 4.5 * mm, tick, text_y - 1.5 * mm)
    pdf.drawRightString(bar_x - 2 * mm, text_y - 4 * mm, "scale check: 100 mm")
    pdf.showPage()
    pdf.save()


# ---------------------------------------------------------------------------
# Detection and view selection
# ---------------------------------------------------------------------------

def detect(gray, pattern, scale=1.0):
    """Checkerboard corners in full-resolution pixels, or None."""
    image = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | (cv2.CALIB_CB_ACCURACY if scale == 1.0 else 0)
    found, corners = cv2.findChessboardCornersSB(image, pattern, flags)
    if not found:
        return None
    return corners.reshape(-1, 2).astype(np.float64) / scale


def view_features(corners, pattern, size):
    """Coarse pose descriptor: position, apparent size, perspective tilt and roll."""
    nx, ny = pattern
    w, h = size
    grid = corners.reshape(ny, nx, 2)
    quad = np.array([grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0]])
    center = quad.mean(axis=0)
    sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)  # top, right, bottom, left
    area = 0.5 * abs(np.cross(quad[2] - quad[0], quad[3] - quad[1]))
    top = quad[1] - quad[0]
    return np.array([
        center[0] / w, center[1] / h,
        np.sqrt(area / (w * h)),
        (sides[1] - sides[3]) / max(sides[1], sides[3]),   # left/right tilt
        (sides[0] - sides[2]) / max(sides[0], sides[2]),   # top/bottom tilt
        np.arctan2(top[1], top[0]) / np.pi,
    ])


def is_novel(features, captured):
    return not captured or min(np.linalg.norm(features - f) for f in captured) > NOVELTY


def coverage_overlay(frame, all_corners, cells=12):
    h, w = frame.shape[:2]
    hits = np.zeros((cells, cells), bool)
    for corners in all_corners:
        cx = np.clip((corners[:, 0] / w * cells).astype(int), 0, cells - 1)
        cy = np.clip((corners[:, 1] / h * cells).astype(int), 0, cells - 1)
        hits[cy, cx] = True
    overlay = frame.copy()
    for y in range(cells):
        for x in range(cells):
            if hits[y, x]:
                cv2.rectangle(overlay, (x * w // cells, y * h // cells),
                              ((x + 1) * w // cells, (y + 1) * h // cells), (0, 160, 0), -1)
    return cv2.addWeighted(overlay, 0.25, frame, 0.75, 0), hits.mean()


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def calibrate_pinhole(objects, images, size):
    flags = cv2.CALIB_RATIONAL_MODEL
    rms, k, d, rvecs, tvecs = cv2.calibrateCamera(
        [o.astype(np.float32) for o in objects], [i.astype(np.float32) for i in images], size, None, None,
        flags=flags, criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-9))
    errors = [float(np.sqrt(np.mean(np.sum(
        (cv2.projectPoints(o, r, t, k, d)[0].reshape(-1, 2) - i) ** 2, axis=1))))
        for o, i, r, t in zip(objects, images, rvecs, tvecs)]
    return {"distortion_model": "rational_polynomial", "rms": float(rms), "K": k, "D": d.reshape(-1)[:8],
            "per_view_rms": errors}


def calibrate_fisheye(objects, images, size):
    objs = [o.reshape(-1, 1, 3).astype(np.float64) for o in objects]
    imgs = [i.reshape(-1, 1, 2).astype(np.float64) for i in images]
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    rms, k, d, rvecs, tvecs = cv2.fisheye.calibrate(
        objs, imgs, size, None, None, flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-9))
    errors = [float(np.sqrt(np.mean(np.sum(
        (cv2.fisheye.projectPoints(o, r, t, k, d)[0].reshape(-1, 2) - i.reshape(-1, 2)) ** 2, axis=1))))
        for o, i, r, t in zip(objs, imgs, rvecs, tvecs)]
    return {"distortion_model": "equidistant", "rms": float(rms), "K": k, "D": d.reshape(-1),
            "per_view_rms": errors}


def calibrate(objects, images, size):
    results = {"pinhole": calibrate_pinhole(objects, images, size)}
    try:
        results["fisheye"] = calibrate_fisheye(objects, images, size)
    except cv2.error as error:
        print(f"fisheye model failed ({error.msg.strip()}); keeping the pinhole result")
    return results


def recommended_model(results, tolerance=0.05):
    """Prefer fisheye (4 small, well-conditioned coefficients) unless pinhole fits clearly better."""
    if "fisheye" in results and results["fisheye"]["rms"] <= results["pinhole"]["rms"] * (1 + tolerance):
        return "fisheye"
    return "pinhole"


def undistort_maps(result, size):
    k, d = result["K"], result["D"]
    if result["distortion_model"] == "equidistant":
        new_k = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(k, d, size, np.eye(3), balance=0.0)
        return cv2.fisheye.initUndistortRectifyMap(k, d, np.eye(3), new_k, size, cv2.CV_16SC2)
    new_k, _ = cv2.getOptimalNewCameraMatrix(k, d, size, 0.0)
    return cv2.initUndistortRectifyMap(k, d, None, new_k, size, cv2.CV_16SC2)


def write_yaml(path, results, size, board, n_views, source):
    best = recommended_model(results)

    def entry(result):
        return {
            "distortion_model": result["distortion_model"],
            "rms_px": round(result["rms"], 4),
            "camera_matrix": {"rows": 3, "cols": 3, "data": [float(v) for v in result["K"].reshape(-1)]},
            "distortion_coefficients": {"rows": 1, "cols": len(result["D"]),
                                        "data": [float(v) for v in result["D"]]},
            "worst_view_rms_px": round(max(result["per_view_rms"]), 4),
        }

    doc = {
        "camera_name": "gopro",
        "image_width": int(size[0]),
        "image_height": int(size[1]),
        "recommended_model": best,
        "models": {name: entry(result) for name, result in results.items()},
        "board": board,
        "views": n_views,
        "source": source,
        "calibrated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return best


def suspect_views(result, names):
    """Views fitting much worse than the rest: usually a bent board, blur or a wrong detection."""
    errors = np.asarray(result["per_view_rms"])
    limit = max(1.0, 3 * float(np.median(errors)))
    return [(names[i], float(errors[i])) for i in np.flatnonzero(errors > limit)]


def report(results, names):
    for name, result in results.items():
        k = result["K"]
        print(f"{name:8s} rms {result['rms']:.3f} px  worst view {max(result['per_view_rms']):.3f} px  "
              f"fx {k[0, 0]:.1f} fy {k[1, 1]:.1f} cx {k[0, 2]:.1f} cy {k[1, 2]:.1f}")
    best = results[recommended_model(results)]
    suspects = suspect_views(best, names)
    for name, error in suspects:
        print(f"  suspect view {name}: {error:.2f} px (bent board or blur?) - remove it and recalibrate")
    return suspects


# ---------------------------------------------------------------------------
# Live session
# ---------------------------------------------------------------------------

class FrameSource:
    """Latest JPEG frame from gopro_receiver, decoded on demand."""

    def __init__(self, topic):
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CompressedImage

        rclpy.init()
        self._rclpy = rclpy
        self.node = rclpy.create_node("camera_calibration")
        self._lock = threading.Lock()
        self._jpeg, self._count, self.stamp = None, 0, 0.0
        self.node.create_subscription(CompressedImage, topic, self._on_image, qos_profile_sensor_data)
        self._spin = threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True)
        self._spin.start()

    def _on_image(self, msg):
        with self._lock:
            self._jpeg, self._count, self.stamp = bytes(msg.data), self._count + 1, time.monotonic()

    def latest(self):
        with self._lock:
            jpeg, count = self._jpeg, self._count
        if jpeg is None:
            return None, count
        return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), count

    def close(self):
        self.node.destroy_node()
        self._rclpy.try_shutdown()


class Detector(threading.Thread):
    """Runs the downscaled detection off the UI thread on the newest frame only."""

    def __init__(self, pattern):
        super().__init__(daemon=True)
        self.pattern = pattern
        self.inbox = queue.Queue(maxsize=1)
        self.result = (None, None)  # (frame id, corners)
        self.running = True

    def submit(self, frame_id, gray):
        try:
            self.inbox.put_nowait((frame_id, gray))
        except queue.Full:
            pass

    def run(self):
        while self.running:
            try:
                frame_id, gray = self.inbox.get(timeout=0.2)
            except queue.Empty:
                continue
            self.result = (frame_id, detect(gray, self.pattern, min(1.0, DETECT_WIDTH / gray.shape[1])))


def draw_status(image, lines, color=(255, 255, 255)):
    y = 30
    for line in lines:
        cv2.putText(image, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        y += 28


def live(args):
    pattern = inner_corners(args.cols, args.rows)
    board_points = object_points(args.cols, args.rows, args.square_mm / 1000)
    frames_dir = args.output.with_suffix("").parent / f"{args.output.stem}_frames"
    objects, images, features, saved = [], [], [], []
    size = None
    existing = sorted(frames_dir.glob("view_*.png")) if frames_dir.is_dir() else []
    if existing and not args.resume:
        raise ValueError(f"{frames_dir} already has {len(existing)} views; pass --resume to add to them "
                         "or choose another --output")
    for path in existing:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        corners = None if gray is None else detect(gray, pattern)
        if corners is None:
            print(f"{path.name}: board not found, ignored")
            continue
        size = size or gray.shape[::-1]
        objects.append(board_points)
        images.append(corners)
        features.append(view_features(corners, pattern, size))
        saved.append(path)
    next_index = int(existing[-1].stem.split("_")[1]) + 1 if existing else 0
    source = FrameSource(args.topic)
    detector = Detector(pattern)
    detector.start()
    results, view_model, undistort, maps, unsaved = None, None, False, None, False
    previous, still_since, last_capture, flash = None, None, 0.0, 0.0
    auto = not args.manual
    message = f"resumed {len(images)} views" if images else "waiting for frames on " + args.topic
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            frame, frame_id = source.latest()
            key = cv2.waitKey(15) & 0xFF
            if frame is None:
                blank = np.zeros((360, 960, 3), np.uint8)
                draw_status(blank, [message, "start: ros2 run cs577_gripper gopro_receiver "
                                    "--ros-args -p address:=<GoPro IP>", "q: quit"])
                cv2.imshow(WINDOW, blank)
                if key in (ord("q"), 27):
                    break
                continue
            if size is None:
                size = (frame.shape[1], frame.shape[0])
            elif size != (frame.shape[1], frame.shape[0]):
                raise RuntimeError(f"frame size changed from {size} to {frame.shape[1::-1]}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detector.submit(frame_id, gray)
            detected_id, corners = detector.result
            if detected_id is not None and frame_id - detected_id > 10:
                corners = None  # stale result: the detector fell behind

            now = time.monotonic()
            still = False
            if corners is not None:
                if previous is not None and np.mean(np.linalg.norm(corners - previous, axis=1)) < STILL_PX * (
                        frame.shape[1] / DETECT_WIDTH):
                    still_since = still_since or now
                    still = now - still_since > 0.3
                else:
                    still_since = None
                previous = corners
            else:
                previous, still_since = None, None

            capture = key == ord(" ")
            novel = corners is not None and is_novel(view_features(corners, pattern, size), features)
            if auto and corners is not None and still and novel and now - last_capture > 0.8:
                capture = True
            if capture and corners is not None:
                refined = detect(gray, pattern)
                if refined is None:
                    message = "full-resolution detection failed; hold steadier"
                else:
                    objects.append(board_points)
                    images.append(refined)
                    features.append(view_features(refined, pattern, size))
                    frames_dir.mkdir(parents=True, exist_ok=True)
                    path = frames_dir / f"view_{next_index:03d}.png"
                    next_index += 1
                    cv2.imwrite(str(path), frame)
                    saved.append(path)
                    last_capture, flash = now, now
                    message = f"captured view {len(images)}"
            elif capture:
                message = "board not detected"

            if key == ord("d") and images:
                objects.pop(), images.pop(), features.pop()
                saved.pop().unlink(missing_ok=True)
                message = f"deleted last view ({len(images)} left)"
            if key == ord("a"):
                auto = not auto
            if key == ord("c"):
                if len(images) < MIN_VIEWS:
                    message = f"need at least {MIN_VIEWS} views (have {len(images)})"
                else:
                    message = "calibrating..."
                    results = calibrate(objects, images, size)
                    suspects = report(results, [path.name for path in saved])
                    view_model = recommended_model(results)
                    maps = undistort_maps(results[view_model], size)
                    unsaved = True
                    message = " | ".join(f"{n} rms {r['rms']:.3f}px" for n, r in results.items())
                    if suspects:
                        message += f" | {len(suspects)} suspect views (see terminal)"
            if key == ord("m") and results and len(results) > 1:
                view_model = "fisheye" if view_model == "pinhole" else "pinhole"
                maps = undistort_maps(results[view_model], size)
            if key == ord("u") and maps is not None:
                undistort = not undistort
            if key == ord("s"):
                if results is None:
                    message = "press c to calibrate before saving"
                else:
                    best = write_yaml(args.output, results, size, board_spec(args), len(images), {
                        "topic": args.topic, "frames_dir": str(frames_dir)})
                    message = f"saved {args.output} (recommended: {best})"
                    unsaved = False
                    print(message)
            if key in (ord("q"), 27):
                break

            shown = cv2.remap(frame, *maps, cv2.INTER_LINEAR) if undistort and maps is not None else frame
            shown, covered = coverage_overlay(shown, images) if not undistort else (shown.copy(), 0.0)
            if corners is not None and not undistort:
                cv2.drawChessboardCorners(shown, pattern, corners.astype(np.float32).reshape(-1, 1, 2), True)
            if now - flash < 0.15:
                shown = cv2.addWeighted(shown, 0.5, np.full_like(shown, 255), 0.5, 0)
            state = ("still" if still else "moving") if corners is not None else "no board"
            hint = "new pose" if novel else "pose already captured - move/tilt the board" if corners is not None else ""
            draw_status(shown, [
                f"views {len(images)}/{TARGET_VIEWS}  coverage {covered:.0%}  auto {'ON' if auto else 'OFF'}  "
                f"board: {state} {hint}",
                message,
                f"undistort preview ({view_model})" if undistort else
                "space capture  a auto  d delete  c calibrate  u undistort  m model  s save  q quit",
            ])
            cv2.imshow(WINDOW, shown)
    finally:
        if unsaved:
            print(f"calibration was not saved; recalibrate offline with: python -m cs577_gripper.camera_calibration "
                  f"frames {frames_dir} --square-mm {args.square_mm} --cols {args.cols} --rows {args.rows}")
        detector.running = False
        cv2.destroyAllWindows()
        source.close()


def board_spec(args):
    nx, ny = inner_corners(args.cols, args.rows)
    return {"squares": [args.cols, args.rows], "inner_corners": [nx, ny], "square_mm": args.square_mm}


def from_frames(args):
    pattern = inner_corners(args.cols, args.rows)
    board_points = object_points(args.cols, args.rows, args.square_mm / 1000)
    objects, images, names, size = [], [], [], None
    paths = sorted(p for p in args.frames.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        if size is None:
            size = gray.shape[::-1]
        if gray.shape[::-1] != size:
            raise ValueError(f"{path}: image size differs from {size}")
        corners = detect(gray, pattern)
        if corners is None:
            print(f"{path.name}: board not found, skipped")
            continue
        objects.append(board_points)
        images.append(corners)
        names.append(path.name)
    if len(images) < MIN_VIEWS:
        raise ValueError(f"only {len(images)} usable views in {args.frames}; need {MIN_VIEWS}")
    results = calibrate(objects, images, size)
    report(results, names)
    best = write_yaml(args.output, results, size, board_spec(args), len(images), {"frames_dir": str(args.frames)})
    print(f"saved {args.output} (recommended: {best})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def board_args(p):
        p.add_argument("--cols", type=int, default=10, help="squares along the long side (default 10)")
        p.add_argument("--rows", type=int, default=7, help="squares along the short side (default 7)")

    p = sub.add_parser("board", help="write a printable checkerboard PDF")
    p.add_argument("output", type=Path)
    board_args(p)
    p.add_argument("--square-mm", type=float, default=20.0)
    p.add_argument("--paper", choices=("A4", "A3"), default="A4")

    for name, help_text in (("live", "calibrate from the live GoPro stream"),
                            ("frames", "recalibrate from saved frames")):
        p = sub.add_parser(name, help=help_text)
        if name == "frames":
            p.add_argument("frames", type=Path, help="directory of saved views")
        board_args(p)
        p.add_argument("--square-mm", type=float, required=True,
                       help="square size MEASURED on the printed board, in mm")
        p.add_argument("--output", type=Path, default=Path("config/gopro_intrinsics.yaml"))
        if name == "live":
            p.add_argument("--topic", default=TOPIC)
            p.add_argument("--manual", action="store_true", help="start with auto-capture off")
            p.add_argument("--resume", action="store_true",
                           help="load the views already saved for this --output and add new ones")

    args = parser.parse_args()
    try:
        if args.command == "board":
            write_board_pdf(args.output, args.cols, args.rows, args.square_mm, args.paper)
            print(args.output.resolve())
        elif args.command == "live":
            live(args)
        else:
            from_frames(args)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"camera calibration failed: {error}\n")


if __name__ == "__main__":
    main()
