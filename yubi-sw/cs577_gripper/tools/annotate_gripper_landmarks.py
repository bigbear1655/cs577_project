"""Open Demo 30 and the robot reference for marking corresponding gripper landmarks."""

import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2


ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "reviews/jy/small_screw_diffusion/encoder_check"
ROBOT_CAPTURE = CHECKS / "absolute_reference_20261206T221752_KST"
WIDTH, HEIGHT = 960, 540
CROP = [510, 332, 210, 111]
MARKERS = ("pad_inner_tip", "housing_outer_corner")


def jpeg(image):
    if image is None:
        raise ValueError("Could not decode a landmark reference image")
    if image.shape[:2] != (HEIGHT, WIDTH):
        image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 97])
    if not ok:
        raise ValueError("Could not encode a landmark reference image")
    return encoded.tobytes()


def load_references():
    report = json.loads((CHECKS / "absolute_angle_fit.json").read_text())
    episode = report["episodes"][29]
    video = ROOT / "reviews/jy/small_screw_JY" / episode["episode"] / "video.mp4"
    frame = episode["near_start_comparison_frame"]
    reader = cv2.VideoCapture(str(video))
    try:
        reader.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, demo = reader.read()
        if not ok or round(reader.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
            raise ValueError(f"Could not read Demo 30 frame {frame}")
    finally:
        reader.release()

    manifest = json.loads((ROBOT_CAPTURE / "manifest.json").read_text())
    sample = next(item for item in manifest["samples"] if item["name"] == "demo_check")
    robot = ROBOT_CAPTURE / sample["image"]
    images = {"demo": jpeg(demo), "robot": jpeg(cv2.imread(str(robot)))}
    source = {
        "demo": {"episode": episode["episode"], "frame_index": frame, "video": str(video.relative_to(ROOT))},
        "robot": {"image": str(robot.relative_to(ROOT)), "motor_angles_deg": sample["observed_deg"]},
    }
    return images, source


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, images, source, output, **kwargs):
        self.images = images
        self.source = source
        self.output = output
        super().__init__(*args, **kwargs)

    def respond(self, code, mime, body):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, code, payload):
        self.respond(code, "application/json; charset=utf-8", json.dumps(payload).encode())

    def do_GET(self):
        if self.path == "/":
            self.respond(200, "text/html; charset=utf-8", Path(__file__).with_suffix(".html").read_bytes())
        elif self.path == "/api/config":
            saved = json.loads(self.output.read_text()) if self.output.exists() else None
            marks = saved["landmarks_px"] if saved and saved.get("sources") == self.source else None
            self.send_json(200, {"crop": CROP, "sources": self.source, "landmarks_px": marks})
        elif self.path in ("/demo.jpg", "/robot.jpg"):
            self.respond(200, "image/jpeg", self.images[self.path[1:-4]])
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/save":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < size <= 2048:
                raise ValueError("Expected a small JSON request")
            points = json.loads(self.rfile.read(size))
            if not isinstance(points, dict) or set(points) != set(self.source):
                raise ValueError("Both reference images need landmarks")
            for marks in points.values():
                if not isinstance(marks, dict) or set(marks) != set(MARKERS):
                    raise ValueError("Mark both the pad and the housing in each image")
                for px in marks.values():
                    if (not isinstance(px, list) or len(px) != 2 or any(type(v) is not int for v in px)
                            or not 0 <= px[0] < WIDTH or not 0 <= px[1] < HEIGHT):
                        raise ValueError("Landmarks must be integer pixel coordinates inside the image")
        except (TypeError, ValueError) as exc:
            self.send_json(400, {"error": str(exc)})
            return

        payload = {"image_size_px": [WIDTH, HEIGHT], "sources": self.source, "landmarks_px": points}
        try:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.output.parent, delete=False) as stream:
                json.dump(payload, stream, indent=2)
                stream.write("\n")
                pending = Path(stream.name)
            pending.replace(self.output)
        except OSError as exc:
            self.send_json(500, {"error": str(exc)})
            return
        self.send_json(200, {"path": str(self.output)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--output", type=Path, default=CHECKS / "absolute_landmarks_manual.json")
    args = parser.parse_args()
    images, source = load_references()
    handler = partial(Handler, images=images, source=source, output=args.output.resolve())
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
