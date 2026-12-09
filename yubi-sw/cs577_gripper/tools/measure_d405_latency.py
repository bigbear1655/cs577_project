"""Display the CS577 QR clock or measure D405 RGB latency to the workstation."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.qr_latency import measure_camera
from cs577_gripper.realsense import capture_rgb, find_d405, rgb_profiles


def clock_image(stamp_ms, box_size):
    import qrcode

    code = qrcode.QRCode(version=1, box_size=box_size, border=4,
                         error_correction=qrcode.constants.ERROR_CORRECT_L)
    code.add_data(f"CS577:{stamp_ms}")
    code.make(fit=True)
    return code.make_image().convert("L")


def show_clock(seconds):
    import tkinter as tk
    from PIL import ImageTk

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f"Cannot open the workstation display. Run the clock on the capture workstation. ({exc})") from exc
    root.title("CS577 QR latency clock")
    root.attributes("-topmost", True)
    root.configure(bg="white")
    root.bind("<Escape>", lambda _: root.destroy())
    tk.Label(root, text="Camera latency QR clock", font=("Sans", 22, "bold"), bg="white").pack(pady=(16, 0))
    code_label = tk.Label(root, bg="white", borderwidth=0)
    code_label.pack()
    available = min(root.winfo_screenwidth() - 40, root.winfo_screenheight() - 120)
    box_size = max(4, min(24, available // 33))

    def refresh():
        preview = ImageTk.PhotoImage(clock_image(time.monotonic_ns() // 1_000_000, box_size))
        code_label.configure(image=preview)
        code_label.preview = preview
        root.after(97, refresh)

    refresh()
    root.after(round(seconds * 1000), root.destroy)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--show-clock", action="store_true", help="Open the QR clock on the workstation monitor")
    mode.add_argument("--list-profiles", action="store_true", help="List supported D405 RGB8 modes")
    parser.add_argument("--serial", help="Select a D405 by serial number")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seconds", type=float, help="Duration in seconds (12 for measurement, 300 for clock)")
    args = parser.parse_args()
    seconds = args.seconds if args.seconds is not None else (300 if args.show_clock else 12)
    if not math.isfinite(seconds) or seconds <= 0 or min(args.width, args.height, args.fps) <= 0:
        parser.error("Duration, dimensions and frame rate must be positive")

    try:
        if args.show_clock:
            show_clock(seconds)
            return
        import pyrealsense2 as rs

        ctx = rs.context()
        device = find_d405(rs, ctx, args.serial)
        serial = device.get_info(rs.camera_info.serial_number)
        modes = rgb_profiles(rs, device)
        measurement_mode = args.width, args.height, args.fps
        if args.list_profiles:
            print(json.dumps({"serial": serial, "rgb8_modes_width_height_fps": modes}, indent=2))
            return
        if measurement_mode not in modes:
            raise ValueError(f"RGB8 mode {measurement_mode} is unavailable. Run with --list-profiles to see available modes.")
        cv2.setNumThreads(1)
        print(f"D405 RGB {args.width}x{args.height} at {args.fps} fps. Measuring after 2 s of warmup.",
              file=sys.stderr, flush=True)
        with capture_rgb(rs, ctx, serial, *measurement_mode) as next_frame:
            warmup = time.monotonic() + 2
            while time.monotonic() < warmup:
                next_frame(.1)

            def qr_frame(timeout):
                sample = next_frame(timeout)
                return None if sample is None else (sample.receive_ns, sample.rgb)

            result = measure_camera(qr_frame, time.monotonic_ns, seconds)
        result.update(camera_source="realsense_d405_rgb", stream_fps=args.fps, serial=serial)
        print(json.dumps(result, indent=2))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
