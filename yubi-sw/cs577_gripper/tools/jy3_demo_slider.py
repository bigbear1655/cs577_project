"""Replay JY_3 demo 30 continuously from the current left TCP pose."""

import argparse
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.calibration_teleop import send_left_pose
from tools.gripper_control import AXES, MAX_RPM, MIN_RPM, TICKS_PER_DEGREE
from tools.replay_jy3_arm import DEFAULT_ENCODERS, DEFAULT_POSES, load_trajectory, retime
from tools.replay_small_screw_arm import MAX_DEG_S, MAX_MM_S, Workspace, pose_error, robot_pose
from tools.replay_small_screw_finger import GripperReplay


HZ = 5
EPISODE = 30


def check_tracking(robot, workspace, goal, *, position_mm=12, rotation_deg=6):
    actual = robot_pose(robot)
    if actual[2] < workspace.floor:
        raise RuntimeError(f"현재 TCP Z {actual[2] * 1000:.1f} mm가 하한 {workspace.floor * 1000:.1f} mm 아래입니다.")
    mm, deg = pose_error(goal, actual)
    if mm > position_mm or deg > rotation_deg:
        raise RuntimeError(f"팔 추종 오차 {mm:.1f} mm / {deg:.1f}° (허용 {position_mm:g} mm / {rotation_deg:g}°)")
    return mm, deg


def play_demo(args, xyz, rotations, ticks, source_times, stop, messages):
    hand = None
    arm_sent = False
    failure = None
    result = ""
    try:
        initial = robot_pose(args.robot)
        workspace = Workspace(initial, xyz, rotations, args.min_base_z)
        workspace.check_plan()
        messages.put(("range", tuple(z * 1000 for z in (workspace.base_min[2], workspace.base_max[2]))))
        hand = GripperReplay(args.controller, tuple(AXES.values()))
        def still_at_start():
            if stop.is_set():
                raise InterruptedError("정지했습니다.")
            check_tracking(args.robot, workspace, initial, position_mm=2, rotation_deg=1)

        still_at_start()
        messages.put(("status", "그리퍼를 데모 시작 각도로 맞추는 중"))
        hand.enable(args.rpm)
        still_at_start()
        hand.settle(ticks[0], still_at_start)
        prior = initial
        next_step = time.monotonic()
        for index, (pose, tick) in enumerate(zip(workspace.targets, ticks, strict=True), 1):
            if stop.wait(max(0, next_step - time.monotonic())):
                raise InterruptedError("정지했습니다.")
            check_tracking(args.robot, workspace, prior)
            hand.renew()
            if stop.is_set():
                raise InterruptedError("정지했습니다.")
            # The hand server checks feedback before writing goals. Publish
            # the paired TCP goal as soon as it returns from that write.
            hand.move(tick)
            if stop.is_set():
                raise InterruptedError("정지했습니다.")
            next_step = time.monotonic() + 1 / HZ
            arm_sent = True
            send_left_pose(args.robot, pose.tolist())
            prior = pose
            degrees = [axis.angle(value) for axis, value in zip(AXES.values(), tick, strict=True)]
            messages.put(("frame", (source_times[index - 1], pose, degrees, index, len(ticks))))
        deadline = time.monotonic() + 1.5
        while True:
            if stop.wait(.1):
                raise InterruptedError("정지했습니다.")
            mm, deg = check_tracking(args.robot, workspace, prior)
            hand.renew()
            readback = hand.checked(hand.action("read_feedback"), True)
            motor_error = np.max(np.abs(readback - ticks[-1])) / TICKS_PER_DEGREE
            arrived = mm <= 2 and deg <= 1.5 and motor_error <= 2
            if arrived or time.monotonic() >= deadline:
                break
        result = (f"재생 완료  ·  마지막 TCP 오차 {mm:.1f} mm / {deg:.1f}°"
                  f"  ·  모터 최대 오차 {motor_error:.1f}°")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        failure = str(exc)
        if arm_sent:
            try:
                hold = robot_pose(args.robot)
                hold[2] = max(hold[2], args.min_base_z)
                send_left_pose(args.robot, hold)
            except (OSError, RuntimeError, ValueError, KeyError) as hold_error:
                failure += f"  ·  팔 정지 목표 전송 실패 ({hold_error})"
    finally:
        if hand is not None:
            try:
                hand.finish()
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                failure = f"{failure or result}  ·  모터 정리 확인 실패 ({exc})"
        messages.put(("done", failure or result))


def load_camera(episode, epoch, work):
    from cs577_gripper.export_lerobot import make_timeline, read_bag
    from cs577_gripper.policy_dataset import load_config

    config = load_config(ROOT / "config/jy3_umi.yaml")
    capture = next(c for c in config["captures"] if c.bag.parent.name == episode)
    streams, _ = read_bag(capture.bag, work, config["pose_frame"])
    camera = make_timeline(streams[0], epoch, -capture.gopro_minus_teensy_ms / 1000)
    valid = [i for i, path in enumerate(camera.values) if path is not None]
    return camera.times[valid], [camera.values[i] for i in valid]


class DemoPlayback:
    def __init__(self, root, args, joints, timeline, anchors, camera, motion):
        self.root, self.args = root, args
        self.joints, self.timeline, self.motion = joints, timeline, motion
        self.anchors = anchors
        self.camera_times, self.camera_paths = camera
        self.worker = None
        self.stop = Event()
        self.messages = SimpleQueue()
        self.closing = False
        self.shown_image = None

        root.title("JY_3 데모 30 · 공중 리플레이")
        root.geometry("1020x680+55+45")
        root.minsize(940, 610)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#eff3f6")
        style.configure("TLabel", background="#eff3f6", foreground="#152937", font=("Sans", 11))
        style.configure("Title.TLabel", font=("Sans", 21, "bold"))
        style.configure("Value.TLabel", font=("Monospace", 11))
        style.configure("Move.TButton", background="#14665c", foreground="white", padding=(12, 8))
        style.map("Move.TButton", background=[("disabled", "#697b80"), ("active", "#087c6e")])
        content = ttk.Frame(root, padding=20)
        content.pack(fill="both", expand=True)
        ttk.Label(content, text="데모 30 · 공중 리플레이", style="Title.TLabel").pack(anchor="w")
        panels = ttk.Frame(content)
        panels.pack(fill="both", expand=True, pady=(14, 10))
        self.image = tk.Label(panels, bg="#182631", fg="white", width=590, height=335)
        self.image.pack(side="left", fill="both", expand=True)
        details = ttk.Frame(panels, padding=(18, 0, 0, 0), width=310)
        details.pack(side="right", fill="y")
        self.selection = tk.StringVar()
        self.path_range = tk.StringVar()
        self.arm = tk.StringVar()
        self.fingers = tk.StringVar()
        for value, label_style in ((self.selection, "Title.TLabel"), (self.path_range, "TLabel"),
                                   (self.arm, "Value.TLabel"), (self.fingers, "Value.TLabel")):
            ttk.Label(details, textvariable=value, style=label_style, justify="left").pack(anchor="w", pady=(0, 12))
        ttk.Label(details, text=f"팔 {args.linear_mm_s:g} mm/s · {args.angular_deg_s:g}°/s\n"
                                f"모터 {args.rpm:g} RPM · Z 하한 {args.min_base_z * 1000:g} mm\n"
                                f"예상 재생 {(len(motion[2]) - 1) / HZ:.1f} s 이상").pack(anchor="w")
        self.seconds = tk.DoubleVar()
        self.scale = ttk.Scale(content, from_=0, to=timeline[-1] - timeline[0], variable=self.seconds,
                               command=self.select_time)
        self.scale.pack(fill="x", pady=(4, 8))
        jumps = ttk.Frame(content)
        jumps.pack(fill="x")
        for label, stamp in (("처음", timeline[0]), ("첫 잡기", anchors[0]), ("들어 올릴 때 잡기", anchors[-1]),
                             ("마지막", timeline[-1])):
            ttk.Button(jumps, text=label, command=lambda t=stamp: self.jump(t)).pack(side="left", padx=(0, 8))
        actions = ttk.Frame(content)
        actions.pack(fill="x", pady=(12, 8))
        self.play_button = ttk.Button(actions, text="현재 자세에서 처음부터 재생", style="Move.TButton", command=self.play)
        self.play_button.pack(side="left", padx=(0, 10))
        self.stop_button = ttk.Button(actions, text="정지", command=self.stop.set, state="disabled")
        self.stop_button.pack(side="left")
        self.status = tk.StringVar(value="재생 버튼을 누르면 현재 TCP에서 시작합니다. 슬라이더는 영상 확인용입니다.")
        ttk.Label(content, textvariable=self.status, wraplength=950).pack(anchor="w")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _: self.stop.set())
        self.select_time("0")
        root.after(60, self.poll)

    def select_time(self, seconds):
        if self.worker is None:
            index = int(np.argmin(np.abs(self.timeline - self.timeline[0] - float(seconds))))
            self.show_time(self.timeline[index], self.joints[index])

    def show_time(self, stamp, joints, target=None):
        relative = stamp - self.timeline[0]
        grasp = np.min(np.abs(self.anchors - stamp)) < 1e-8
        self.selection.set(f"{relative:.3f} s" + ("  ·  잡기" if grasp else ""))
        n = int(np.argmin(np.abs(self.camera_times - stamp)))
        if n != self.shown_image:
            with Image.open(self.camera_paths[n]) as image:
                image.thumbnail((590, 365), Image.Resampling.LANCZOS)
                preview = ImageTk.PhotoImage(image)
            self.image.configure(image=preview)
            self.image.preview = preview
            self.shown_image = n
        self.fingers.set("손가락 목표\n" + "\n".join(
            f"{index}  {angle:5.1f}°" for index, angle in enumerate(joints, 1)
        ))
        video_time = f"영상 시각 {self.camera_times[n]-self.timeline[0]:.3f} s"
        if target is None:
            self.arm.set(video_time)
        else:
            position = " ".join(f"{v * 1000:7.1f}" for v in target[:3])
            self.arm.set(f"TCP 목표 XYZ (mm)\n{position}\n{video_time}")

    def jump(self, stamp):
        if self.worker is None:
            self.seconds.set(float(stamp - self.timeline[0]))
            self.select_time(self.seconds.get())

    def play(self):
        if self.worker is not None:
            return
        self.jump(self.timeline[0])
        self.stop.clear()
        self.worker = Thread(target=play_demo, args=(self.args, *self.motion, self.stop, self.messages))
        for widget in (self.scale, self.play_button):
            widget.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.path_range.set("")
        self.status.set("현재 자세 확인 중")
        self.worker.start()

    def poll(self):
        try:
            while True:
                kind, payload = self.messages.get_nowait()
                if kind == "range":
                    self.path_range.set(f"예정 TCP Z  {payload[0]:.1f}–{payload[1]:.1f} mm")
                elif kind == "frame":
                    stamp, target, joints, step, total = payload
                    self.seconds.set(float(stamp - self.timeline[0]))
                    self.show_time(stamp, joints, target)
                    self.status.set(f"재생 중  {step} / {total}")
                elif kind == "status":
                    self.status.set(payload)
                elif kind == "done":
                    self.status.set(payload)
                    self.worker.join()
                    self.worker = None
                    if self.closing:
                        self.root.destroy()
                        return
                    for widget in (self.scale, self.play_button):
                        widget.configure(state="normal")
                    self.stop_button.configure(state="disabled")
        except Empty:
            self.root.after(60, self.poll)

    def close(self):
        if self.worker is None:
            self.root.destroy()
        else:
            self.closing = True
            self.stop.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="http://172.21.0.1:5001")
    parser.add_argument("--controller", default="http://127.0.0.1:8766")
    parser.add_argument("--min-base-z", type=float, default=.070)
    parser.add_argument("--linear-mm-s", type=float, default=10)
    parser.add_argument("--angular-deg-s", type=float, default=6)
    parser.add_argument("--rpm", type=float, default=20)
    args = parser.parse_args()
    if not (math.isfinite(args.min_base_z) and 0 < args.linear_mm_s <= MAX_MM_S
            and 0 < args.angular_deg_s <= MAX_DEG_S and MIN_RPM <= args.rpm <= MAX_RPM):
        parser.error("Use a finite Z floor and motion speeds within the replay limits")
    try:
        episode, poses, joints, _, timeline, epoch, anchors = load_trajectory(
            DEFAULT_POSES, DEFAULT_ENCODERS, EPISODE, include_timing=True,
        )
        if not len(anchors):
            raise ValueError("Demo 30 grasp waypoints are missing")
        xyz, rotations, ticks, phase = retime(
            poses, joints, HZ, args.rpm, linear_mm_s=args.linear_mm_s, angular_deg_s=args.angular_deg_s,
            include_phase=True,
        )
        source_times = np.interp(phase, np.arange(len(timeline)), timeline)
        with TemporaryDirectory(prefix="jy3-demo-slider-") as work:
            camera = load_camera(episode, epoch, Path(work))
            root = tk.Tk()
            app = DemoPlayback(root, args, joints, timeline, anchors, camera, (xyz, rotations, ticks, source_times))
            try:
                root.mainloop()
            finally:
                app.stop.set()
                if app.worker is not None:
                    app.worker.join()
    except (ImportError, KeyError, OSError, RuntimeError, ValueError, tk.TclError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
