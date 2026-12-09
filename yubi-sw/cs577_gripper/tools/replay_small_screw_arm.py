"""Audit and replay Small Screw TCP motion with the left Panda and gripper."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.calibration_teleop import send_left_pose  # noqa: E402
from cs577_gripper.franka_tcp import DESK_FROM_POLICY_AXES, desk_to_policy_tcp, left_tcp_poses, read_state  # noqa: E402
from cs577_gripper.relative import vector_to_rotation  # noqa: E402
from tools.replay_small_screw_finger import (  # noqa: E402
    AXES, DEFAULT_DATASET, MAX_RPM, MIN_RPM, GripperReplay, interrupted, load_trajectory,
)

# TCP command limits for the first supervised replay.
MAX_MM_S = 25.0
MAX_DEG_S = 15.0
TRACKING_MM = 7.0
TRACKING_DEG = 2.5
TRACKING_WAIT_S = 1.0
TRACKING_POLL_S = .04
WORKSPACE_FEEDBACK_MM = 5.0
WORKSPACE_FEEDBACK_DEG = 2.5
START_MM = 2.0
START_DEG = 1.0


def split_pose(rows):
    arr = np.asarray(rows, dtype=float)
    if (arr.shape[-1:] != (7,) or not np.isfinite(arr).all()
            or np.any(np.abs(np.linalg.norm(arr[..., 3:], axis=-1) - 1) > .002)):
        raise ValueError("Expected finite [x, y, z, qx, qy, qz, qw] poses with unit quaternions")
    return arr[..., :3], Rotation.from_quat(arr[..., 3:])


def relative_to(reference, rows):
    xyz, rot = split_pose(rows)
    origin, axes = split_pose(reference)
    inverse = axes.inv()
    return inverse.apply(xyz - origin), (inverse * rot).as_rotvec()


def pose_rows(xyz, rotation):
    return np.concatenate((xyz, rotation.as_quat()), axis=-1)


def summarize_episode(rows, tags):
    xyz, rot = split_pose(rows)
    dp = np.diff(xyz, axis=0) * 1000
    dr = (rot[:-1].inv() * rot[1:]).as_rotvec()
    distance = np.linalg.norm(dp, axis=1)
    degrees = np.degrees(np.linalg.norm(dr, axis=1))
    # A large V-shaped change can indicate a tracking glitch. Report the row, not just the amplitude.
    reversals = {}
    for label, steps, size, floor in (("xyz", dp, distance, 6.0),
                                       ("rotation", np.degrees(dr), degrees, 2.0)):
        cosine = np.sum(steps[:-1] * steps[1:], axis=1) / np.maximum(size[:-1] * size[1:], 1e-10)
        reversals[label] = (np.flatnonzero((cosine < -.5) & (np.minimum(size[:-1], size[1:]) > floor)) + 1).tolist()
    result = {
        "rows": len(rows), "max_xyz_step_mm": float(distance.max()),
        "max_xyz_step_to_row": int(distance.argmax() + 1), "max_rotation_step_deg": float(degrees.max()),
        "max_rotation_step_to_row": int(degrees.argmax() + 1), "single_row_reversals": reversals,
    }
    fresh = tags[:, 9] == 1
    if fresh.any():
        xyz_tag = xyz[fresh] + rot[fresh].apply(tags[fresh, :3])
        rot_tag = rot[fresh] * vector_to_rotation(tags[fresh, 3:9], "rot6d")
        result["fixed_tag_id5_consistency"] = {
            "visible_rows": int(fresh.sum()),
            "p90_xyz_from_median_mm": float(np.quantile(np.linalg.norm(xyz_tag - np.median(xyz_tag, axis=0),
                                                                      axis=1), .9) * 1000),
            "p90_rotation_from_mean_deg": float(np.degrees(np.quantile((rot_tag.mean().inv() * rot_tag).magnitude(), .9))),
        }
    return result, distance, degrees


def audit_dataset(folder, selected):
    meta = json.loads((folder / "dataset.json").read_text())
    if (meta["tcp_pose_frame"], meta["tag_pose_frame"], meta["translation"], meta["tag_ids"]) != (
            "pico_origin", "tcp", "metres", [5, 4]):
        raise ValueError("Expected a Pico-origin TCP trajectory and metric TCP-relative tags 5 and 4")
    summary, distance, degrees, xyz, rotation = [], [], [], [], []
    with np.load(folder / "episodes.npz", allow_pickle=False) as data:
        keys = sorted(key for key in data.files if key.endswith("/state"))
        for key in keys:
            name = key.split("/", 1)[0]
            rows = data[key][:, :7].astype(float)
            if len(rows) < 2:
                continue
            metrics, mm, deg = summarize_episode(rows, data[key.removesuffix("state") + "tags"])
            summary.append({"episode": name, **metrics})
            distance.extend(mm)
            degrees.extend(deg)
            dx, dr = relative_to(rows[0], rows)
            xyz.extend(dx * 1000)
            rotation.extend(np.degrees(dr))
            if name == selected:
                demo_rows, selected_summary = rows, metrics
    estimates = {
        "episodes": len({row["episode"] for row in summary}),
        "samples": len(xyz), "step_percentiles": [50, 95, 99, 99.9, 100],
        "xyz_step_mm": np.percentile(distance, [50, 95, 99, 99.9, 100]).tolist(),
        "rotation_step_deg": np.percentile(degrees, [50, 95, 99, 99.9, 100]).tolist(),
        "start_tcp_xyz_min_mm": np.min(xyz, axis=0).tolist(),
        "start_tcp_xyz_max_mm": np.max(xyz, axis=0).tolist(),
        "start_tcp_rotvec_min_deg": np.min(rotation, axis=0).tolist(),
        "start_tcp_rotvec_max_deg": np.max(rotation, axis=0).tolist(),
        "per_episode": summary,
    }
    return demo_rows, selected_summary, estimates


def retime(xyz, rotvec, fingers, hz):
    """Subdivide fast segments without dropping any arm or finger sample."""
    xyz_steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1) * 1000
    rot_steps = np.degrees(np.linalg.norm(np.diff(rotvec, axis=0), axis=1))
    intervals = np.maximum(1, np.ceil(hz * np.maximum(xyz_steps / MAX_MM_S, rot_steps / MAX_DEG_S))).astype(int)
    rows = np.r_[0.0, np.concatenate([i + np.arange(1, n + 1) / n for i, n in enumerate(intervals)])]
    source = np.arange(len(xyz))
    pos = np.column_stack([np.interp(rows, source, x) for x in xyz.T])
    angles = np.column_stack([np.interp(rows, source, r) for r in rotvec.T])
    ticks = np.column_stack([np.interp(rows, source, g) for g in fingers.T]).round().astype(int)
    return pos, angles, ticks


class Workspace:
    def __init__(self, desk_start, xyz, rotvec, min_base_z):
        self.anchor = np.asarray(desk_start, dtype=float)
        split_pose(self.anchor)
        self.policy_anchor = desk_to_policy_tcp(self.anchor.tolist())
        origin, rotation = split_pose(self.policy_anchor)
        self.targets = pose_rows(origin + rotation.apply(xyz),
                                 rotation * Rotation.from_rotvec(rotvec) * DESK_FROM_POLICY_AXES.inv())
        self.local_min, self.local_max = xyz.min(axis=0), xyz.max(axis=0)
        self.rot_min, self.rot_max = rotvec.min(axis=0), rotvec.max(axis=0)
        self.rot_radius = np.linalg.norm(rotvec, axis=1).max()
        self.base_min, self.base_max = self.targets[:, :3].min(axis=0), self.targets[:, :3].max(axis=0)
        self.floor = min_base_z

    def bounds(self):
        return {"base_xyz_min_m": self.base_min.tolist(), "base_xyz_max_m": self.base_max.tolist(),
                "start_tcp_xyz_min_mm": (self.local_min * 1000).tolist(),
                "start_tcp_xyz_max_mm": (self.local_max * 1000).tolist(),
                "start_tcp_rotvec_min_deg": np.degrees(self.rot_min).tolist(),
                "start_tcp_rotvec_max_deg": np.degrees(self.rot_max).tolist(),
                "rotation_radius_deg": float(np.degrees(self.rot_radius)), "min_base_z_m": self.floor}

    def check_plan(self):
        min_z = self.base_min[2]
        if self.floor is not None and min_z < self.floor:
            raise RuntimeError(f"Lowest planned TCP z={min_z:.5f} m is below the reviewed floor "
                               f"{self.floor:.5f} m by {(self.floor - min_z) * 1000:.2f} mm")
        for target in self.targets:
            self.check(target)

    def check(self, desk_pose, *, observed=False):
        xyz, rotvec = relative_to(self.policy_anchor, desk_to_policy_tcp(np.asarray(desk_pose).tolist()))
        base = np.asarray(desk_pose)[:3]
        # Use slack for physical feedback only. The reviewed Z floor always applies.
        dx = WORKSPACE_FEEDBACK_MM / 1000 if observed else 1e-9
        dr = math.radians(WORKSPACE_FEEDBACK_DEG) if observed else 1e-9
        if self.floor is not None and base[2] < self.floor:
            raise RuntimeError(f"TCP z={base[2]:.5f} m is below the reviewed floor {self.floor:.5f} m")
        if (np.any(base < self.base_min - dx) or np.any(base > self.base_max + dx)
                or np.any(xyz < self.local_min - dx) or np.any(xyz > self.local_max + dx)
                or np.any(rotvec < self.rot_min - dr) or np.any(rotvec > self.rot_max + dr)
                or np.linalg.norm(rotvec) > self.rot_radius + dr):
            raise RuntimeError(f"TCP position or rotation is outside the demo workspace: {list(desk_pose)}")


def robot_pose(url):
    state = read_state(url, timeout=.5)
    row = left_tcp_poses(state)["desk_tcp_pose"]
    split_pose(row)
    return row


def pose_error(reference, current):
    xyz, rotvec = relative_to(reference, current)
    return np.linalg.norm(xyz) * 1000, math.degrees(np.linalg.norm(rotvec))


def check_start_pose(workspace, current):
    mm, deg = pose_error(workspace.anchor, current)
    if mm > START_MM or deg > START_DEG:
        raise RuntimeError(f"Start-pose check: left TCP is {mm:.2f} mm and {deg:.2f}° from the reviewed start "
                           f"(allowed {START_MM:g} mm and {START_DEG:g}°). "
                           "Return to the reviewed pose or capture a new start report.")
    workspace.check(current, observed=True)


def wait_for_tracking(robot, workspace, control, reference):
    """Keep the previous targets while allowing the TCP to catch up."""
    wait_started = None
    while True:
        current = robot_pose(robot)
        workspace.check(current, observed=True)
        mm, deg = pose_error(reference, current)
        now = time.monotonic()
        if mm <= TRACKING_MM and deg <= TRACKING_DEG:
            return current, 0.0 if wait_started is None else now - wait_started
        if wait_started is None:
            wait_started = now
        remaining = TRACKING_WAIT_S - (now - wait_started)
        if remaining <= 0:
            raise RuntimeError(f"Left TCP did not catch up after {TRACKING_WAIT_S:g} s "
                               f"({mm:.2f} mm, {deg:.2f}°, limits {TRACKING_MM:g} mm, {TRACKING_DEG:g}°)")
        control.renew()
        time.sleep(min(remaining, TRACKING_POLL_S))


def execute(args, workspace, fingers, report):
    workspace.check_plan()
    check_start_pose(workspace, robot_pose(args.robot))
    control = GripperReplay(args.controller, tuple(AXES.values()))
    retracted = report.get("finger_mode", "retracted") == "retracted"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    label = "retracted" if retracted else "all_axes"
    output = args.dataset.parent / "replays" / f"arm_{label}_{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report["commands"] = []
    last_goal = None
    try:
        control.enable(args.rpm)

        def arm_at_start():
            check_start_pose(workspace, robot_pose(args.robot))

        if retracted:
            parked = control.initial.copy()
            parked[2:] = fingers[0, 2:]
            control.settle(parked, arm_at_start)
        control.settle(fingers[0], arm_at_start)
        period = 1 / args.hz
        last_arm_sent = last_gripper_sent = -math.inf
        started = time.monotonic()
        for target, ticks in zip(workspace.targets, fingers, strict=True):
            control.renew()
            # Account for the preceding HTTP and serial work in the command period.
            time.sleep(max(0.0, last_gripper_sent + period - time.monotonic()))
            if last_goal is None:
                current = robot_pose(args.robot)
                check_start_pose(workspace, current)
                tracking_wait_s = 0.0
            else:
                current, tracking_wait_s = wait_for_tracking(args.robot, workspace, control, last_goal)
            workspace.check(target)
            last_gripper_sent = time.monotonic()
            observed_ticks = control.move(ticks)
            time.sleep(max(0.0, last_arm_sent + period - time.monotonic()))
            last_goal = target.tolist()
            last_arm_sent = time.monotonic()
            send_left_pose(args.robot, last_goal)
            report["commands"].append({"tcp_goal": last_goal, "tcp_observed_before": current,
                                       "target_ticks": ticks.tolist(), "observed_ticks": observed_ticks.tolist(),
                                       "elapsed_s": last_arm_sent - started,
                                       "gripper_elapsed_s": last_gripper_sent - started,
                                       "tracking_wait_s": tracking_wait_s})
        current, report["end_tracking_wait_s"] = wait_for_tracking(args.robot, workspace, control, last_goal)
        report["end_desk_tcp"] = current
    except (Exception, KeyboardInterrupt) as exc:
        report["failure"] = str(exc) or type(exc).__name__
        if last_goal is not None:
            try:
                hold = robot_pose(args.robot)
                workspace.check(hold)
                send_left_pose(args.robot, hold)
                report["hold_desk_tcp"] = hold
            except (Exception, KeyboardInterrupt) as hold_error:
                report["hold_error"] = str(hold_error)
        raise
    finally:
        try:
            report["released_ticks"] = control.finish().tolist()
        except (Exception, KeyboardInterrupt) as exc:
            report["gripper_cleanup_error"] = str(exc) or type(exc).__name__
            if "failure" not in report:
                raise
        finally:
            write_report(output, report)
            print(f"Saved replay feedback to {output}", flush=True)


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--episode", default="30", help="capture-order number or episode ID")
    parser.add_argument("--hz", type=float, default=10)
    parser.add_argument("--rpm", type=float, default=100)
    parser.add_argument("--close-offset-deg", type=float, default=2)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--retracted-fingers", dest="finger_mode", action="store_const", const="retracted",
                           default="retracted", help="hold IDs 3 and 4 at maximum retraction (default)")
    selection.add_argument("--all", dest="finger_mode", action="store_const", const="all",
                           help="replay the recorded motion of all four gripper motors")
    parser.add_argument("--robot", help="HTTP server for the physical left Franka")
    parser.add_argument("--controller", default="http://127.0.0.1:8766")
    anchor = parser.add_mutually_exclusive_group()
    anchor.add_argument("--start-desk-pose", nargs=7, type=float, metavar="POSE")
    anchor.add_argument("--start-report", type=Path, help="Reuse the start TCP from a reviewed preflight report")
    parser.add_argument("--min-base-z", type=float,
                        help="Reviewed lowest allowed TCP height in robot base metres")
    parser.add_argument("--output", type=Path, help="Save the preflight report")
    parser.add_argument("--execute", action="store_true", help="Send commands for a reviewed start pose and Z floor")
    args = parser.parse_args()
    if (not 0 < args.hz <= 10 or not MIN_RPM <= args.rpm <= MAX_RPM or not math.isfinite(args.close_offset_deg)
            or args.close_offset_deg < 0 or (args.min_base_z is not None and not math.isfinite(args.min_base_z))):
        parser.error("Use 0 < hz <= 10, a valid rpm and finite pose/offset limits")
    if args.execute and (not args.robot or not args.start_report or args.output):
        parser.error("--execute requires --robot and --start-report. --output is for preflight only")
    try:
        axes = tuple(AXES.values())
        retracted = args.finger_mode == "retracted"
        episode, fingers, fps = load_trajectory(args.dataset, args.episode, axes[:2] if retracted else axes,
                                                close_offset_deg=args.close_offset_deg)
        if retracted:
            fingers = np.column_stack((fingers, np.full(len(fingers), AXES[3].maximum),
                                       np.full(len(fingers), AXES[4].minimum)))
        demo, metrics, dataset = audit_dataset(args.dataset, episode)
        if len(demo) != len(fingers):
            raise RuntimeError("The arm and finger channels have different frame counts")
        xyz, rotvec = relative_to(demo[0], demo)
        xyz, rotvec, fingers = retime(xyz, rotvec, fingers, args.hz)
        report = {
            "episode": episode, "source_hz": fps, "command_hz": args.hz, "gripper_rpm": args.rpm,
            "close_offset_deg": args.close_offset_deg, "replay_samples": len(xyz),
            "nominal_duration_s": (len(xyz) - 1) / args.hz,
            "linear_cap_mm_s": MAX_MM_S, "angular_cap_deg_s": MAX_DEG_S,
            "tracking_limit_mm": TRACKING_MM, "tracking_limit_deg": TRACKING_DEG,
            "finger_mode": args.finger_mode, "selected_audit": metrics, "dataset_audit": dataset,
        }
        if retracted:
            report["fixed_fingers_deg"] = {"3": AXES[3].high, "4": AXES[4].low}
        start = args.start_desk_pose
        floor = args.min_base_z
        if args.start_report:
            approved = json.loads(args.start_report.read_text())
            previous_check = approved.get("preflight", {})
            if args.execute and previous_check.get("status") == "rejected":
                raise RuntimeError(f"Preflight report was rejected: {previous_check['reason']}")
            start = approved["start_desk_tcp"]
            if floor is None:
                floor = approved["workspace"]["min_base_z_m"]
        elif args.robot and start is None:
            start = robot_pose(args.robot)
        anchored = start is not None
        if start is None:
            start = [0, 0, 0, 0, 0, 0, 1]
        workspace = Workspace(start, xyz, rotvec, floor if anchored else None)
        report["workspace"] = workspace.bounds()
        if anchored:
            report["start_desk_tcp"] = start
            digest = hashlib.sha256(workspace.targets.astype("<f8").tobytes())
            digest.update(fingers.astype("<i8").tobytes())
            report["targets_sha256"] = digest.hexdigest()
        else:
            for key in ("base_xyz_min_m", "base_xyz_max_m", "min_base_z_m"):
                report["workspace"].pop(key)
        try:
            workspace.check_plan()
            if any(metrics["single_row_reversals"].values()):
                raise RuntimeError("Selected demo contains a sharp isolated reversal. Inspect the audit before replay.")
        except RuntimeError as exc:
            if args.output:
                report["preflight"] = {"status": "rejected", "reason": str(exc)}
                write_report(args.output, report)
                raise RuntimeError(f"{exc}. Rejected preflight saved to {args.output}") from exc
            raise
        report["preflight"] = {"status": "ready" if anchored and floor is not None else "preview_only"}
        if args.output:
            write_report(args.output, report)
        print(json.dumps({key: value for key, value in report.items() if key != "dataset_audit"},
                         indent=2, allow_nan=False), flush=True)
        if not args.execute:
            return
        if floor is None or not math.isfinite(floor):
            raise RuntimeError("The reviewed preflight must include a finite TCP Z floor")
        if approved.get("finger_mode", "retracted") != args.finger_mode:
            raise RuntimeError("Use the same finger option as in the reviewed preflight")
        for key in ("episode", "command_hz", "gripper_rpm", "close_offset_deg", "workspace", "targets_sha256"):
            if approved[key] != report[key]:
                raise RuntimeError(f"Reviewed preflight does not match this execution: {key}")
        signal.signal(signal.SIGTERM, interrupted)
        execute(args, workspace, fingers, report)
    except (KeyError, OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
        parser.exit(1, f"{parser.prog}: {exc or 'interrupted'}\n")


if __name__ == "__main__":
    main()
