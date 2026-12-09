"""Replay the Small Screw demos in MuJoCo and measure grasp and thread motion."""

import argparse
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.franka_tcp import DESK_FROM_POLICY_AXES  # noqa: E402
from cs577_gripper.relative import vector_to_rotation  # noqa: E402
from cs577_gripper.transforms import compose, inverse, pose, tcp_from_camera  # noqa: E402
from tools.gripper_control import AXES  # noqa: E402
from tools.retime_small_screw_dataset import retime_states  # noqa: E402
from tools.sim_small_screw import ARM_SEED, OUTPUT, PITCH_PER_RAD, RACK_JOINTS, set_camera  # noqa: E402


FPS = 30
REVIEW = ROOT / "reviews/jy"
DATASET = REVIEW / "small_screw_diffusion"
TAGGED = DATASET / "dataset_encoder_absolute_width_per_episode/episodes.npz"
MOTION = DATASET / "dataset_encoder_absolute_100rpm_width_per_episode/episodes.npz"
CALIBRATION = REVIEW / "robot_camera_calibration"
BOARD = CALIBRATION / "20261206T144604Z/small_screw_start_views.json"
HAND_EYE = CALIBRATION / "20261206T122328Z/calibration.json"
HANDHELD = ROOT / "hardware/handheld_gripper_description/urdf/handheld_gripper.urdf"
MOTOR_MAP = ROOT / "hardware/robot_gripper_description/urdf/motor_map.json"
GALLERY = ROOT / "hardware/sim/small_screw_replay.html"
RADIUS = json.loads(MOTOR_MAP.read_text())["pinion_pitch_radius_m"]
DUAL_CONTACT_S = .03
SCREW_DOWN_MM = 2.0
SEATED_TOLERANCE_MM = 1.5


def tag_pose(tags):
    return tags[:, :3], vector_to_rotation(tags[:, 3:9], "rot6d")


def load_episodes(tagged, motion, *, tracked_board=False, board_tag_pose=None):
    meta = json.loads(tagged.with_name("dataset.json").read_text())
    if (meta["fps"], meta["tag_ids"], meta["tcp_pose_frame"], meta["tag_pose_frame"]) != (FPS, [5, 4], "pico_origin", "tcp"):
        raise ValueError("Expected 30 Hz handheld TCP poses and TCP-relative tags 5 and 4")
    motion_meta = json.loads(motion.with_name("dataset.json").read_text())
    if motion_meta["fps"] != FPS:
        raise ValueError("The motor-speed-limited trajectories must be at 30 Hz")
    world_from_board = pose(board_tag_pose if board_tag_pose is not None else
                            json.loads(BOARD.read_text())["base_from_tag_using_prior_camera_calibration"])
    policy_from_camera = pose(json.loads(HAND_EYE.read_text())["tcp_from_gopro_optical"])
    camera_from_desk = inverse(compose((np.zeros(3), DESK_FROM_POLICY_AXES), policy_from_camera))
    handheld_from_camera = tcp_from_camera(HANDHELD, "handheld_root")
    episodes = []
    retiming = motion_meta.get("retiming") if tracked_board else None
    original_timing = np.load(retiming["source"], allow_pickle=False) if retiming else nullcontext(None)
    with np.load(tagged, allow_pickle=False) as original, np.load(motion, allow_pickle=False) as replay, original_timing as motor_source:
        state_keys = sorted(key for key in original.files if key.endswith("/state"))
        if not state_keys or set(state_keys) != {key for key in replay.files if key.endswith("/state")}:
            raise ValueError("The source and retimed episode sets must match")
        for i, key in enumerate(state_keys, 1):
            states, tags = original[key], original[key.removesuffix("state") + "tags"]
            retimed = replay[key]
            if not np.allclose(states[0], retimed[0], atol=1e-5):
                raise ValueError(f"{key}: the original and retimed starts differ")
            board_rows = np.flatnonzero(tags[:, 9] > .5)
            if not len(board_rows):
                raise ValueError(f"{key}: fixed base tag is never visible")
            first = board_rows[0]
            anchors = board_rows if tracked_board else board_rows[board_rows <= first + 11]
            pico_from_board = compose((states[anchors, :3], Rotation.from_quat(states[anchors, 3:7])), tag_pose(tags[anchors, :11]))
            if tracked_board:
                source_rows = np.arange(len(states))
                if retiming:
                    _, source_rows = retime_states(motor_source[key], FPS, retiming["motor_speed_limit_rpm"])
                if not np.array_equal(retimed[source_rows, :7], states[:, :7]):
                    raise ValueError(f"{key}: could not align the tag and retimed motion rows")
                anchor_times = source_rows[anchors]
                stable = tracked_board_pose(pico_from_board, anchor_times, len(retimed))
            else:
                stable = (np.median(pico_from_board[0], axis=0), pico_from_board[1].mean())
            world_from_pico = compose(world_from_board, inverse(stable))
            world_from_hand = compose(world_from_pico, (retimed[:, :3], Rotation.from_quat(retimed[:, 3:7])))
            desk_positions, desk_rotations = compose(compose(world_from_hand, handheld_from_camera), camera_from_desk)

            pair = np.flatnonzero((tags[:, 9] > .5) & (tags[:, 20] > .5))
            screw_z = (compose(compose(world_from_board, inverse(tag_pose(tags[pair, :11]))),
                               tag_pose(tags[pair, 11:22]))[0][:, 2] if len(pair) else np.empty(0))
            early = screw_z[pair < FPS // 2]
            late = screw_z[pair >= len(states) - FPS // 2]
            episodes.append({"number": i, "episode": key.split("/", 1)[0], "xyz": desk_positions,
                             "quats": desk_rotations.as_quat(), "motors_rad": retimed[:, 7:],
                             "early_screw_z_m": float(np.median(early[:8])) if len(early) else None,
                             "late_screw_z_m": float(np.median(late[-8:])) if len(late) else None,
                             "tag_pair_frames": len(pair), "first_base_tag_row": int(first)})
    typical_height = np.median([ep["early_screw_z_m"] for ep in episodes if ep["early_screw_z_m"] is not None])
    if not np.isfinite(typical_height):
        raise ValueError("No observed initial screw height in the dataset")
    for episode in episodes:
        episode["screw_start_m"] = episode["early_screw_z_m"] if episode["early_screw_z_m"] is not None else float(typical_height)
    return episodes


def tracked_board_pose(observations, times, size):
    """Smooth the static board estimates before using them to correct PICO drift."""
    xyz, rotation = observations
    if len(times) == 1:
        return xyz[0], rotation[0]
    positions, quats = [], []
    for i in range(len(times)):
        span = slice(max(0, i-2), i+3)
        positions.append(np.median(xyz[span], axis=0))
        quats.append(rotation[span].mean().as_quat())
    timeline = np.clip(np.arange(size), times[0], times[-1])
    interp_xyz = np.stack([np.interp(timeline, times, axis) for axis in np.asarray(positions).T], axis=-1)
    return interp_xyz, Slerp(times, Rotation.from_quat(quats))(timeline)


def read_fingertip_fit(path):
    motors = {entry["motor_id"]: entry for entry in json.loads(path.read_text())["motors"]}
    if set(motors) != {3, 4}:
        raise ValueError("Fingertip fit must contain motor IDs 3 and 4")
    references = (AXES[3].high, AXES[4].low)
    if any(motors[i]["safe_reference_angle_deg"] != ref for i, ref in zip((3, 4), references, strict=True)):
        raise ValueError("Fingertip fit uses different reference motor angles")
    offsets = np.array([motors[i]["fitted_mm_at_safety_angle"] for i in (3, 4)]) / 1000
    if not np.isfinite(offsets).all():
        raise ValueError("Fingertip fit positions must be finite")
    return offsets


def targets_from_motor_angles(model, radians, fingertip_reference_m=None):
    dofs = [model.joint(name).id for name in RACK_JOINTS]
    bounds = model.jnt_range[dofs]
    references = np.deg2rad([AXES[1].low, AXES[2].center, AXES[3].high, AXES[4].low])
    fingertip_origins = bounds[2:, 0] if fingertip_reference_m is None else fingertip_reference_m
    origins = np.array((bounds[0, 1], 0., *fingertip_origins))
    # Increasing ID 2 raises the left fingertip in the recorded hardware sweep.
    goals = origins + (radians - references) * RADIUS * np.array([-1, 1, -1, 1])
    return np.clip(goals, bounds[:, 0], bounds[:, 1])


def inverse_kinematics(model, data, xyz, quats):
    tcp = model.site("desk_tcp").id
    joints = [model.joint(f"joint{i}").id for i in range(1, 8)]
    qidx, didx = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    limits = model.jnt_range[joints]
    pos_jac, rot_jac = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    current = ARM_SEED.copy()
    weight = .18
    reg = np.eye(6) * .012 ** 2
    arm_rows, errors = [], []
    for target, target_rotation in zip(xyz, Rotation.from_quat(quats), strict=True):
        for _ in range(20):
            data.qpos[qidx] = current
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            dx = target - data.site_xpos[tcp]
            dr = (target_rotation * Rotation.from_matrix(data.site_xmat[tcp].reshape(3, 3)).inv()).as_rotvec()
            if np.linalg.norm(dx) < .0001 and np.linalg.norm(dr) < .001:
                break
            mujoco.mj_jacSite(model, data, pos_jac, rot_jac, tcp)
            jac = np.vstack((pos_jac[:, didx], weight * rot_jac[:, didx]))
            delta = jac.T @ np.linalg.solve(jac @ jac.T + reg, np.r_[dx, weight * dr])
            next_q = np.clip(current + np.clip(delta, -.15, .15), limits[:, 0], limits[:, 1])
            if np.linalg.norm(next_q - current) < 1e-8:
                break
            current = next_q
        data.qpos[qidx] = current
        mujoco.mj_kinematics(model, data)
        error_pos = np.linalg.norm(target - data.site_xpos[tcp])
        error_rot = (target_rotation * Rotation.from_matrix(data.site_xmat[tcp].reshape(3, 3)).inv()).magnitude()
        arm_rows.append(current.copy())
        errors.append((error_pos * 1000, np.degrees(error_rot)))
    return np.asarray(arm_rows), np.asarray(errors)


def initialize(model, data, controls, height):
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.ctrl[:] = controls
    joints = model.actuator_trnid[:, 0]
    data.qpos[model.jnt_qposadr[joints]] = controls
    for i in range(model.neq):
        if not model.equality(i).name.startswith("mimic_"):
            continue
        slave, master = model.jnt_qposadr[[model.eq_obj1id[i], model.eq_obj2id[i]]]
        offset, scale = model.eq_data[i, :2]
        data.qpos[slave] = offset + scale * data.qpos[master]
    data.joint("screw_lift").qpos[0] = height
    data.joint("screw_turn").qpos[0] = height / PITCH_PER_RAD
    mujoco.mj_forward(model, data)


def simulate(model, episode, fingertip_reference_m=None):
    data = mujoco.MjData(model)
    arm, ik_errors = inverse_kinematics(model, data, episode["xyz"], episode["quats"])
    rack = targets_from_motor_angles(model, episode["motors_rad"], fingertip_reference_m)
    actuator_names = [f"actuator{i}" for i in range(1, 8)] + [f"gripper_{name}" for name in RACK_JOINTS]
    actuator_ids = [model.actuator(name).id for name in actuator_names]
    if len(actuator_ids) != model.nu:
        raise ValueError("Unexpected arm or gripper actuator layout in the scene")
    controls = np.empty((len(arm), model.nu))
    controls[:, actuator_ids] = np.c_[arm, rack]
    seated_z = model.body_pos[model.body("small_screw").id, 2]
    max_lift = model.joint("screw_turn").range[1] * PITCH_PER_RAD
    start_lift = float(np.clip(episode["screw_start_m"] - seated_z, 0., max_lift))
    initialize(model, data, controls[0], start_lift)
    tip_ids = [model.geom(f"{side}_tip_contact").id for side in ("L", "R")]
    head = model.geom("screw_head").id
    steps_at_frame = np.round(np.arange(len(controls)) / FPS / model.opt.timestep).astype(int)
    trace = np.empty((len(controls), model.nq))
    tcp = np.empty((len(controls), 3))
    contact = np.zeros((len(controls), 2), dtype=bool)
    tip_clearance = np.empty((len(controls), 2))
    trace[0], tcp[0] = data.qpos, data.site("desk_tcp").xpos
    tip_clearance[0] = [mujoco.mj_geomDistance(model, data, tip, head, .25, None) for tip in tip_ids]
    best_streak = streak = dual_steps = 0
    for frame in range(1, len(controls)):
        substeps = int(steps_at_frame[frame] - steps_at_frame[frame-1])
        for substep in range(1, substeps + 1):
            fraction = substep / substeps
            data.ctrl[:] = controls[frame-1] + fraction * (controls[frame] - controls[frame-1])
            mujoco.mj_step(model, data)
            touched = {g for c in data.contact for g in (c.geom1, c.geom2) if head in (c.geom1, c.geom2)}
            contact[frame] |= [tip in touched for tip in tip_ids]
            if all(tip in touched for tip in tip_ids):
                dual_steps += 1
                streak += 1
                best_streak = max(best_streak, streak)
            else:
                streak = 0
        trace[frame], tcp[frame] = data.qpos, data.site("desk_tcp").xpos
        tip_clearance[frame] = [mujoco.mj_geomDistance(model, data, tip, head, .25, None) for tip in tip_ids]
    if not np.isfinite(trace).all() or any(warning.number for warning in data.warning):
        raise RuntimeError(f"{episode['episode']}: invalid MuJoCo simulation state")
    lift = trace[:, model.jnt_qposadr[model.joint("screw_lift").id]] * 1000
    angle = trace[:, model.jnt_qposadr[model.joint("screw_turn").id]]
    end_lift = float(np.median(lift[-min(6, len(lift)):]))
    report = {key: episode[key] for key in ("number", "episode", "early_screw_z_m", "late_screw_z_m", "tag_pair_frames", "first_base_tag_row")}
    source_end = episode["late_screw_z_m"]
    report.update({"duration_s": (len(trace)-1) / FPS, "start_lift_mm": start_lift * 1000, "end_lift_mm": end_lift,
                   "start_height_from_early_tag": episode["early_screw_z_m"] is not None,
                   "observed_tag_drop_mm": None if source_end is None or episode["early_screw_z_m"] is None
                   else (episode["early_screw_z_m"] - source_end) * 1000,
                   "simulated_drop_mm": start_lift * 1000 - end_lift,
                   "simulated_clockwise_turns": float((angle[0] - np.median(angle[-6:])) / (2 * np.pi)),
                   "dual_contact_s": dual_steps * model.opt.timestep,
                   "longest_dual_contact_s": best_streak * model.opt.timestep,
                   "left_head_contact": bool(contact[:, 0].any()), "right_head_contact": bool(contact[:, 1].any()),
                   "closest_single_tip_mm": float(tip_clearance.min() * 1000),
                   "closest_both_tips_mm": float(tip_clearance.max(axis=1).min() * 1000),
                   "ik_max_mm": float(ik_errors[:, 0].max()), "ik_max_deg": float(ik_errors[:, 1].max()),
                   "tracking_tcp_rms_mm": float(np.sqrt(np.mean(np.sum((tcp-episode["xyz"])**2, axis=1))) * 1000)})
    report["grasp_contact"] = report["longest_dual_contact_s"] >= DUAL_CONTACT_S
    report["thread_in_motion"] = report["grasp_contact"] and report["simulated_drop_mm"] >= SCREW_DOWN_MM
    report["seated"] = report["thread_in_motion"] and end_lift <= SEATED_TOLERANCE_MM
    return report, {"qpos": trace, "target_tcp_m": episode["xyz"], "actual_tcp_m": tcp, "head_contact": contact,
                    "screw_lift_mm": lift, "screw_turn_rad": angle, "target_motors_rad": episode["motors_rad"],
                    "tip_clearance_mm": tip_clearance * 1000}


def output_report(output, reports, alignment, board_tag_pose):
    output.mkdir(parents=True, exist_ok=True)
    data = {"fps": FPS, "alignment": alignment, "world_from_board_tag": board_tag_pose,
            "criteria": {"minimum_continuous_bilateral_contact_s": DUAL_CONTACT_S,
                                     "minimum_downward_movement_mm": SCREW_DOWN_MM,
                                     "seated_remaining_lift_mm": SEATED_TOLERANCE_MM},
            "count": len(reports), "episodes": reports}
    (output / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    with (output / "summary.csv").open("w", newline="") as file:
        table = csv.DictWriter(file, fieldnames=reports[0].keys())
        table.writeheader()
        table.writerows(reports)


def play(model, qpos, speed):
    import mujoco.viewer

    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data) as window:
        with window.lock():
            set_camera(window.cam, model.body("small_screw").pos[:2], close=True)
            window.opt.geomgroup[3] = 0
        started = time.monotonic()
        try:
            while window.is_running():
                frame = int((time.monotonic()-started) * FPS * speed) % len(qpos)
                with window.lock():
                    data.qpos[:] = qpos[frame]
                    mujoco.mj_forward(model, data)
                window.sync()
                time.sleep(.01)
        except KeyboardInterrupt:
            return


def render_video(model, trace, target, number, *, width=960, height=600, frame_stride=2):
    from PIL import Image, ImageDraw

    color = mujoco.MjvOption()
    camera = mujoco.MjvCamera()
    color.geomgroup[3] = 0
    set_camera(camera, model.body("small_screw").pos[:2], close=True)
    data = mujoco.MjData(model)
    target.parent.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                           "-video_size", f"{width}x{height}", "-framerate", f"{FPS}/{frame_stride}", "-i", "-",
                           "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           str(target)], stdin=subprocess.PIPE) as encoder:
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            for index in range(0, len(trace["qpos"]), frame_stride):
                data.qpos[:] = trace["qpos"][index]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera, scene_option=color)
                image = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, width, 25), fill="#141c2a")
                lift = trace["screw_lift_mm"][index]
                touched = trace["head_contact"][index]
                label = f"Demo {number:02d} | {index / FPS:.1f} s | Simulated lift {lift:.1f} mm | Tip contact {sum(touched)}/2"
                draw.text((8, 7), label, fill="white")
                encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f"Video encoding failed for {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true", help="simulate all episodes and write a CSV/JSON report")
    mode.add_argument("--episode", type=int, help="one-based number in capture order")
    parser.add_argument("--scene", type=Path, default=OUTPUT / "scene.xml")
    parser.add_argument("--tagged", type=Path, default=TAGGED)
    parser.add_argument("--motion", type=Path, default=MOTION)
    parser.add_argument("--fingertip-fit", type=Path, help="use measured ID 3/4 rack positions from a GoPro fit JSON")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--viewer", action="store_true", help="loop the selected simulation in the native viewer")
    parser.add_argument("--video", type=Path, help="save an MP4 of one episode")
    parser.add_argument("--videos", action="store_true", help="with --all, save an MP4 in each episode folder")
    parser.add_argument("--speed", type=float, default=1.0, help="native viewer playback speed")
    parser.add_argument("--alignment", choices=("start-tag", "tracked-board"), default="tracked-board",
                        help="fit the initial base tag or compensate for PICO drift using the base tag throughout")
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0 or args.all and (args.viewer or args.video):
        parser.error("Use a positive viewer speed and choose a single episode for video or viewer playback")
    if args.videos and not args.all:
        parser.error("--videos requires --all")
    model = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    fingertip_reference_m = read_fingertip_fit(args.fingertip_fit) if args.fingertip_fit else None
    metadata = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, "world_from_board_tag")
    board_tag_pose = None
    if metadata >= 0:
        start = int(model.numeric_adr[metadata])
        board_tag_pose = model.numeric_data[start:start + model.numeric_size[metadata]].tolist()
    if args.output is None:
        args.output = OUTPUT / ("replays" if args.alignment == "tracked-board" else "replays_start_tag")
        if board_tag_pose is not None:
            args.output /= "live"
        if args.fingertip_fit is not None:
            args.output = args.output.with_name(args.output.name + "_fingertip_fit")
    episodes = load_episodes(args.tagged, args.motion, tracked_board=args.alignment == "tracked-board",
                             board_tag_pose=board_tag_pose)
    if args.episode is not None and not 1 <= args.episode <= len(episodes):
        parser.error(f"--episode must be between 1 and {len(episodes)}")
    selected = episodes if args.all else [episodes[args.episode - 1]]
    reports = []
    for episode in selected:
        report, trace = simulate(model, episode, fingertip_reference_m)
        report["alignment"] = args.alignment
        if fingertip_reference_m is not None:
            report["fingertip_fit"] = str(args.fingertip_fit.resolve())
        reports.append(report)
        subdir = args.output / f"episode_{episode['number']:02d}"
        subdir.mkdir(parents=True, exist_ok=True)
        (subdir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        np.savez_compressed(subdir / "trace.npz", **trace)
        print(f"{episode['number']:2d}: bilateral {report['dual_contact_s']:.3f}s · "
              f"inward {report['simulated_drop_mm']:+.2f}mm · seated {report['seated']}", flush=True)
    if args.all:
        output_report(args.output, reports, args.alignment, board_tag_pose)
        if args.videos:
            shutil.copyfile(GALLERY, args.output / "index.html")
            for report in reports:
                number = report["number"]
                subdir = args.output / f"episode_{number:02d}"
                with np.load(subdir / "trace.npz", allow_pickle=False) as saved:
                    render_video(model, dict(saved), subdir / "replay.mp4", number, width=560, height=350, frame_stride=3)
                print(f"Saved {subdir / 'replay.mp4'}", flush=True)
    else:
        if args.video:
            render_video(model, trace, args.video, report["number"])
        if args.viewer:
            play(model, trace["qpos"], args.speed)


if __name__ == "__main__":
    main()
