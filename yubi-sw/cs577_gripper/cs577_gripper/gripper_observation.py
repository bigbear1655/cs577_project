"""Read CS577 motor positions and express them relative to a rollout's initial pose."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np


MOTOR_IDS = (1, 2, 3, 4)
TICKS_PER_REVOLUTION = 4096
OBSERVATION_REFERENCE = "episode_start"
ABSOLUTE_REFERENCE = "dynamixel_absolute"
DEFAULT_CONTROLLER = "http://127.0.0.1:8766"


def _read_motors(controller):
    with urlopen(f"{controller.rstrip('/')}/api/state", timeout=2) as response:
        state = json.load(response)
    return _motor_rows(state)


def _motor_rows(state):
    rows = sorted(state.get("axes", []),key=lambda row: row["id"])
    if (state.get("live") is not True or tuple(row["id"] for row in rows) != MOTOR_IDS
            or any(type(row.get("encoderTicks")) is not int for row in rows)):
        raise ValueError("Live Dynamixel position feedback is required for all four motors")
    return rows


def read_motor_ticks(controller=DEFAULT_CONTROLLER):
    """Read Dynamixel feedback in motor ID order through the existing controller."""
    return np.array([row["encoderTicks"] for row in _read_motors(controller)], dtype=np.int64)


def read_absolute_gripper_observation(controller=DEFAULT_CONTROLLER):
    """Read radians in the controller's calibrated absolute motor convention."""
    return _absolute_angles(_read_motors(controller))


def _absolute_angles(rows):
    # The controller's position field applies the thumb and index reference offsets.
    degrees = np.array([row["position"] for row in rows], dtype=float)
    if not np.isfinite(degrees).all():
        raise ValueError("The controller has no valid absolute angles")
    return np.deg2rad(degrees)


def absolute_gripper_sampler(controller=DEFAULT_CONTROLLER):
    """Read a fresh group sample and the controller's monotonic bus-read timestamp."""
    api = f"{controller.rstrip('/')}/api"
    token = None
    body = json.dumps({"action": "read_feedback", "owner": "cs577-jy3-observation"}).encode()

    def sample():
        nonlocal token
        if token is None:
            with urlopen(f"{api}/state", timeout=.5) as response:
                token = json.load(response)["token"]
        request = Request(f"{api}/action", data=body,
                          headers={"Content-Type": "application/json", "X-Gripper-Token": token})
        try:
            with urlopen(request, timeout=.5) as response:
                state = json.load(response)
        except HTTPError as exc:
            if exc.code == 403:
                token = None
            raise
        stamp = state.get("feedbackMonotonicNs")
        if type(stamp) is not int:
            raise ValueError("Restart the motor controller with timestamped group feedback support")
        return stamp, _absolute_angles(_motor_rows(state))

    return sample


def relative_radians(samples, reference, counts_per_revolution):
    """Subtract exact counts before conversion, avoiding precision loss at a large accumulated zero."""
    counts = np.asarray(samples)
    anchor = np.asarray(reference)
    if (counts.ndim == 0 or counts.shape[-1] != len(MOTOR_IDS) or anchor.shape != (len(MOTOR_IDS),)
            or counts.dtype.kind not in "iu" or anchor.dtype.kind not in "iu" or counts_per_revolution <= 0):
        raise ValueError("Expected four integer encoder channels and a positive counts-per-revolution value")
    return (counts.astype(np.int64) - anchor.astype(np.int64)) * (np.pi * 2 / counts_per_revolution)


def rollout_gripper_observation(ticks, initial_ticks):
    """Return live gripper observation radians for the episode-aligned policy."""
    return relative_radians(ticks, initial_ticks, TICKS_PER_REVOLUTION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", default=DEFAULT_CONTROLLER)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--absolute", action="store_true", help="read absolute Dynamixel angles")
    mode.add_argument("--capture-reference", type=Path, help="save current motor ticks at rollout start")
    mode.add_argument("--reference", type=Path, help="read the rollout's saved initial ticks")
    args = parser.parse_args()
    try:
        if args.absolute:
            observation = read_absolute_gripper_observation(args.controller)
            print(json.dumps({"motor_ids": list(MOTOR_IDS), "reference": ABSOLUTE_REFERENCE,
                              "observation_rad": observation.tolist()}, indent=2))
            return
        ticks = read_motor_ticks(args.controller)
        if args.capture_reference:
            reference = {"motor_ids": list(MOTOR_IDS), "initial_ticks": ticks.tolist()}
            args.capture_reference.write_text(json.dumps(reference, indent=2) + "\n")
        else:
            reference = json.loads(args.reference.read_text())
        if reference.get("motor_ids") != list(MOTOR_IDS):
            raise ValueError("Reference motor IDs must be 1, 2, 3, 4 in that order")
        observation = rollout_gripper_observation(ticks, reference["initial_ticks"])
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps({**reference, "current_ticks": ticks.tolist(), "observation_rad": observation.tolist()}, indent=2))


if __name__ == "__main__":
    main()
