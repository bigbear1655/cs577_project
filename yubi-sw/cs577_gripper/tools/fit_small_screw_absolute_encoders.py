"""Fit initial Dynamixel angles by matching the gripper in Small Screw GoPro frames."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.align_small_screw_encoders import DATA, MOTOR_IDS  # noqa: E402
from cs577_gripper.gripper_observation import ABSOLUTE_REFERENCE  # noqa: E402
from tools.annotate_gripper_landmarks import load_references  # noqa: E402
from tools.gripper_control import AXES  # noqa: E402
from tools.gripper_landmark_features import IndexLandmarks  # noqa: E402


HARD_LOW = np.array([AXES[m].low for m in MOTOR_IDS])
HARD_HIGH = np.array([AXES[m].high for m in MOTOR_IDS])


def jaw_features(image):
    """Measure the inner edge and upper silhouette of each jaw at known image bands."""
    image = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.2)
    neutral = np.ptp(image, axis=-1) < 48
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    close_kernel = np.ones((5, 5), dtype=np.uint8)
    result = []
    for left, xa, xb in ((True, 145, 478), (False, 482, 815)):
        variants = []
        for gray_limit in (59, 70, 81):
            mask = ((gray[250:, xa:xb] < gray_limit) & neutral[250:, xa:xb]).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            bottom = np.bincount(labels[-20:].ravel(), minlength=len(stats))
            bottom[0] = 0
            label = bottom.argmax()
            if not label or stats[label, cv2.CC_STAT_AREA] < 1700:
                continue
            jaw = labels == label
            edges = []
            for y0, y1 in ((398, 426), (431, 459), (477, 501)):
                measure = []
                for row in jaw[y0-250:y1-250]:
                    xs = np.flatnonzero(row)
                    if len(xs) >= 25:
                        x = xs[-1] if left else xs[0]
                        if 4 <= x < jaw.shape[1]-4:
                            measure.append(x)
                edges.append(np.median(measure) if len(measure) >= 12 else np.nan)
            if not np.isfinite(edges[1]):
                continue
            edge = round(edges[1])
            features = [x + xa for x in edges]
            for a, b in ((9, 23), (24, 38), (40, 60)):
                lo, hi = (edge-b,edge-a) if left else (edge+a,edge+b)
                ys = []
                for col in range(max(0,lo),min(jaw.shape[1],hi)):
                    on = np.flatnonzero(jaw[:,col])
                    if len(on) >= 45:
                        ys.append(on[0])
                features.append(np.median(ys)+250 if len(ys)>=8 else np.nan)
            variants.append(features)
        if variants:
            values = np.asarray(variants)
            result.extend(np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else np.nan for col in values.T)
        else:
            result.extend([np.nan] * 6)
    return np.asarray(result)


def model_basis(q, center, scale):
    x = (q-center)/scale
    return np.concatenate([np.ones((*x.shape[:-1], 1)), x, x*x], axis=-1)


def fit_robot_reference(folder, describe=jaw_features):
    recorded = json.loads((folder / "manifest.json").read_text())
    rows = recorded["samples"]
    fit = [row for row in rows if not row["name"].startswith("heldout")]
    val = [row for row in rows if row["name"].startswith("heldout")]
    if len(fit) < 17 or len(val) < 3:
        raise ValueError("Robot reference lacks the axis sweep and independent mixed poses")
    angle = np.array([row["observed_deg"] for row in fit])
    shape = np.array([describe(cv2.imread(str(folder/row["image"]))) for row in fit])
    lo, hi = angle.min(axis=0),angle.max(axis=0)
    center, scale = (lo+hi)*.5,(hi-lo)*.5
    basis = model_basis(angle,center,scale)
    if (scale<10).any() or np.linalg.matrix_rank(basis) < basis.shape[1]:
        raise ValueError("The robot calibration axes lack independent motion")
    retained = np.isfinite(shape).sum(axis=0) >= basis.shape[1]+2
    # The inner index-finger top band intermittently includes the wire on the robot
    # and the fingertip background in the handheld recordings.
    retained[9] = False
    if len(retained) > 12:
        # The lateral separation and the housing height are stable across the
        # robot's independent mixed poses. The pad height is more affected by blur.
        retained[[12, 13, 15, 16]] = False
    if retained.sum() < 6:
        raise ValueError("Too few repeatable jaw features in the reference images")
    shape = shape[:,retained]
    coeffs = []
    penalty = np.r_[np.zeros(5), np.full(4,.3)]
    for signal in shape.T:
        valid = np.isfinite(signal)
        linear = np.linalg.lstsq(basis[valid],signal[valid],rcond=None)[0]
        coeffs.append(least_squares(lambda m: np.r_[basis[valid]@m-signal[valid],penalty*m], linear,
                                    loss="soft_l1", f_scale=2).x)
    coeffs = np.array(coeffs).T

    def predict(q):
        return model_basis(q,center,scale)@coeffs

    validation = np.array([describe(cv2.imread(str(folder/row["image"])))[retained] for row in val])
    validation_q = np.array([row["observed_deg"] for row in val])
    errors = validation-predict(validation_q)
    weight = np.maximum(np.nanmedian(np.abs(errors),axis=0),2.)
    weight[~np.isfinite(weight)] = 5.
    reports = []
    for sample, measured, truth in zip(val,validation,validation_q,strict=True):
        mask = np.isfinite(measured)
        inferred = least_squares(lambda q: ((predict(q)-measured)/weight)[mask], center,
                                 bounds=(lo,hi),loss="soft_l1").x
        reports.append({"name": sample["name"], "recorded_deg": truth.tolist(), "inferred_deg": inferred.tolist(),
                        "angular_abs_error_deg": np.abs(inferred-truth).tolist(),
                        "feature_error_px": float(np.median(np.abs((predict(truth)-measured)[mask])))})
    error_deg = np.array([row["angular_abs_error_deg"] for row in reports])
    description = {"range_deg": np.stack([lo,hi],axis=-1).tolist(), "features": np.flatnonzero(retained).tolist(),
                   "median_abs_error_deg": np.median(error_deg,axis=0).tolist(), "heldout": reports}
    return predict, retained, weight, description


def landmark_descriptors(path):
    images, sources = load_references()
    record = json.loads(path.read_text())
    if record["sources"] != sources or record["image_size_px"] != [960, 540]:
        raise ValueError("Landmark annotations do not match the current reference images")

    def make_describer(name):
        image = cv2.imdecode(np.frombuffer(images[name], np.uint8), cv2.IMREAD_COLOR)
        matcher = IndexLandmarks(image, jaw_features(image), record["landmarks_px"][name])

        def describe(frame):
            shape = jaw_features(frame)
            points = matcher.measure(frame, shape)
            return np.r_[shape, points, points[:2]+points[2:]]

        return describe

    return make_describer("robot"), make_describer("demo"), record


def episode_frames(directory, describe=jaw_features):
    data = json.loads((directory/"data.json").read_text())
    video = cv2.VideoCapture(str(directory/"video.mp4"))
    features = []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        features.append(describe(frame))
    video.release()
    if len(features) != len(data["camera_time"]):
        raise ValueError(f"{directory.name}: frame/timestamp count differs")
    return np.array(features),np.array(data["camera_time"]),np.array(data["values"]),np.array(data["motor_time"])


def align_episode(directory, reference, aligned, predict, retained, scale, coverage, delay, mapping, describe):
    features, t_cam, raw_counts, t_motor = episode_frames(directory, describe)
    t_cam -= delay
    if mapping["teensy_channels_in_motor_order"] != list(MOTOR_IDS):
        raise ValueError("Unexpected source channel order")
    direction = np.asarray(mapping["teensy_to_motor_direction"])
    degrees_per_count = 360/mapping["counts_per_teensy_revolution"]
    value = np.stack([np.interp(t_cam,t_motor,counts) for counts in raw_counts.T],axis=-1)
    delta = (value-reference)*direction*degrees_per_count
    features = features[:,retained]
    # Fit only frames with low motor speed and visible silhouettes. Keep every episode row in the exported trajectory.
    speed = np.max(np.abs(np.gradient(delta,t_cam,axis=0)),axis=1)
    valid = (t_cam>=t_motor[0]) & (t_cam<=t_motor[-1]) & (np.isfinite(features).sum(axis=1)>=6)
    min_rows = 12
    if valid.sum()<min_rows:
        raise ValueError(f"{directory.name}: too few vision observations")
    preferred = np.flatnonzero(valid & (speed<140))
    if len(preferred)<min_rows:
        preferred = np.flatnonzero(valid)
    # Evenly sample the valid frames and retain independent frames for scoring.
    frames = preferred[np.linspace(0,len(preferred)-1,min(100,len(preferred)),dtype=int)]
    holdout = frames[::4]
    training = np.delete(frames,np.arange(0,len(frames),4))
    q_low, q_high = HARD_LOW - aligned.min(axis=0), HARD_HIGH - aligned.max(axis=0)

    def residual(q, indices, columns=()):
        commands = delta[indices]+q
        measured = features[indices]
        error = (predict(commands)-measured)/scale
        weights = 1 + 1.5*np.exp(-(t_cam[indices]-t_motor[0])/.8)
        error *= np.sqrt(weights[:,None])
        include = np.isfinite(measured)
        if len(columns):
            include[:, columns] = False
        # Prefer calibration-supported poses while keeping the full reconstructed trajectory inside the hard limits.
        outside = np.maximum(coverage[:,0]-commands,0)+np.maximum(commands-coverage[:,1],0)
        return np.r_[error[include],(outside*.035).ravel()]

    fit = least_squares(residual,(q_low+q_high)*.5,bounds=(q_low,q_high),args=(training,),
                        loss="soft_l1",max_nfev=180)
    errors = predict(delta[holdout]+fit.x)-features[holdout]
    dominated = delta[holdout]+fit.x
    support = ((dominated>=coverage[:,0]) & (dominated<=coverage[:,1])).mean(axis=0)
    if not fit.success:
        raise ValueError(f"{directory.name}: absolute-angle fit did not converge")
    feature_ids = np.flatnonzero(retained)
    variants = [fit.x]
    groups = [(0,6),(2,8),(3,10),(5,11)]
    if retained.shape[0] > 12:
        groups.extend([(14,),(17,)])
    for missing in groups:
        columns = np.flatnonzero(np.isin(feature_ids,missing))
        if not columns.size:
            continue
        subset = least_squares(residual,fit.x,bounds=(q_low,q_high),args=(training,columns),
                               loss="soft_l1",max_nfev=120)
        if subset.success:
            variants.append(subset.x)
    sample_frame = int(frames[np.argmin(np.linalg.norm(delta[frames],axis=1))])
    silhouette_errors = errors[:, feature_ids < 12]
    landmark_errors = errors[:, feature_ids >= 14]
    return {"episode":directory.name, "initial_deg":fit.x.tolist(),
            "initial_deg_feature_sensitivity":np.ptp(variants,axis=0).tolist(),
            "median_holdout_feature_error_px":float(np.nanmedian(np.abs(errors))),
            "median_holdout_silhouette_error_px":float(np.nanmedian(np.abs(silhouette_errors))),
            "median_holdout_landmark_error_px":float(np.nanmedian(np.abs(landmark_errors)))
            if np.isfinite(landmark_errors).any() else None,
            "per_feature_holdout_error_px":np.nanmedian(np.abs(errors),axis=0).tolist(),
            "axis_fraction_inside_robot_calibration": support.tolist(),
            "video_frames_used": len(training), "video_frames_held_out": len(holdout),
            "near_start_comparison_frame": sample_frame,
            "near_start_comparison_deg": (delta[sample_frame]+fit.x).tolist(),
            "landmark_frames": int(np.isfinite(features[frames][:, feature_ids>=14]).all(axis=1).sum())
            if np.any(feature_ids>=14) else 0}


def export_absolute(source, destination, meta, report):
    initial = {item["episode"]: np.deg2rad(item["initial_deg"]) for item in report["episodes"]}
    arrays = {}
    used = set()
    rows = 0
    low,high = np.deg2rad(HARD_LOW),np.deg2rad(HARD_HIGH)
    with np.load(source/"episodes.npz") as input_data:
        for key in input_data.files:
            value = input_data[key]
            if key.endswith("/state"):
                episode = key.split("/",1)[0]
                corrected = value[:,7:].astype(float)+initial[episode]
                if not np.isfinite(corrected).all() or np.any(corrected<low-1e-6) or np.any(corrected>high+1e-6):
                    raise ValueError(f"{episode}: fitted angles exceed the hard limits")
                value = value.copy()
                value[:,7:] = corrected
                rows += len(value)
                used.add(episode)
            arrays[key] = value
    if used != set(initial):
        raise ValueError("Absolute-angle estimates must match all source episodes")
    meta["gripper_observation"] = {**meta["gripper_observation"],
                                   "reference": ABSOLUTE_REFERENCE,
                                   "feature": "motor_absolute_angles_rad",
                                   "angle_source": "GoPro silhouette and confirmed landmark fit to robot poses, then relative Teensy motion"
                                   if "landmarks" in report else "GoPro silhouette fit to robot poses, then relative Teensy motion",
                                   "deployment_verified": False}
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent,prefix=".absolute-") as temporary:
        stage=Path(temporary)/"dataset"
        stage.mkdir()
        np.savez_compressed(stage/"episodes.npz",**arrays)
        (stage/"dataset.json").write_text(json.dumps(meta,indent=2)+"\n")
        (stage/"alignment.json").write_text(json.dumps({**report,"rows":rows},indent=2)+"\n")
        stage.rename(destination)
    print(f"Exported {len(used)} episodes and {rows} rows of estimated absolute angles: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path, help="robot GoPro and absolute-angle capture folder")
    parser.add_argument("--output", required=True, type=Path, help="JSON report with per-episode absolute-angle estimates")
    parser.add_argument("--source", type=Path, default=DATA / "dataset_encoder_aligned")
    parser.add_argument("--landmarks", type=Path, help="saved point correspondences for the gripper")
    parser.add_argument("--dataset-output", type=Path, help="write a dataset of the estimated absolute angles")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    robot_features = demo_features = jaw_features
    landmarks = None
    if args.landmarks:
        robot_features, demo_features, landmarks = landmark_descriptors(args.landmarks)
    predict, retained, scale, robot = fit_robot_reference(args.reference, robot_features)
    meta = json.loads((args.source/"dataset.json").read_text())
    aligned = json.loads((args.source/"alignment.json").read_text())["episodes"]
    delay = meta["offsets_ms"]["gopro_minus_teensy"]/1000
    mapping = meta["gripper_observation"]
    coverage = np.asarray(robot["range_deg"])
    print(json.dumps({"robot_reference_validation":robot},indent=2),flush=True)
    with np.load(args.source/"episodes.npz") as data:
        states = {key:np.degrees(data[key][:,7:]) for key in data.files if key.endswith("/state")}

    def fit(item):
        episode = item["episode"]
        relevant = np.concatenate([angles for key,angles in states.items() if key.startswith(episode+"/")])
        directory = ROOT/"reviews/jy/small_screw_JY"/episode
        return align_episode(directory,np.asarray(item["reference_teensy_counts"]),relevant,
                             predict,retained,scale,coverage,delay,mapping,demo_features)

    with ThreadPoolExecutor(max_workers=5) as pool:
        episodes = list(pool.map(fit, aligned))
    report = {"robot_reference":str(args.reference.resolve()), "robot_reference_validation":robot, "episodes":episodes}
    if landmarks is not None:
        report["landmarks"] = landmarks
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(f"Wrote {len(episodes)} absolute-angle estimates to {args.output}")
    if args.dataset_output:
        export_absolute(args.source,args.dataset_output,meta,report)


if __name__ == "__main__":
    main()
