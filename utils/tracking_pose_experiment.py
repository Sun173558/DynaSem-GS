import json
from pathlib import Path

import numpy as np


def camera_to_world(pose_cw):
    pose = np.eye(4)
    pose[:3] = pose_cw
    return np.linalg.inv(pose)


def summarize_tracking_experiment(config, cameras, input_frames, save_dir):
    output = Path(save_dir)
    log = output / "tracking_pose_experiment.jsonl"
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    settings = config["Training"]["tracking_pose_experiment"]
    start, end = settings["frame_range"]
    tracked = {}
    for row in rows:
        estimated = np.asarray(row["tracked_cw"])
        reference = np.asarray(row["reference_cw"])
        if np.isfinite(estimated).all() and np.isfinite(reference).all():
            tracked[row["frame_id"]] = (camera_to_world(estimated), camera_to_world(reference))

    ate = None
    if len(tracked) >= 3:
        estimated, reference = map(np.stack, zip(*tracked.values()))
        estimated_xyz = estimated[:, :3, 3]
        reference_xyz = reference[:, :3, 3]
        estimated_centered = estimated_xyz - estimated_xyz.mean(axis=0)
        reference_centered = reference_xyz - reference_xyz.mean(axis=0)
        # Rigid least-squares alignment without scale correction (RGB-D).
        left, _, right = np.linalg.svd(estimated_centered.T @ reference_centered)
        handedness = np.eye(3)
        handedness[-1, -1] = np.linalg.det(left @ right)
        aligned = estimated_centered @ (left @ handedness @ right)
        errors = aligned - reference_centered
        ate = float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))

    pair_errors = []
    rotation_errors_deg = []
    for frame in range(start, end):
        if frame in tracked and frame + 1 in tracked:
            est_a, ref_a = tracked[frame]
            est_b, ref_b = tracked[frame + 1]
            ref_relative = np.linalg.solve(ref_a, ref_b)
            est_relative = np.linalg.solve(est_a, est_b)
            error = np.linalg.solve(ref_relative, est_relative)
            pair_errors.append(float(np.linalg.norm(error[:3, 3])))
            cosine = np.clip((np.trace(error[:3, :3]) - 1) / 2, -1, 1)
            rotation_errors_deg.append(float(np.degrees(np.arccos(cosine))))

    geometry = [row["geometry"] for row in rows
                if start <= row["frame_id"] <= end and row["geometry"] is not None]
    rejected = sum(counts[0] for counts in geometry)
    eligible = sum(counts[1] for counts in geometry)
    summary = {
        "geometric_filter": config["Training"]["geometric_filter"],
        "shift_cm": settings["shift_cm"],
        "yaw_deg": settings.get("yaw_deg", 0),
        "frame_range": [start, end],
        "perturbed_frames": sum(bool(row["shift_cm"] or row.get("yaw_deg", 0)) for row in rows),
        "input_frames": input_frames,
        "camera_records": len(cameras) if cameras is not None else None,
        "tracking_calls": len(rows),
        "finite_tracked_poses_with_reference": len(tracked),
        "pose_coverage_pct": 100 * len(tracked) / input_frames if input_frames else None,
        "ate_rmse_m": ate,
        "interval_rpe_translation_rmse_m": (
            float(np.sqrt(np.mean(np.square(pair_errors)))) if pair_errors else None
        ),
        "interval_rpe_rotation_rmse_deg": (
            float(np.sqrt(np.mean(np.square(rotation_errors_deg)))) if rotation_errors_deg else None
        ),
        "interval_rpe_pairs": len(pair_errors),
        "interval_geometric_rejection_pct": 100 * rejected / eligible if eligible else None,
    }
    (output / "tracking_pose_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    import yaml

    parser = argparse.ArgumentParser(description="Recover a tracking summary from a saved run.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--input-frames", type=int, required=True)
    args = parser.parse_args()
    with (args.run_dir / "config.yml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    summarize_tracking_experiment(config, None, args.input_frames, args.run_dir)
