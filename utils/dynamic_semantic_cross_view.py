"""Evaluate cross-view semantic agreement on held-out TUM background candidates."""
import csv
import json
from itertools import permutations

import cv2
import numpy as np
import torch

from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2
from scripts.evaluate_scannet_cross_view import correspond
from utils.camera_utils import Camera


@torch.no_grad()
def evaluate_dynamic(dataset, frontend, pipe, background, output, heldout):
    if set(heldout) & set(frontend.kf_indices):
        raise RuntimeError("Evaluation frame leaked into mapping")
    output = output / "semantic_cross_view"
    output.mkdir()
    k = np.array([[dataset.fx, 0, dataset.cx], [0, dataset.fy, dataset.cy], [0, 0, 1]])
    projection = getProjectionMatrix2(
        znear=0.01, zfar=100, fx=dataset.fx, fy=dataset.fy,
        cx=dataset.cx, cy=dataset.cy, W=dataset.width, H=dataset.height,
    ).transpose(0, 1)
    segmentor = frontend.segmentor
    names = sorted(segmentor.seg_classes.intersection(segmentor.class_to_idx))
    ids = np.array([segmentor.class_to_idx[name] for name in names])
    lookup = np.zeros(len(segmentor.palette), dtype=np.int32)
    lookup[ids] = ids + 1
    decode = np.r_[0, ids + 1]
    codes = torch.as_tensor(np.vstack(([0, 0, 0], segmentor.palette[ids])),
                            device=background.device, dtype=torch.float32) / 255
    code_norm = codes.square().sum(1)
    frames = {}
    for fid in heldout:
        image, depth, reference = dataset[fid]
        pose = frontend.cameras[fid]
        camera = Camera(fid, image, depth, reference, projection, dataset.fx, dataset.fy,
                        dataset.cx, dataset.cy, dataset.fovx, dataset.fovy, dataset.height,
                        dataset.width, device=dataset.device)
        camera.update_RT(pose.R, pose.T)
        segmentor.segment_image(image)
        direct = np.asarray(segmentor.last_predictions).reshape(depth.shape)
        person = (direct == segmentor.class_to_idx["person"]).astype(np.uint8)
        exclude = cv2.dilate(person, np.ones((9, 9), np.uint8)).astype(bool)
        package = render(camera, frontend.gaussians, pipe, background, semantic=True)
        rgb = package["render"].permute(1, 2, 0).reshape(-1, 3)
        nearest = torch.cat([(code_norm - 2 * (x @ codes.T)).argmin(1)
                             for x in rgb.split(8192)]).reshape(depth.shape).cpu().numpy()
        nearest[package["opacity"].squeeze().cpu().numpy() < 0.5] = 0
        values = dict(depth=depth, reference=reference.cpu().numpy(),
                      direct=lookup[direct], rendered=decode[nearest], exclude=exclude)
        frames[fid] = values
        estimate = np.eye(4)
        estimate[:3, :3] = pose.R.cpu().numpy()
        estimate[:3, 3] = pose.T.cpu().numpy()
        np.savez_compressed(output / f"frame_{fid:06d}.npz", **values, estimate=estimate, intrinsics=k)

    keys = ("matched", "valid_2d", "agree_2d", "valid_3d", "agree_3d", "common",
            "common_agree_2d", "common_agree_3d")
    totals = np.zeros(len(keys), dtype=np.int64)
    pairs = 0
    with (output / "pair_counts.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("source", "target", *keys))
        for a, b in permutations(frames, 2):
            if abs(a-b) > 120:
                continue
            av, bv = frames[a], frames[b]
            transform = bv["reference"] @ np.linalg.inv(av["reference"])
            ia, ib = correspond(av["depth"], bv["depth"], transform, k)
            keep = ~(av["exclude"][ia] | bv["exclude"][ib])
            ia, ib = tuple(v[keep] for v in ia), tuple(v[keep] for v in ib)
            if len(ia[0]) < 1000:
                continue
            validity, agreement = [], []
            for method in ("direct", "rendered"):
                left, right = av[method][ia], bv[method][ib]
                validity.append((left > 0) & (right > 0))
                agreement.append(left == right)
            v2, v3 = validity
            a2, a3 = agreement
            common = v2 & v3
            counts = (len(ia[0]), v2.sum(), (v2 & a2).sum(), v3.sum(), (v3 & a3).sum(),
                      common.sum(), (common & a2).sum(), (common & a3).sum())
            writer.writerow((a, b, *counts))
            totals += counts
            pairs += 1

    result = dict(zip(keys, map(int, totals)))
    result.update(directed_pairs=pairs, heldout_frame_ids=heldout, mapping_keyframes=len(frontend.kf_indices))
    for method in ("2d", "3d"):
        for name, numerator, denominator in (
            ("coverage", f"valid_{method}", "matched"),
            ("agreement", f"agree_{method}", f"valid_{method}"),
            ("common_agreement", f"common_agree_{method}", "common"),
        ):
            result[f"{method}_{name}_pct"] = (
                100 * result[numerator] / result[denominator] if result[denominator] else None
            )
    with (output / "summary.json").open("w") as file:
        json.dump(result, file, indent=2)
    print("DYNAMIC_CROSS_VIEW_DONE", output, json.dumps(result), flush=True)
