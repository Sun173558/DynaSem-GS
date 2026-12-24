"""Score direct 2D and rendered 3D predictions on the same ScanNet labels."""

import csv
from colorsys import hsv_to_rgb

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2
from utils.camera_utils import Camera


SHARED_CLASSES = {"chair": 5, "sofa": 6, "table": 7, "door": 8, "desk": 14}

# NYU40 IDs and their corresponding ADE20K names. Keep broad catch-all
# categories and ambiguous pairs (e.g., monitor/television) out of scoring.
NYU40_TO_ADE = {
    1: "wall", 2: "floor", 3: "cabinet", 4: "bed", 5: "chair",
    6: "sofa", 7: "table", 8: "door", 9: "windowpane", 10: "bookcase",
    11: "painting", 12: "counter", 13: "blind", 14: "desk", 15: "shelf",
    16: "curtain", 17: "chest of drawers", 18: "pillow", 19: "mirror",
    20: "mat", 21: "apparel", 22: "ceiling", 23: "book",
    24: "refrigerator", 25: "television receiver", 27: "towel",
    29: "box", 32: "night table", 33: "toilet", 34: "sink",
    35: "lamp", 36: "bathtub", 37: "bag",
}


def read_ground_truth(dataset, frame, settings):
    with Image.open(dataset.labels[frame]) as source:
        labels = np.asarray(source)
    if labels.ndim != 2:
        raise ValueError("Use integer label images, not the semantic_color directory.")
    if settings.get("label_format", "nyu40") == "raw":
        with open(settings["label_map"], encoding="utf-8-sig", newline="") as file:
            mapping = {}
            for row in csv.DictReader(file, delimiter="\t"):
                value = row["nyu40id"].strip()
                if value.isdecimal() and 1 <= int(value) <= 40:
                    mapping[int(row["id"])] = int(value)
        converted = np.zeros_like(labels, dtype=np.int32)
        for raw_id in np.unique(labels):
            if raw_id != 0:
                converted[labels == raw_id] = mapping.get(int(raw_id), 0)
        labels = converted
    elif settings.get("label_format", "nyu40") != "nyu40":
        raise ValueError("label_format must be nyu40 or raw.")
    if labels.min() < 0 or labels.max() > 40:
        raise ValueError("Found a label above 40. Check whether these are raw ScanNet IDs.")
    return cv2.resize(labels.astype(np.uint8), (dataset.width, dataset.height),
                      interpolation=cv2.INTER_NEAREST)


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def prepare_holdout(dataset, settings):
    return {frame: read_ground_truth(dataset, frame, settings) for frame in dataset.heldout_ids}


@torch.no_grad()
def evaluate_holdout(dataset, gt_frames, segmentor, gaussians, pipe, background, output, settings):
    projection = getProjectionMatrix2(
        znear=0.01, zfar=100, fx=dataset.fx, fy=dataset.fy,
        cx=dataset.cx, cy=dataset.cy, W=dataset.width, H=dataset.height,
    ).transpose(0, 1)
    code_names = sorted(segmentor.seg_classes.intersection(segmentor.class_to_idx))
    expanded = settings.get("semantic_eval_expanded_classes", False)
    shared = SHARED_CLASSES
    if expanded:
        shared = {name: label for label, name in NYU40_TO_ADE.items() if name in code_names}
    if not shared.keys() <= set(code_names):
        raise ValueError("A shared class is missing from the active map codebook.")

    counts = {name: sum(np.count_nonzero(gt == label) for gt in gt_frames.values())
              for name, label in shared.items()}
    if not any(counts.values()):
        raise ValueError("No shared-class annotated pixels in the held-out views.")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "class_mapping.csv", ["class", "nyu40id", "gt_pixels"],
              [(name, label, counts[name]) for name, label in shared.items()])
    write_csv(output / "frame_split.csv", ["frame_id", "split"],
              [(frame, "mapping") for frame in dataset.mapping_ids]
              + [(frame, "heldout") for frame in dataset.heldout_ids])

    ids = [segmentor.class_to_idx[name] for name in code_names]
    code_colors = np.vstack((np.zeros((1, 3), dtype=np.uint8), segmentor.palette[ids]))
    codes = torch.as_tensor(code_colors,
                            device=background.device, dtype=torch.float32) / 255
    eval_ids = np.array([0, *(shared.get(name, 0) for name in code_names)])
    classes = list(shared)
    n = len(classes)
    compact_labels = np.zeros(41, dtype=np.uint8)
    for i, name in enumerate(classes, 1):
        compact_labels[shared[name]] = i
    gt_colors = np.zeros((41, 3), dtype=np.uint8)
    for label in range(1, 41):
        name = NYU40_TO_ADE.get(label)
        if name in segmentor.class_to_idx:
            gt_colors[label] = segmentor.palette[segmentor.class_to_idx[name]]
        else:
            gt_colors[label] = [round(255 * v) for v in hsv_to_rgb((label * 0.618) % 1, 0.7, 0.9)]
    matrices = {method: np.zeros((n + 1, n + 1), dtype=np.int64)
                for method in ("2D Mask2Former", "3D semantic render")}

    for frame, gt_raw in gt_frames.items():
        image, depth, pose = dataset.read_frame(frame)
        camera = Camera(
            frame, image, depth, pose, projection, dataset.fx, dataset.fy,
            dataset.cx, dataset.cy, dataset.fovx, dataset.fovy,
            dataset.height, dataset.width, device=dataset.device,
        )
        camera.update_RT(camera.R_gt, camera.T_gt)
        segmentor.segment_image(image)
        direct = np.asarray(segmentor.last_predictions)
        if direct.ndim == 3 and direct.shape[0] == 1:
            direct = direct[0]
        if direct.shape != gt_raw.shape:
            raise ValueError(f"Mask2Former output shape {direct.shape} differs from GT {gt_raw.shape}.")
        pred_2d = np.zeros_like(gt_raw)
        for name, label in shared.items():
            pred_2d[direct == segmentor.class_to_idx[name]] = label

        rendered = render(camera, gaussians, pipe, background, semantic=True)
        semantic_rgb = rendered["render"].permute(1, 2, 0)
        # Squared RGB distances up to a constant per pixel. Chunk the pixels
        # so decoding the full ADE20K palette does not create a large tensor.
        flat_rgb = semantic_rgb.reshape(-1, 3)
        code_norm = codes.square().sum(dim=1)
        nearest = torch.cat([
            (code_norm - 2 * (chunk @ codes.T)).argmin(dim=1)
            for chunk in flat_rgb.split(8192)
        ]).reshape(gt_raw.shape).cpu().numpy()
        nearest[rendered["opacity"].squeeze().cpu().numpy() < 0.5] = 0
        pred_3d = eval_ids[nearest]
        gt = compact_labels[gt_raw]
        valid = gt != 0
        predictions = [compact_labels[pred_2d], compact_labels[pred_3d]]
        for matrix, pred in zip(matrices.values(), predictions):
            indices = gt[valid].astype(np.int64) * (n + 1) + pred[valid]
            matrix += np.bincount(indices, minlength=(n + 1) ** 2).reshape(matrix.shape)

        rgb = (image.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        h, w = gt.shape
        comparison = Image.new("RGB", (4 * w, h + 28), "white")
        draw = ImageDraw.Draw(comparison)
        panels = (
            ("RGB", rgb),
            ("ScanNet GT (NYU40)", gt_colors[gt_raw]),
            ("2D Mask2Former (ADE20K)", segmentor.palette[direct]),
            ("3D semantic render (map classes)", code_colors[nearest]),
        )
        for i, (title, panel) in enumerate(panels):
            comparison.paste(Image.fromarray(panel.astype(np.uint8, copy=False)), (i * w, 28))
            draw.text((i * w + 8, 8), title, fill="black")
        comparison.save(output / f"comparison_{frame:06d}.png")

    totals, per_class = [], []
    for method, matrix in matrices.items():
        tp = np.diag(matrix)[1:]
        support = matrix.sum(axis=1)[1:]
        union = support + matrix.sum(axis=0)[1:] - tp
        included = support > 0
        iou = 100 * tp[included] / union[included]
        totals.append((method, float(iou.mean()), 100 * tp.sum() / matrix.sum(),
                       matrix.sum(), len(gt_frames), int(included.sum())))
        for i, name in enumerate(classes):
            per_class.append((method, name, int(support[i]),
                              100 * tp[i] / union[i] if included[i] else ""))
    write_csv(output / "semantic_metrics.csv",
              ["method", "miou_pct", "pixel_accuracy_pct", "scored_pixels", "heldout_frames", "classes"], totals)
    write_csv(output / "per_class_iou.csv", ["method", "class", "gt_pixels", "iou_pct"], per_class)
