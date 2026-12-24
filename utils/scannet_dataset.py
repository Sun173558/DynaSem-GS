"""ScanNet scene exported as numbered color, depth, pose and label files."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from gaussian_splatting.utils.graphics_utils import focal2fov


class ScanNetDataset(torch.utils.data.Dataset):
    def __init__(self, config):
        settings = config["Dataset"]
        self.root = Path(settings["dataset_path"])
        self.device = "cuda:0"
        self.width, self.height = settings.get("image_size", [640, 480])
        self.depth_scale = settings.get("depth_scale", 1000.0)
        colors = {int(p.stem): p for p in (self.root / "color").glob("*.jpg")}
        colors.update({int(p.stem): p for p in (self.root / "color").glob("*.png")})
        if not colors:
            raise FileNotFoundError(f"No numbered RGB images in {self.root / 'color'}")
        self.records = {}
        for frame in sorted(colors):
            pose_path = self.root / "pose" / f"{frame}.txt"
            depth_path = self.root / "depth" / f"{frame}.png"
            if not pose_path.is_file() or not depth_path.is_file():
                continue
            pose = np.loadtxt(pose_path)
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                continue
            self.records[frame] = (colors[frame], depth_path, np.linalg.inv(pose).astype(np.float32))
        candidates = sorted(self.records)
        label_dir = self.root / settings.get("label_dir", "semantic_id")
        self.labels = {int(p.stem): p for p in label_dir.glob("*.png")}
        stride = settings.get("frame_stride", 5)
        if stride < 1:
            raise ValueError("ScanNet frame_stride must be positive.")
        selected = candidates[::stride]
        eligible = [frame for frame in selected[1:-1] if frame in self.labels]
        if len(selected) < 12 or len(eligible) < 10:
            raise ValueError("Need at least 12 selected RGB-D poses and 10 labeled interior frames. "
                             "Check label_dir or reduce frame_stride.")
        self.heldout_ids = [eligible[i] for i in np.linspace(0, len(eligible) - 1, 10, dtype=int)]
        fixed_ids = settings.get("heldout_frame_ids")
        if fixed_ids is not None:
            if len(fixed_ids) != 10 or len(set(fixed_ids)) != 10:
                raise ValueError("Expected ten distinct held-out frame IDs.")
            if any(frame not in self.records or frame not in self.labels for frame in fixed_ids):
                raise ValueError("A fixed held-out frame is missing RGB-D, pose, or labels.")
            self.heldout_ids = list(fixed_ids)
        heldout = set(self.heldout_ids)
        self.mapping_ids = [frame for frame in selected if frame not in heldout]
        with Image.open(self.records[selected[0]][0]) as source:
            width, height = source.size
        self.color_size = (width, height)
        intrinsics = np.loadtxt(self.root / "intrinsic" / "intrinsic_color.txt")
        sx, sy = self.width / width, self.height / height
        self.fx, self.fy = intrinsics[0, 0] * sx, intrinsics[1, 1] * sy
        self.cx = (intrinsics[0, 2] + 0.5) * sx - 0.5
        self.cy = (intrinsics[1, 2] + 0.5) * sy - 0.5
        self.fovx, self.fovy = focal2fov(self.fx, self.width), focal2fov(self.fy, self.height)

    def __len__(self):
        return len(self.mapping_ids)

    def __getitem__(self, index):
        return self.read_frame(self.mapping_ids[index])

    def read_frame(self, frame):
        color, depth, pose = self.records[frame]
        with Image.open(color) as source:
            rgb = np.asarray(source.convert("RGB"))
        with Image.open(depth) as source:
            depth_mm = np.asarray(source)
        size = (self.width, self.height)
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        depth_m = cv2.resize(depth_mm.astype(np.float32), size,
                             interpolation=cv2.INTER_NEAREST) / self.depth_scale
        image = torch.from_numpy(rgb).permute(2, 0, 1).to(self.device, torch.float32) / 255
        return image, depth_m, torch.from_numpy(pose).to(self.device)
