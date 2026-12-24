import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image

from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2, getWorld2View2
from gui import gui_utils
from utils.camera_utils import Camera
from utils.logging_utils import Log
from utils.multiprocessing_utils import clone_obj
from utils.pose_utils import update_pose
from utils.slam_utils import get_loss_tracking, get_median_depth
from utils.semantic_utils import SemanticSegmentor
from utils.instance_utils import InstanceSegmentor


class FrontEnd(mp.Process):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.background = None
        self.pipeline_params = None
        self.frontend_queue = None
        self.backend_queue = None
        self.q_main2vis = None
        self.q_vis2main = None

        self.initialized = False
        self.kf_indices = []
        self.monocular = config["Training"]["monocular"]
        self.iteration_count = 0
        self.occ_aware_visibility = {}
        self.current_window = []

        self.reset = True
        self.requested_init = False
        self.requested_keyframe = 0
        self.use_every_n_frames = 1

        self.gaussians = None
        self.cameras = dict()
        self.device = "cuda:0"
        self.pause = False

        self.segmentor = None
        if config["Training"]["segmentor"] == "Semantic":
            self.segmentor = SemanticSegmentor()
            if config["Training"].get("semantic_map_all_classes", False):
                self.segmentor.seg_classes = (
                    set(self.segmentor.classes) - self.segmentor.dyna_classes
                )
            self.segmentor.quiet_benchmark = config["Results"].get("measure_efficiency", False)
        elif config["Training"]["segmentor"] == "Instance":
            self.segmentor = InstanceSegmentor()

##################################################
        self.tracking_times = []


    def set_hyperparams(self):
        self.save_dir = self.config["Results"]["save_dir"]
        self.save_results = self.config["Results"]["save_results"]

        self.tracking_itr_num = self.config["Training"]["tracking_itr_num"]
        self.kf_interval = self.config["Training"]["kf_interval"]
        self.window_size = self.config["Training"]["window_size"]
        self.single_thread = self.config["Training"]["single_thread"]

    def add_new_keyframe(self, cur_frame_idx, depth=None, opacity=None, init=False):
        rgb_boundary_threshold = self.config["Training"]["rgb_boundary_threshold"]
        self.kf_indices.append(cur_frame_idx)
        viewpoint = self.cameras[cur_frame_idx]
        gt_img = viewpoint.original_image.cuda()
        valid_rgb = (gt_img.sum(dim=0) > rgb_boundary_threshold)[None]
        if self.monocular:
            if depth is None:
                initial_depth = 2 * torch.ones(1, gt_img.shape[1], gt_img.shape[2])
                initial_depth += torch.randn_like(initial_depth) * 0.3
            else:
                depth = depth.detach().clone()
                opacity = opacity.detach()
                use_inv_depth = False
                if use_inv_depth:
                    inv_depth = 1.0 / depth
                    inv_median_depth, inv_std, valid_mask = get_median_depth(inv_depth,
                                                                             opacity,
                                                                             mask=valid_rgb,
                                                                             return_std=True)
                    invalid_depth_mask = torch.logical_or(
                        inv_depth > inv_median_depth + inv_std,
                        inv_depth < inv_median_depth - inv_std,
                    )
                    invalid_depth_mask = torch.logical_or(invalid_depth_mask, ~valid_mask)
                    inv_depth[invalid_depth_mask] = inv_median_depth
                    inv_initial_depth = inv_depth + torch.randn_like(inv_depth) * torch.where(
                        invalid_depth_mask, inv_std * 0.5, inv_std * 0.2)
                    initial_depth = 1.0 / inv_initial_depth
                else:
                    median_depth, std, valid_mask = get_median_depth(depth,
                                                                     opacity,
                                                                     mask=valid_rgb,
                                                                     return_std=True)
                    invalid_depth_mask = torch.logical_or(depth > median_depth + std, depth
                                                          < median_depth - std)
                    invalid_depth_mask = torch.logical_or(invalid_depth_mask, ~valid_mask)
                    depth[invalid_depth_mask] = median_depth
                    initial_depth = depth + torch.randn_like(depth) * torch.where(
                        invalid_depth_mask, std * 0.5, std * 0.2)

                initial_depth[~valid_rgb] = 0  # Ignore the invalid rgb pixels
            return initial_depth.cpu().numpy()[0]
        # use the observed depth
        initial_depth = torch.from_numpy(viewpoint.depth).unsqueeze(0)
        initial_depth[~valid_rgb.cpu()] = 0  # Ignore the invalid rgb pixels
        return initial_depth[0].numpy()

    def initialize(self, cur_frame_idx, viewpoint):
        self.initialized = not self.monocular
        self.kf_indices = []
        self.iteration_count = 0
        self.occ_aware_visibility = {}
        self.current_window = []
        # remove everything from the queues
        while not self.backend_queue.empty():
            self.backend_queue.get()

        # Initialise the frame at the ground truth pose
        viewpoint.update_RT(viewpoint.R_gt, viewpoint.T_gt)

        self.kf_indices = []
        depth_map = self.add_new_keyframe(cur_frame_idx, init=True)
        self.request_init(cur_frame_idx, viewpoint, depth_map)
        self.reset = False

    def tracking(self, cur_frame_idx, viewpoint):
        self.mapping_probe_pose = None
        self.mapping_probe_baseline_counts = (0, 0)
        use_gt_pose = self.config.get("Training", {}).get("use_gt_pose", False)
        if use_gt_pose:
            viewpoint.update_RT(viewpoint.R_gt, viewpoint.T_gt)
            render_pkg = render(viewpoint, self.gaussians, self.pipeline_params, self.background)
            image, depth, opacity = (
                render_pkg["render"],
                render_pkg["depth"],
                render_pkg["opacity"],
            )
            self.median_depth = get_median_depth(depth, opacity)
            return render_pkg

        prev = self.cameras[cur_frame_idx - self.use_every_n_frames]
        viewpoint.update_RT(prev.R, prev.T)
        experiment = self.config["Training"].get("tracking_pose_experiment")
        if experiment:
            initial = self.experiment_pose(viewpoint)
            start, end = experiment["frame_range"]
            shift_cm = experiment["shift_cm"] if start <= cur_frame_idx <= end else 0
            yaw_deg = experiment.get("yaw_deg", 0) if start <= cur_frame_idx <= end else 0
            if shift_cm:
                offset = viewpoint.T.new_tensor([shift_cm / 100.0, 0.0, 0.0])
                viewpoint.update_RT(viewpoint.R, viewpoint.T - offset)
            if yaw_deg:
                angle = math.radians(yaw_deg)
                c, s = math.cos(angle), math.sin(angle)
                yaw = viewpoint.R.new_tensor([[c, 0, -s], [0, 1, 0], [s, 0, c]])
                viewpoint.update_RT(yaw @ viewpoint.R, yaw @ viewpoint.T)
            tracking_input = self.experiment_pose(viewpoint)

        opt_params = []
        opt_params.append({
            "params": [viewpoint.cam_rot_delta],
            "lr": self.config["Training"]["lr"]["cam_rot_delta"],
            "name": "rot_{}".format(viewpoint.uid),
        })
        opt_params.append({
            "params": [viewpoint.cam_trans_delta],
            "lr": self.config["Training"]["lr"]["cam_trans_delta"],
            "name": "trans_{}".format(viewpoint.uid),
        })
        opt_params.append({
            "params": [viewpoint.exposure_a],
            "lr": 0.01,
            "name": "exposure_a_{}".format(viewpoint.uid),
        })
        opt_params.append({
            "params": [viewpoint.exposure_b],
            "lr": 0.01,
            "name": "exposure_b_{}".format(viewpoint.uid),
        })

        pose_optimizer = torch.optim.Adam(opt_params)
        training = self.config["Training"]
        mapping_yaw = training.get("mapping_probe_yaw_deg", 0)
        mapping_shift = training.get("mapping_probe_shift_cm", 0)
        #if mapping_yaw and mapping_shift:
         #   raise ValueError("Set either a mapping yaw or a lateral shift per run.")
        mapping_probe = not self.monocular and (mapping_yaw != 0 or mapping_shift != 0)
        probe_frame = not self.monocular and cur_frame_idx in training.get(
            "pose_probe_frames", []
        )
        probe_pose = None
        measure_tracking = "efficiency_start" in self.config["Results"]
        if measure_tracking:
            tracking_start = torch.cuda.Event(enable_timing=True)
            tracking_end = torch.cuda.Event(enable_timing=True)
            tracking_start.record()
        for tracking_itr in range(self.tracking_itr_num):
            if probe_frame or mapping_probe:
                probe_pose = (viewpoint.R.detach().clone(), viewpoint.T.detach().clone())
            render_pkg = render(viewpoint, self.gaussians, self.pipeline_params, self.background)
            image, depth, opacity = (
                render_pkg["render"],
                render_pkg["depth"],
                render_pkg["opacity"],
            )
            pose_optimizer.zero_grad()
            loss_tracking = get_loss_tracking(self.config, image, depth, opacity, viewpoint)
            loss_tracking.backward()

            with torch.no_grad():
                pose_optimizer.step()
                converged = update_pose(viewpoint)

            if converged:
                break

        if measure_tracking:
            tracking_end.record()
            self.efficiency_tracking_events.append(
                (cur_frame_idx, tracking_itr + 1, tracking_start, tracking_end)
            )
        with torch.no_grad():
            if mapping_probe:
                self.mapping_probe_pose = probe_pose
                self.mapping_probe_rgb = viewpoint.original_image.clone()
            if not self.monocular and (probe_frame or training.get("geometric_filter", False)):
                if experiment:
                    filter_render = render(viewpoint, self.gaussians, self.pipeline_params, self.background)
                else:
                    filter_render = render_pkg
                self.detect_and_invalidate_dynamic_pixels(
                    viewpoint, filter_render, probe_pose if probe_frame else None
                )
            if experiment:
                path = Path(self.save_dir) / "tracking_pose_experiment.jsonl"
                row = {
                    "frame_id": cur_frame_idx,
                    "shift_cm": shift_cm,
                    "yaw_deg": yaw_deg,
                    "initial_cw": initial,
                    "tracking_input_cw": tracking_input,
                    "tracked_cw": self.experiment_pose(viewpoint),
                    "reference_cw": self.experiment_pose(viewpoint, reference=True),
                    "geometry": getattr(self, "tracking_geometry_counts", None),
                }
                with path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row) + "\n")
        self.median_depth = get_median_depth(depth, opacity)
        return render_pkg

    @staticmethod
    def experiment_pose(viewpoint, reference=False):
        rotation, translation = (
            (viewpoint.R_gt, viewpoint.T_gt) if reference else (viewpoint.R, viewpoint.T)
        )
        return torch.cat((rotation.detach(), translation.detach().reshape(3, 1)), dim=1).cpu().tolist()

    @torch.no_grad()
    def apply_mapping_pose_probe(self, viewpoint):
        ref_R, ref_T = self.mapping_probe_pose
        final_R, final_T = viewpoint.R, viewpoint.T
        training = self.config["Training"]
        try:
            shift_cm = training.get("mapping_probe_shift_cm", 0)
            offset = ref_T.new_tensor([shift_cm / 100.0, 0.0, 0.0])

            angle = math.radians(training.get("mapping_probe_yaw_deg", 0))
            c, s = math.cos(angle), math.sin(angle)
            yaw = ref_R.new_tensor([[c, 0, -s], [0, 1, 0], [s, 0, c]])

            viewpoint.update_RT(yaw @ ref_R, yaw @ (ref_T - offset))
            depth = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )["depth"].squeeze()
        finally:
            viewpoint.update_RT(final_R, final_T)

        rgb = self.mapping_probe_rgb
        observed = torch.from_numpy(viewpoint.depth).to(depth.device)
        valid = (rgb.sum(dim=0) > training["rgb_boundary_threshold"]) & (observed > 0.01)
        rejected = (observed / (depth + 1e-6) < training["dynamic_depth_ratio"]) & valid
        viewpoint.original_image = rgb
        viewpoint.original_image[:, rejected] = 0
        return int(rejected.sum().item()), int(valid.sum().item())

    def detect_and_invalidate_dynamic_pixels(self, viewpoint, render_pkg, probe_pose=None):
        """
        Detect dynamic objects and invalidate corresponding RGB pixels

        Args:
            viewpoint: Current camera viewpoint
            render_pkg: Rendering result package
        """
        rgb_boundary_threshold = self.config["Training"]["rgb_boundary_threshold"]
        depth_ratio_threshold = self.config["Training"]["dynamic_depth_ratio"]

        # Get rendered depth and ground truth depth
        rendered_depth = render_pkg["depth"].squeeze()
        gt_depth = torch.from_numpy(viewpoint.depth).to(rendered_depth.device)
        gt_image = viewpoint.original_image

        # Create valid region masks
        rgb_valid = (gt_image.sum(dim=0) > rgb_boundary_threshold)
        depth_valid = (gt_depth > 0.01)
        combined_valid = rgb_valid & depth_valid

        experiment = self.config["Training"].get("tracking_pose_experiment")
        if experiment:
            self.tracking_geometry_counts = [0, 0]
        if not combined_valid.any():
            return

        depth_ratio = gt_depth / (rendered_depth + 1e-6)
        # [单侧检验 - 当前激活] 只检测 gt_depth << rendered_depth（动态物体遮挡背景）
        dynamic_mask = (depth_ratio < depth_ratio_threshold) & combined_valid
        if experiment:
            self.tracking_geometry_counts = [
                int(dynamic_mask.sum().item()), int(combined_valid.sum().item())
            ]
            if viewpoint.uid in experiment.get("mask_frames", []):
                output = Path(self.save_dir) / "tracking_geometry_masks"
                output.mkdir(parents=True, exist_ok=True)
                for name, mask in (("geometric", dynamic_mask), ("valid", combined_valid)):
                    Image.fromarray(mask.cpu().numpy().astype(np.uint8) * 255).save(
                        output / f"{viewpoint.uid:06d}_{name}.png"
                    )
                # Reload RGB because Camera masks the stored observation in place.
                rgb, _, _ = self.dataset[viewpoint.uid]
                rgb = rgb.detach().permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
                highlight = dynamic_mask.cpu().numpy()
                overlay = rgb.copy()
                overlay[highlight] = (0.45 * rgb[highlight] + 0.55 * np.array([255, 32, 87])).astype(np.uint8)
                Image.fromarray(rgb).save(output / f"{viewpoint.uid:06d}_rgb.png")
                Image.fromarray(overlay).save(output / f"{viewpoint.uid:06d}_overlay.png")
        if self.config["Training"].get("mapping_probe_log", False):
            self.mapping_probe_baseline_counts = (
                int(dynamic_mask.sum().item()), int(combined_valid.sum().item())
            )
        # [双侧检验 - 注释备用] 同时检测两端：|log(depth_ratio)| > threshold（对称，绝对值意义）
        # 等价于：gt_depth/rendered_depth < threshold 或 gt_depth/rendered_depth > 1/threshold
        #dynamic_mask = (
         #    (depth_ratio < depth_ratio_threshold) |
         #    (depth_ratio > (1.0 / depth_ratio_threshold))
        # ) & combined_valid

        if probe_pose is not None:
            self.save_pose_probe(
                viewpoint, probe_pose, gt_depth, combined_valid, dynamic_mask,
                depth_ratio_threshold,
            )

        if self.config["Training"].get("geometric_filter", False) and dynamic_mask.any():
            # Set RGB pixels of detected dynamic objects to 0
            viewpoint.original_image[:, dynamic_mask] = 0

            num_dynamic = dynamic_mask.sum().item()
            total_valid = combined_valid.sum().item()
            dynamic_ratio = num_dynamic / max(total_valid, 1)

            if num_dynamic > 0:
                Log(f"Frame {viewpoint.uid}: Detected {num_dynamic} dynamic pixels "
                    f"({dynamic_ratio:.2%} of valid area)")

        return dynamic_mask

    def save_pose_probe(self, viewpoint, probe_pose, observed_depth, valid, baseline, threshold):
        ref_R, ref_T = probe_pose
        final_R, final_T = viewpoint.R, viewpoint.T
        valid_count = int(valid.sum().item())
        rows = []
        output = Path(self.config["Results"].get("save_dir") or "results") / "pose_probe"
        output.mkdir(parents=True, exist_ok=True)
        save_overlay = viewpoint.uid in self.config["Training"].get("pose_probe_overlay_frames", [])
        if save_overlay:
            rgb = viewpoint.original_image.permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
            Image.fromarray(rgb).save(output / f"rgb_{viewpoint.uid:06d}.png")
        training = self.config["Training"]
        cases = [("cm", shift) for shift in training.get("pose_probe_shifts_cm", [-2, 0, 2])]
        cases += [("deg", angle) for angle in training.get("pose_probe_yaw_deg", [])]
        try:
            for unit, amount in cases:
                if amount == 0:
                    mask = baseline
                else:
                    if unit == "cm":
                        offset = ref_T.new_tensor([amount / 100.0, 0.0, 0.0])
                        viewpoint.update_RT(ref_R, ref_T - offset)
                    else:
                        angle = math.radians(amount)
                        c, s = math.cos(angle), math.sin(angle)
                        yaw = ref_R.new_tensor([[c, 0, -s], [0, 1, 0], [s, 0, c]])
                        # Left-multiply world-to-camera R and t to keep the camera center fixed.
                        viewpoint.update_RT(yaw @ ref_R, yaw @ ref_T)
                    depth = render(
                        viewpoint, self.gaussians, self.pipeline_params, self.background
                    )["depth"].squeeze()
                    mask = (observed_depth / (depth + 1e-6) < threshold) & valid
                count = int(mask.sum().item())
                fpr = 100 * count / valid_count
                rows.append((viewpoint.uid, unit, amount, valid_count, count, fpr))
                Log(f"Pose probe frame {viewpoint.uid}, {amount:+g} {unit}: {fpr:.3f}% ({count}/{valid_count})")
                if save_overlay:
                    overlay = rgb.copy()
                    overlay[mask.cpu().numpy()] = (255, 0, 0)
                    Image.fromarray(overlay).save(output / f"mask_{viewpoint.uid:06d}_{amount:+g}{unit}.png")
        finally:
            viewpoint.update_RT(final_R, final_T)

        with (output / f"frame_{viewpoint.uid:06d}.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["frame", "unit", "amount", "valid_pixels", "false_positives", "fpr_pct"])
            writer.writerows(rows)

    def is_keyframe(
        self,
        cur_frame_idx,
        last_keyframe_idx,
        cur_frame_visibility_filter,
        occ_aware_visibility,
    ):
        kf_translation = self.config["Training"]["kf_translation"]
        kf_min_translation = self.config["Training"]["kf_min_translation"]
        kf_overlap = self.config["Training"]["kf_overlap"]

        curr_frame = self.cameras[cur_frame_idx]
        last_kf = self.cameras[last_keyframe_idx]
        pose_CW = getWorld2View2(curr_frame.R, curr_frame.T)
        last_kf_CW = getWorld2View2(last_kf.R, last_kf.T)
        last_kf_WC = torch.linalg.inv(last_kf_CW)
        dist = torch.norm((pose_CW @ last_kf_WC)[0:3, 3])
        dist_check = dist > kf_translation * self.median_depth
        dist_check2 = dist > kf_min_translation * self.median_depth
        interval_check = curr_frame.uid - last_kf.uid > self.config["Training"]["max_interval"]

        union = torch.logical_or(cur_frame_visibility_filter,
                                 occ_aware_visibility[last_keyframe_idx]).count_nonzero()
        intersection = torch.logical_and(cur_frame_visibility_filter,
                                         occ_aware_visibility[last_keyframe_idx]).count_nonzero()
        point_ratio_2 = intersection / union
        return (point_ratio_2 < kf_overlap and dist_check2) or dist_check or interval_check

    @torch.no_grad()
    def keyframe_visibility(self, keyframe_id, current_visibility):
        visibility = self.occ_aware_visibility.get(keyframe_id)
        if visibility is None or visibility.shape != current_visibility.shape:
            package = render(
                self.cameras[keyframe_id], self.gaussians,
                self.pipeline_params, self.background,
            )
            visibility = (package["n_touched"] > 0).long()
            self.occ_aware_visibility[keyframe_id] = visibility
        return visibility

    def add_to_window(self, cur_frame_idx, cur_frame_visibility_filter, occ_aware_visibility,
                      window):
        N_dont_touch = 2
        window = [cur_frame_idx] + window
        # remove frames which has little overlap with the current frame
        curr_frame = self.cameras[cur_frame_idx]
        to_remove = []
        removed_frame = None
        for i in range(N_dont_touch, len(window)):
            kf_idx = window[i]
            self.keyframe_visibility(kf_idx, cur_frame_visibility_filter)
            # szymkiewicz–simpson coefficient
            intersection = torch.logical_and(cur_frame_visibility_filter,
                                             occ_aware_visibility[kf_idx]).count_nonzero()
            denom = min(
                cur_frame_visibility_filter.count_nonzero(),
                occ_aware_visibility[kf_idx].count_nonzero(),
            )
            point_ratio_2 = intersection / denom
            cut_off = (self.config["Training"]["kf_cutoff"]
                       if "kf_cutoff" in self.config["Training"] else 0.4)
            if not self.initialized:
                cut_off = 0.4
            if point_ratio_2 <= cut_off:
                to_remove.append(kf_idx)

        if to_remove:
            window.remove(to_remove[-1])
            removed_frame = to_remove[-1]
        kf_0_WC = torch.linalg.inv(getWorld2View2(curr_frame.R, curr_frame.T))

        if len(window) > self.config["Training"]["window_size"]:
            # we need to find the keyframe to remove...
            inv_dist = []
            for i in range(N_dont_touch, len(window)):
                inv_dists = []
                kf_i_idx = window[i]
                kf_i = self.cameras[kf_i_idx]
                kf_i_CW = getWorld2View2(kf_i.R, kf_i.T)
                for j in range(N_dont_touch, len(window)):
                    if i == j:
                        continue
                    kf_j_idx = window[j]
                    kf_j = self.cameras[kf_j_idx]
                    kf_j_WC = torch.linalg.inv(getWorld2View2(kf_j.R, kf_j.T))
                    T_CiCj = kf_i_CW @ kf_j_WC
                    inv_dists.append(1.0 / (torch.norm(T_CiCj[0:3, 3]) + 1e-6).item())
                T_CiC0 = kf_i_CW @ kf_0_WC
                k = torch.sqrt(torch.norm(T_CiC0[0:3, 3])).item()
                inv_dist.append(k * sum(inv_dists))

            idx = np.argmax(inv_dist)
            removed_frame = window[N_dont_touch + idx]
            window.remove(removed_frame)

        return window, removed_frame

    def request_keyframe(self, cur_frame_idx, viewpoint, current_window, depthmap):
        msg = ["keyframe", cur_frame_idx, viewpoint, current_window, depthmap]
        self.backend_queue.put(msg)
        self.requested_keyframe += 1

    def reqeust_mapping(self, cur_frame_idx, viewpoint):
        msg = ["map", cur_frame_idx, viewpoint]
        self.backend_queue.put(msg)

    def request_init(self, cur_frame_idx, viewpoint, depth_map):
        msg = ["init", cur_frame_idx, viewpoint, depth_map]
        self.backend_queue.put(msg)
        self.requested_init = True

    def sync_backend(self, data):
        self.gaussians = data[1]
        occ_aware_visibility = data[2]
        keyframes = data[3]
        self.occ_aware_visibility = occ_aware_visibility

        for kf_id, kf_R, kf_T in keyframes:
            self.cameras[kf_id].update_RT(kf_R.clone(), kf_T.clone())

    def cleanup(self, cur_frame_idx):
        self.cameras[cur_frame_idx].clean()
        if cur_frame_idx % 10 == 0:
            torch.cuda.empty_cache()

    # def run(self):
    #     cur_frame_idx = 0
    #     projection_matrix = getProjectionMatrix2(
    #         znear=0.01,
    #         zfar=100.0,
    #         fx=self.dataset.fx,
    #         fy=self.dataset.fy,
    #         cx=self.dataset.cx,
    #         cy=self.dataset.cy,
    #         W=self.dataset.width,
    #         H=self.dataset.height,
    #     ).transpose(0, 1)
    #     projection_matrix = projection_matrix.to(device=self.device)
    #     tic = torch.cuda.Event(enable_timing=True)
    #     toc = torch.cuda.Event(enable_timing=True)

    #     while True:
    #         if self.q_vis2main.empty():
    #             if self.pause:
    #                 continue
    #         else:
    #             data_vis2main = self.q_vis2main.get()
    #             self.pause = data_vis2main.flag_pause
    #             if self.pause:
    #                 self.backend_queue.put(["pause"])
    #                 continue
    #             else:
    #                 self.backend_queue.put(["unpause"])

    #         if self.frontend_queue.empty():
    #             tic.record()
    #             if cur_frame_idx >= len(self.dataset):
    #                 break

    #             if self.requested_init:
    #                 time.sleep(0.01)
    #                 continue

    #             if self.single_thread and self.requested_keyframe > 0:
    #                 time.sleep(0.01)
    #                 continue

    #             if not self.initialized and self.requested_keyframe > 0:
    #                 time.sleep(0.01)
    #                 continue

    #             viewpoint = Camera.init_from_dataset(self.dataset, cur_frame_idx, projection_matrix,
    #                                                  segmentor=self.segmentor,
    #                                                  seg_dynamic=self.config["Training"]["remove_dynamic"])
    #             viewpoint.compute_grad_mask(self.config)

    #             self.cameras[cur_frame_idx] = viewpoint

    #             if self.reset:
    #                 self.initialize(cur_frame_idx, viewpoint)
    #                 self.current_window.append(cur_frame_idx)
    #                 cur_frame_idx += 1
    #                 continue

    #             self.initialized = self.initialized or (len(self.current_window)
    #                                                     == self.window_size)

    #             # Tracking
    #             render_pkg = self.tracking(cur_frame_idx, viewpoint)

    #             current_window_dict = {}
    #             current_window_dict[self.current_window[0]] = self.current_window[1:]
    #             keyframes = [self.cameras[kf_idx] for kf_idx in self.current_window]

    #             self.q_main2vis.put(
    #                 gui_utils.GaussianPacket(
    #                     gaussians=clone_obj(self.gaussians),
    #                     current_frame=viewpoint,
    #                     keyframes=keyframes,
    #                     kf_window=current_window_dict,
    #                     gtcolor=viewpoint.original_image,
    #                     gtdepth=viewpoint.depth if not self.monocular else np.zeros(
    #                         (viewpoint.image_height, viewpoint.image_width)),
    #                     semimage=viewpoint.semantic_image if self.segmentor else None,
    #                     semoverlay=viewpoint.semantic_overlay if self.segmentor else None,
    #                 ))

    #             if self.requested_keyframe > 0:
    #                 self.cleanup(cur_frame_idx)
    #                 cur_frame_idx += 1
    #                 continue

    #             last_keyframe_idx = self.current_window[0]
    #             check_time = (cur_frame_idx - last_keyframe_idx) >= self.kf_interval
    #             curr_visibility = (render_pkg["n_touched"] > 0).long()
    #             create_kf = self.is_keyframe(
    #                 cur_frame_idx,
    #                 last_keyframe_idx,
    #                 curr_visibility,
    #                 self.occ_aware_visibility,
    #             )
    #             if len(self.current_window) < self.window_size:
    #                 union = torch.logical_or(
    #                     curr_visibility,
    #                     self.occ_aware_visibility[last_keyframe_idx]).count_nonzero()
    #                 intersection = torch.logical_and(
    #                     curr_visibility,
    #                     self.occ_aware_visibility[last_keyframe_idx]).count_nonzero()
    #                 point_ratio = intersection / union
    #                 point_ratio_check = point_ratio < self.config["Training"]["kf_overlap"]
    #                 interval_check = cur_frame_idx - last_keyframe_idx > self.config["Training"]["max_interval"]
    #                 create_kf = check_time and (point_ratio_check or interval_check)
    #             if self.single_thread:
    #                 create_kf = check_time and create_kf
    #             if create_kf:
    #                 self.current_window, removed = self.add_to_window(
    #                     cur_frame_idx,
    #                     curr_visibility,
    #                     self.occ_aware_visibility,
    #                     self.current_window,
    #                 )
    #                 if self.monocular and not self.initialized and removed is not None:
    #                     self.reset = True
    #                     Log("Keyframes lacks sufficient overlap to initialize the map, resetting.")
    #                     continue
    #                 depth_map = self.add_new_keyframe(
    #                     cur_frame_idx,
    #                     depth=render_pkg["depth"],
    #                     opacity=render_pkg["opacity"],
    #                     init=False,
    #                 )
    #                 self.request_keyframe(cur_frame_idx, viewpoint, self.current_window, depth_map)
    #             else:
    #                 self.cleanup(cur_frame_idx)
    #             cur_frame_idx += 1

    #             toc.record()
    #             torch.cuda.synchronize()
    #             if create_kf:
    #                 # throttle at 3fps when keyframe is added
    #                 duration = tic.elapsed_time(toc)
    #                 time.sleep(max(0.01, 1.0 / 3.0 - duration / 1000))
    #         else:
    #             data = self.frontend_queue.get()
    #             if data[0] == "sync_backend":
    #                 self.sync_backend(data)

    #             elif data[0] == "keyframe":
    #                 self.sync_backend(data)
    #                 self.requested_keyframe -= 1

    #             elif data[0] == "init":
    #                 self.sync_backend(data)
    #                 self.requested_init = False

    #             elif data[0] == "stop":
    #                 Log("Frontend Stopped.")
    #                 break
    def run(self):
        cur_frame_idx = 0
        projection_matrix = getProjectionMatrix2(
            znear=0.01,
            zfar=100.0,
            fx=self.dataset.fx,
            fy=self.dataset.fy,
            cx=self.dataset.cx,
            cy=self.dataset.cy,
            W=self.dataset.width,
            H=self.dataset.height,
        ).transpose(0, 1)
        projection_matrix = projection_matrix.to(device=self.device)
        tic = torch.cuda.Event(enable_timing=True)
        toc = torch.cuda.Event(enable_timing=True)

        measure_frame = "efficiency_start" in self.config["Results"]
        while True:
            if self.q_vis2main.empty():
                if self.pause:
                    continue
            else:
                data_vis2main = self.q_vis2main.get()
                self.pause = data_vis2main.flag_pause
                if self.pause:
                    self.backend_queue.put(["pause"])
                    continue
                else:
                    self.backend_queue.put(["unpause"])

            if self.frontend_queue.empty():
                if not measure_frame:
                    tic.record()
                if cur_frame_idx >= len(self.dataset):
                    break

                if self.requested_init:
                    time.sleep(0.01)
                    continue

                if self.single_thread and self.requested_keyframe > 0:
                    time.sleep(0.01)
                    continue

                if not self.initialized and self.requested_keyframe > 0:
                    time.sleep(0.01)
                    continue

                #  注意：这一步会调用 Mask2Former，已经被我们排除在 Tracking 计时之外了
                if measure_frame:
                    frame_start = time.perf_counter()
                viewpoint = Camera.init_from_dataset(self.dataset, cur_frame_idx, projection_matrix,
                                                     segmentor=self.segmentor,
                                                     seg_dynamic=self.config["Training"]["remove_dynamic"],
                                                     semantic_image=not measure_frame or self.config["Training"].get("semantic_mapping", True),
                                                     semantic_overlay=not measure_frame)
                viewpoint.compute_grad_mask(self.config)

                self.cameras[cur_frame_idx] = viewpoint

                if self.reset:
                    self.initialize(cur_frame_idx, viewpoint)
                    self.current_window.append(cur_frame_idx)
                    cur_frame_idx += 1
                    continue

                self.initialized = self.initialized or (len(self.current_window)
                                                        == self.window_size)

                if not measure_frame:
                    torch.cuda.synchronize()
                    track_start = time.perf_counter()
                render_pkg = self.tracking(cur_frame_idx, viewpoint)
                torch.cuda.synchronize()
                track_end = time.perf_counter()
                if measure_frame:
                    self.efficiency_frame_times.append(
                        (cur_frame_idx, (track_end - frame_start) * 1000)
                    )
                else:
                    elapsed_ms = (track_end - track_start) * 1000
                    self.tracking_times.append(elapsed_ms)
                    frame_count = len(self.tracking_times)
                    if frame_count == 1 or frame_count % 50 == 0:
                        print(f"[Timer] Tracking Frame {frame_count}: {elapsed_ms:.2f} ms")

                if not measure_frame:
                    current_window_dict = {}
                    current_window_dict[self.current_window[0]] = self.current_window[1:]
                    keyframes = [self.cameras[kf_idx] for kf_idx in self.current_window]

                    self.q_main2vis.put(
                        gui_utils.GaussianPacket(
                            gaussians=clone_obj(self.gaussians),
                            current_frame=viewpoint,
                            keyframes=keyframes,
                            kf_window=current_window_dict,
                            gtcolor=viewpoint.original_image,
                            gtdepth=viewpoint.depth if not self.monocular else np.zeros(
                                (viewpoint.image_height, viewpoint.image_width)),
                            semimage=viewpoint.semantic_image if self.segmentor else None,
                            semoverlay=viewpoint.semantic_overlay if self.segmentor else None,
                        ))

                if self.requested_keyframe > 0:
                    self.cleanup(cur_frame_idx)
                    cur_frame_idx += 1
                    continue

                last_keyframe_idx = self.current_window[0]
                check_time = (cur_frame_idx - last_keyframe_idx) >= self.kf_interval
                curr_visibility = (render_pkg["n_touched"] > 0).long()
                self.keyframe_visibility(last_keyframe_idx, curr_visibility)
                create_kf = self.is_keyframe(
                    cur_frame_idx,
                    last_keyframe_idx,
                    curr_visibility,
                    self.occ_aware_visibility,
                )
                if len(self.current_window) < self.window_size:
                    union = torch.logical_or(
                        curr_visibility,
                        self.occ_aware_visibility[last_keyframe_idx]).count_nonzero()
                    intersection = torch.logical_and(
                        curr_visibility,
                        self.occ_aware_visibility[last_keyframe_idx]).count_nonzero()
                    point_ratio = intersection / union
                    point_ratio_check = point_ratio < self.config["Training"]["kf_overlap"]
                    interval_check = cur_frame_idx - last_keyframe_idx > self.config["Training"]["max_interval"]
                    create_kf = check_time and (point_ratio_check or interval_check)
                if self.single_thread:
                    create_kf = check_time and create_kf
                if cur_frame_idx in self.config["Results"].get("dynamic_semantic_holdout", []):
                    create_kf = False
                if create_kf:
                    self.current_window, removed = self.add_to_window(
                        cur_frame_idx,
                        curr_visibility,
                        self.occ_aware_visibility,
                        self.current_window,
                    )
                    if self.monocular and not self.initialized and removed is not None:
                        self.reset = True
                        Log("Keyframes lacks sufficient overlap to initialize the map, resetting.")
                        continue
                    mapping_probe_counts = None
                    if self.mapping_probe_pose is not None:
                        mapping_probe_counts = self.apply_mapping_pose_probe(viewpoint)
                    depth_map = self.add_new_keyframe(
                        cur_frame_idx,
                        depth=render_pkg["depth"],
                        opacity=render_pkg["opacity"],
                        init=False,
                    )
                    self.request_keyframe(cur_frame_idx, viewpoint, self.current_window, depth_map)
                    if self.config["Training"].get("mapping_probe_log", False):
                        affected = mapping_probe_counts is not None
                        count, valid = (
                            mapping_probe_counts if affected else self.mapping_probe_baseline_counts
                        )
                        directory = Path(self.config["Results"].get("save_dir") or "results")
                        directory.mkdir(parents=True, exist_ok=True)
                        path = directory / "mapping_probe_keyframes.csv"
                        write_header = not path.exists()
                        with path.open("a", newline="") as file:
                            writer = csv.writer(file)
                            if write_header:
                                writer.writerow(["frame", "affected", "rejected_pixels", "valid_pixels", "fpr_pct"])
                            writer.writerow([cur_frame_idx, int(affected), count, valid,
                                             100 * count / valid if valid else ""])
                    if mapping_probe_counts is not None:
                        count, valid = mapping_probe_counts
                        Log(f"Mapping pose probe submitted KF {cur_frame_idx}: {count}/{valid} rejected")
                else:
                    self.cleanup(cur_frame_idx)
                cur_frame_idx += 1

                if create_kf and not measure_frame:
                    toc.record()
                    torch.cuda.synchronize()
                    # throttle at 3fps when keyframe is added
                    duration = tic.elapsed_time(toc)
                    time.sleep(max(0.01, 1.0 / 3.0 - duration / 1000))
            else:
                data = self.frontend_queue.get()
                if data[0] == "sync_backend":
                    self.sync_backend(data)

                elif data[0] == "keyframe":
                    self.sync_backend(data)
                    self.requested_keyframe -= 1

                elif data[0] == "init":
                    self.sync_backend(data)
                    self.requested_init = False

                elif data[0] == "stop":
                    Log("Frontend Stopped.")
                    break
