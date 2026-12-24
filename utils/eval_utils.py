import json
import os

import cv2
import evo
import numpy as np
import torch
from evo.core import metrics, trajectory
from evo.core.metrics import PoseRelation, Unit
from evo.core.trajectory import PosePath3D, PoseTrajectory3D
from evo.tools import plot
from evo.tools.plot import PlotMode
from evo.tools.settings import SETTINGS
import matplotlib

matplotlib.use("Agg")  # Use a non-interactive backend for matplotlib
from matplotlib import pyplot as plt
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from tqdm import tqdm

import wandb
from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.utils.image_utils import psnr
from gaussian_splatting.utils.loss_utils import ssim
from gaussian_splatting.utils.system_utils import mkdir_p
from utils.logging_utils import Log


###新添加的代码：
from matplotlib.collections import LineCollection
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.lines import Line2D

def calculate_metrics(poses_gt, poses_est, monocular=False):
    """
    新函数：只负责计算指标，不绘图。
    返回所有需要的统计数据和evo对象。
    *** MODIFIED: Now returns RPE metric objects for plotting. ***
    """
    if len(poses_gt) < 5 or len(poses_est) < 5:
        # Return None for all expected values to prevent crashes
        return None, None, None, None, None, None, None, None

    traj_ref = PosePath3D(poses_se3=poses_gt)
    traj_est = PosePath3D(poses_se3=poses_est)
    traj_est_aligned = trajectory.align_trajectory(traj_est, traj_ref, correct_scale=monocular)
    data = (traj_ref, traj_est_aligned)

    # ATE
    pose_relation_ate = metrics.PoseRelation.translation_part
    ape_metric = metrics.APE(pose_relation_ate)
    ape_metric.process_data(data)
    ape_stats = ape_metric.get_all_statistics()

    # RPE Translation
    pose_relation_trans = metrics.PoseRelation.translation_part
    rpe_metric_trans = metrics.RPE(pose_relation_trans, delta=1, delta_unit=metrics.Unit.frames)
    rpe_metric_trans.process_data(data)
    rpe_stats_trans = rpe_metric_trans.get_all_statistics()

    # RPE Rotation
    pose_relation_rot = metrics.PoseRelation.rotation_part
    rpe_metric_rot = metrics.RPE(pose_relation_rot, delta=1, delta_unit=metrics.Unit.frames)
    rpe_metric_rot.process_data(data)
    rpe_stats_rot = rpe_metric_rot.get_all_statistics()
    
    # 将绘图需要的所有对象都返回
    return ape_stats, rpe_stats_trans, rpe_stats_rot, ape_metric, rpe_metric_trans, traj_ref, traj_est_aligned





def plot_trajectory(result_dir, label, ape_stats, ape_metric, traj_ref, traj_est_aligned):
    """
    使用Matplotlib手动绘制ATE轨迹图，以实现完全的样式自定义。
    此版本集成了白底、黑框、无网格、大字体、对齐颜色条等所有学术图表样式。
    """
    # --- 1. 图像样式配置 ---
    FONT_SIZE = 16
    AXIS_PADDING = 0.1
    CMAP = 'jet'
    SPINE_COLOR = 'black'
    SPINE_WIDTH = 1.5
    FACE_COLOR = 'white' # 您可以改回 '#f0f0f0' 来使用灰色背景

    # --- 2. 从evo对象中提取绘图所需的数据 ---
    ate_errors = np.array(ape_metric.error)
    gt_poses = np.array(traj_ref.poses_se3)
    est_poses = np.array(traj_est_aligned.poses_se3)
    gt_translations = gt_poses[:, 0:3, 3]
    est_translations = est_poses[:, 0:3, 3]
    gt_x, gt_y = gt_translations[:, 0], gt_translations[:, 1]
    est_x, est_y = est_translations[:, 0], est_translations[:, 1]

    # --- 3. 开始绘图和深度定制 ---
    fig, ax = plt.subplots(figsize=(8, 8))

    # 设置经典学术图表外观
    ax.set_facecolor(FACE_COLOR)
    for spine in ax.spines.values():
        spine.set_edgecolor(SPINE_COLOR)
        spine.set_linewidth(SPINE_WIDTH)
    ax.grid(False)

    # 绘制轨迹
    ax.plot(gt_x, gt_y, linestyle='--', color='dimgray', label='Ground Truth')
    points = np.array([est_x, est_y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(vmin=ate_errors.min(), vmax=ate_errors.max())
    lc = LineCollection(segments, cmap=CMAP, norm=norm)
    lc.set_array((ate_errors[:-1] + ate_errors[1:]) / 2)
    line = ax.add_collection(lc)

    # --- 4. 调整布局和字体 ---
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    cbar = fig.colorbar(line, cax=cax)

    min_err, max_err = ate_errors.min(), ate_errors.max()
    cbar.set_ticks([min_err, (min_err + max_err) / 2, max_err])
    cbar.ax.tick_params(labelsize=FONT_SIZE)

    all_x = np.concatenate([gt_x, est_x])
    all_y = np.concatenate([gt_y, est_y])
    ax.set_xlim(all_x.min() - (all_x.max() - all_x.min()) * AXIS_PADDING, all_x.max() + (all_x.max() - all_x.min()) * AXIS_PADDING)
    ax.set_ylim(all_y.min() - (all_y.max() - all_y.min()) * AXIS_PADDING, all_y.max() + (all_y.max() - all_y.min()) * AXIS_PADDING)

    ax.set_xlabel("x (m)", fontsize=FONT_SIZE)
    ax.set_ylabel("y (m)", fontsize=FONT_SIZE)
    ax.tick_params(axis='both', which='major', labelsize=FONT_SIZE)
    ax.set_aspect('equal', adjustable='box')

    # --- [核心修改]: 将手动创建图例的代码替换为简单的自动图例 ---
    ax.legend(fontsize=FONT_SIZE)

    # --- 5. 保存高质量图像 ---
    output_png_path = os.path.join(result_dir, f"traj_{label}_classic.png")
    output_pdf_path = os.path.join(result_dir, f"traj_{label}_classic.pdf")
    
    print(f"正在保存PNG格式图像到: {output_png_path}")
    plt.savefig(output_png_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    print(f"正在保存PDF格式图像到: {output_pdf_path}")
    plt.savefig(output_pdf_path, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)

# ***************************************************************
# --- NEW FUNCTION: Plot RPE Translation Error ---
# ***************************************************************
def plot_rpe(result_dir, label, rpe_metric_trans, timestamps=None):
    """
    绘制RPE平移误差图。
    此版本使用更稳定的 .processed_data 属性，以避免因evo库版本不同而报错。
    """
    # 检查是否存在可供绘图的数据
    if not hasattr(rpe_metric_trans, 'processed_data') or not rpe_metric_trans.processed_data:
        print(f"Skipping RPE plot for '{label}' due to no processed data.")
        return

    fig = plt.figure()
    ax = fig.add_subplot(111)
    
    # --- ROBUST FIX: 使用 .processed_data 提取数据 ---
    # .processed_data 是一个元组列表，每个元组结构为 (timestamp, error, ...)
    # 这里的 timestamp 实际上是帧的索引号，因为我们在创建轨迹时未提供真实时间戳
    indices = [item[0] for item in rpe_metric_trans.processed_data]
    errors = [item[1] for item in rpe_metric_trans.processed_data]

    if timestamps is not None and len(timestamps) > 0:
        # 如果提供了真实时间戳列表，则使用它来映射X轴
        try:
            # 确保索引不越界
            valid_indices = [idx for idx in indices if idx < len(timestamps)]
            time_data = np.array(timestamps)[valid_indices]
            # 确保 errors 列表也同样被裁切
            errors = [errors[i] for i, idx in enumerate(indices) if idx < len(timestamps)]
            ax.set_xlabel("Time (s)")
        except IndexError:
            # 如果出现意外的索引错误，则回退到使用帧索引
            time_data = indices
            ax.set_xlabel("Time (frames)")
    else:
        # 否则，直接使用帧索引作为X轴
        time_data = indices
        ax.set_xlabel("Time (frames)")

    ax.plot(time_data, errors)
    
    ax.set_title(f"RPE Translation ({label})")
    ax.set_ylabel("Translational Error (m)")
    ax.grid(True)
    
    tick_font_size = 12
    ax.tick_params(axis='both', which='major', labelsize=tick_font_size)
    ax.xaxis.label.set_size(tick_font_size)
    ax.yaxis.label.set_size(tick_font_size)
    ax.title.set_size(tick_font_size + 2)

    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, f"rpe_trans_{label}.png"), dpi=300)
    plt.close(fig)
# ***************************************************************
# --- NEW FUNCTION: Save trajectory data to JSON ---
# ***************************************************************
def save_trajectory_to_json(traj_ref, traj_est_aligned, filename):
    """
    Saves the ground truth and aligned estimated trajectory poses to a JSON file.
    Args:
        traj_ref (evo.core.trajectory.PosePath3D): Ground truth trajectory.
        traj_est_aligned (evo.core.trajectory.PosePath3D): Aligned estimated trajectory.
        filename (str): Path to save the JSON file.
    """
    # Convert numpy arrays in trajectories to nested lists for JSON serialization
    gt_poses_list = [pose.tolist() for pose in traj_ref.poses_se3]
    est_poses_list = [pose.tolist() for pose in traj_est_aligned.poses_se3]

    trajectory_data = {
        "ground_truth": gt_poses_list,
        "estimated_aligned": est_poses_list,
    }

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(trajectory_data, f, indent=4)
    Log(f"Saved keyframe trajectory data to {filename}", tag="Eval")




def eval_ate(frames, kf_ids, save_dir, timestamps=None, final=False, monocular=False, make_plots=True):
    """
    执行SLAM评估的主函数（最终版）。
    此版本调用修复后的绘图函数，并且不再为轨迹图生成标题。
    """
    if not kf_ids:
        print("Warning: Keyframe list is empty. Skipping ATE evaluation.")
        return
    latest_frame_idx = kf_ids[-1] + 2 if final else kf_ids[-1] + 1

    all_trj_est_np, all_trj_gt_np = [], []
    kf_trj_est_np, kf_trj_gt_np = [], []

    def gen_pose_matrix(R, T):
        pose = np.eye(4)
        pose[0:3, 0:3] = R.cpu().numpy()
        pose[0:3, 3] = T.cpu().numpy()
        return pose

    for frame_idx in tqdm(range(len(frames)), desc="Processing all frames"):
        frame = frames[frame_idx]
        pose_est = np.linalg.inv(gen_pose_matrix(frame.R, frame.T))
        pose_gt = np.linalg.inv(gen_pose_matrix(frame.R_gt, frame.T_gt))
        all_trj_est_np.append(pose_est)
        all_trj_gt_np.append(pose_gt)
        
    for kf_id in tqdm(kf_ids, desc="Processing keyframes"):
        kf = frames[kf_id]
        pose_est = np.linalg.inv(gen_pose_matrix(kf.R, kf.T))
        pose_gt = np.linalg.inv(gen_pose_matrix(kf.R_gt, kf.T_gt))
        kf_trj_est_np.append(pose_est)
        kf_trj_gt_np.append(pose_gt)

    eval_type = "after_opt" if final else "before_opt"
    result_dir = os.path.join(save_dir, eval_type, "eval_slam")
    mkdir_p(result_dir)

    ape_stats_all, rpe_stats_trans_all, rpe_stats_rot_all, ape_metric_all, rpe_metric_trans_all, traj_ref_all, traj_est_aligned_all = calculate_metrics(
        all_trj_gt_np, all_trj_est_np, monocular)
    
    ape_stats_kf, rpe_stats_trans_kf, rpe_stats_rot_kf, ape_metric_kf, rpe_metric_trans_kf, traj_ref_kf, traj_est_aligned_kf = calculate_metrics(
        kf_trj_gt_np, kf_trj_est_np, monocular)

    if ape_stats_all is None or ape_stats_kf is None:
        print("Insufficient poses for one or both trajectories, skipping plotting and logging.")
        return

    ate_rmse_all = ape_stats_all['rmse']
    ate_rmse_kf = ape_stats_kf['rmse']
    
    Log("-----------------------------------------", tag="Eval Summary")
    Log("         SLAM Evaluation Summary         ", tag="Eval Summary")
    Log("-----------------------------------------", tag="Eval Summary")
    Log(f"ATE RMSE (All Frames):   {ate_rmse_all:.4f} m", tag="Eval Summary")
    Log(f"ATE RMSE (Keyframes):    {ate_rmse_kf:.4f} m", tag="Eval Summary")
    Log(f"RPE Trans (All Frames):  {rpe_stats_trans_all['rmse']:.4f} m", tag="Eval Summary")
    Log(f"RPE Trans (Keyframes): {rpe_stats_trans_kf['rmse']:.4f} m", tag="Eval Summary")
    Log(f"RPE Rot (All Frames):    {rpe_stats_rot_all['rmse']:.4f} deg", tag="Eval Summary")
    Log(f"RPE Rot (Keyframes):   {rpe_stats_rot_kf['rmse']:.4f} deg", tag="Eval Summary")
    Log("-----------------------------------------", tag="Eval Summary")
    
    # 绘制轨迹图 (调用无标题版的函数)
    if make_plots:
        plot_trajectory(result_dir, "allframes", ape_stats_all, ape_metric_all, traj_ref_all, traj_est_aligned_all)
    if make_plots:
        plot_trajectory(result_dir, "keyframes", ape_stats_kf, ape_metric_kf, traj_ref_kf, traj_est_aligned_kf)
    
    # 绘制相对位姿误差图 (调用修复版的函数)
    if make_plots:
        plot_rpe(result_dir, "allframes", rpe_metric_trans_all, timestamps)
    if make_plots:
        plot_rpe(result_dir, "keyframes", rpe_metric_trans_kf, timestamps)

    # 保存所有结果到JSON文件
    with open(os.path.join(result_dir, "stats_allframes.json"), "w", encoding="utf-8") as f:
        json.dump({"ate": ape_stats_all, "rpe_translation": rpe_stats_trans_all, "rpe_rotation": rpe_stats_rot_all}, f, indent=4)
    with open(os.path.join(result_dir, "stats_keyframes.json"), "w", encoding="utf-8") as f:
        json.dump({"ate": ape_stats_kf, "rpe_translation": rpe_stats_trans_kf, "rpe_rotation": rpe_stats_rot_kf}, f, indent=4)

    kf_traj_json_path = os.path.join(result_dir, "trajectory_keyframes.json")
    save_trajectory_to_json(traj_ref_kf, traj_est_aligned_kf, kf_traj_json_path)

    ate_results = {
        "allframes_ate_rmse": float(ate_rmse_all),
        "allframes_rpe_trans_rmse": float(rpe_stats_trans_all['rmse']),
        "allframes_rpe_rot_rmse": float(rpe_stats_rot_all['rmse']),
        "keyframes_ate_rmse": float(ate_rmse_kf),
        "keyframes_rpe_trans_rmse": float(rpe_stats_trans_kf['rmse']),
        "keyframes_rpe_rot_rmse": float(rpe_stats_rot_kf['rmse']),
        "allframes_count": len(all_trj_est_np),
        "keyframes_count": len(kf_trj_est_np)
    }
    with open(os.path.join(result_dir, "ate_results.json"), "w") as f:
        json.dump(ate_results, f, indent=4)

    wandb.log({
        "frame_idx": latest_frame_idx,
        "ate_all": ate_rmse_all,
        "ate_keyframes": ate_rmse_kf,
        "rpe_all_trans": rpe_stats_trans_all['rmse'],
        "rpe_keyframes_trans": rpe_stats_trans_kf['rmse'],
        "rpe_all_rot": rpe_stats_rot_all['rmse'],
        "rpe_keyframes_rot": rpe_stats_rot_kf['rmse']
    })
    
    return

# --- eval_rendering 和 save_gaussians 函数保持不变 ---
# (You should have these functions already in your file)
def eval_rendering(frames, gaussians, dataset, save_dir, pipe, background, kf_indices, final=False):
    interval = 1
    end_idx = len(frames) - 1
    eval_type = "after_opt" if final else "before_opt"
    psnr_array, ssim_array, lpips_array = [], [], []
    train_psnr_array, train_ssim_array, train_lpips_array = [], [], []
    val_psnr_array, val_ssim_array, val_lpips_array = [], [], []
    cal_lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to("cuda")
    render_save_dir = os.path.join(save_dir, eval_type, "render")
    mkdir_p(render_save_dir)
    image_save_dir = os.path.join(save_dir, eval_type, "render/images")
    mkdir_p(image_save_dir)

    frame_results = []
    train_frame_results = []
    val_frame_results = []

    frame_indices = [idx for idx in range(0, end_idx, interval)]

    for idx in tqdm(frame_indices, desc="Evaluating frames"):
        frame = frames[idx]
        gt_image, _, _ = dataset[idx]

        rendering = render(frame, gaussians, pipe, background)["render"]
        image = torch.clamp(rendering, 0.0, 1.0)

        gt = (gt_image.cpu().numpy().transpose((1, 2, 0)) * 255).astype(np.uint8)
        pred = (image.detach().cpu().numpy().transpose((1, 2, 0)) * 255).astype(np.uint8)
        gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
        pred = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB)

        render_filename = f"{idx:06d}.png"
        render_filepath = os.path.join(render_save_dir, render_filename)
        cv2.imwrite(render_filepath, pred)

        gt_filename = f"{idx:06d}.png"
        gt_filepath = os.path.join(image_save_dir, gt_filename)
        cv2.imwrite(gt_filepath, gt)

        mask = gt_image > 0

        psnr_score = psnr((image[mask]).unsqueeze(0), (gt_image[mask]).unsqueeze(0))
        ssim_score = ssim((image).unsqueeze(0), (gt_image).unsqueeze(0))
        lpips_score = cal_lpips((image).unsqueeze(0), (gt_image).unsqueeze(0))

        psnr_array.append(psnr_score.item())
        ssim_array.append(ssim_score.item())
        lpips_array.append(lpips_score.item())

        frame_result = {
            "frame_id": f"{idx:06d}",
            "psnr": psnr_score.item(),
            "ssim": ssim_score.item(),
            "lpips": lpips_score.item()
        }

        frame_results.append(frame_result)

        if idx in kf_indices:
            train_psnr_array.append(psnr_score.item())
            train_ssim_array.append(ssim_score.item())
            train_lpips_array.append(lpips_score.item())
            train_frame_results.append(frame_result)
        else:
            val_psnr_array.append(psnr_score.item())
            val_ssim_array.append(ssim_score.item())
            val_lpips_array.append(lpips_score.item())
            val_frame_results.append(frame_result)

    output = dict()
    output["mean_psnr"] = float(np.mean(psnr_array)) if psnr_array else 0.0
    output["mean_ssim"] = float(np.mean(ssim_array)) if ssim_array else 0.0
    output["mean_lpips"] = float(np.mean(lpips_array)) if lpips_array else 0.0
    output["frame_results"] = frame_results
    output["total_frames"] = len(frame_results)

    train_output = dict()
    train_output["mean_psnr"] = float(np.mean(train_psnr_array)) if train_psnr_array else 0.0
    train_output["mean_ssim"] = float(np.mean(train_ssim_array)) if train_ssim_array else 0.0
    train_output["mean_lpips"] = float(np.mean(train_lpips_array)) if train_lpips_array else 0.0
    train_output["frame_results"] = train_frame_results
    train_output["total_frames"] = len(train_frame_results)

    val_output = dict()
    val_output["mean_psnr"] = float(np.mean(val_psnr_array)) if val_psnr_array else 0.0
    val_output["mean_ssim"] = float(np.mean(val_ssim_array)) if val_ssim_array else 0.0
    val_output["mean_lpips"] = float(np.mean(val_lpips_array)) if val_lpips_array else 0.0
    val_output["frame_results"] = val_frame_results
    val_output["total_frames"] = len(val_frame_results)

    Log(
        f'mean psnr: {output["mean_psnr"]}, ssim: {output["mean_ssim"]}, lpips: {output["mean_lpips"]}',
        tag="Eval",
    )

    psnr_save_dir = os.path.join(save_dir, eval_type, "eval_render")
    mkdir_p(psnr_save_dir)

    json.dump(
        output,
        open(os.path.join(psnr_save_dir, "final_result.json"), "w", encoding="utf-8"),
        indent=4,
    )

    json.dump(
        train_output,
        open(os.path.join(psnr_save_dir, "train_result.json"), "w", encoding="utf-8"),
        indent=4,
    )

    json.dump(
        val_output,
        open(os.path.join(psnr_save_dir, "val_result.json"), "w", encoding="utf-8"),
        indent=4,
    )

    return output


def save_gaussians(gaussians, name, final=False):
    if name is None:
        return
    if final:
        point_cloud_path = os.path.join(name, "after_opt/point_cloud")
        semantic_cloud_path = os.path.join(name, "after_opt/semantic_cloud")
    else:
        point_cloud_path = os.path.join(name, "before_opt/point_cloud")
        semantic_cloud_path = os.path.join(name, "before_opt/semantic_cloud")
    mkdir_p(point_cloud_path)
    mkdir_p(semantic_cloud_path)
    save_path = os.path.join(point_cloud_path, "point_cloud.ply")
    semantic_save_path = os.path.join(semantic_cloud_path, "semantic_cloud.ply")

    print(f"Saving Gaussian point cloud...")
    gaussians.save_ply(save_path)
    if gaussians.semantic_mapping:
        gaussians.save_semantic_ply(semantic_save_path)
