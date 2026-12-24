import os
import sys
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import torch
import torch.multiprocessing as mp
import yaml
from munch import munchify

import wandb
from gaussian_splatting.scene.gaussian_model import GaussianModel
from gaussian_splatting.utils.system_utils import mkdir_p
from gui import gui_utils, slam_gui
from utils.config_utils import load_config
from utils.dataset import load_dataset
from utils.efficiency import EfficiencyRun
from utils.eval_utils import eval_ate, eval_rendering, save_gaussians
from utils.logging_utils import Log
from utils.multiprocessing_utils import FakeQueue
from utils.slam_backend import BackEnd
from utils.slam_frontend import FrontEnd


class SLAM:

    def __init__(self, config, save_dir=None):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        self.config = config
        self.save_dir = save_dir
        model_params = munchify(config["model_params"])
        opt_params = munchify(config["opt_params"])
        pipeline_params = munchify(config["pipeline_params"])
        self.model_params, self.opt_params, self.pipeline_params = (
            model_params,
            opt_params,
            pipeline_params,
        )

        self.live_mode = self.config["Dataset"]["type"] == "realsense"
        self.monocular = self.config["Dataset"]["sensor_type"] == "monocular"
        self.use_gui = self.config["Results"]["use_gui"]
        if self.live_mode:
            self.use_gui = True
        self.post_training = self.config["Training"]["post_training"]

        model_params.sh_degree = self.config["model_params"]["sh_degree"]

        self.gaussians = GaussianModel(model_params.sh_degree,
                                       config=self.config)
        self.gaussians.init_lr(6.0)
        self.dataset = load_dataset(model_params,
                                    model_params.source_path,
                                    config=config)
        training = config["Training"]
        experiment = training.get("tracking_pose_experiment")
        if experiment:
            if "max_input_frames" in experiment:
                self.dataset.num_imgs = min(len(self.dataset), experiment["max_input_frames"])
            start_frame, end_frame = experiment["frame_range"]
            if not 0 < start_frame <= end_frame < len(self.dataset):
                raise ValueError("Tracking perturbation interval is outside the dataset.")
            if (save_dir is None or self.monocular or training.get("use_gt_pose")
                    or any(training.get(key) for key in (
                        "pose_probe_frames", "mapping_probe_shift_cm",
                        "mapping_probe_yaw_deg", "mapping_probe_log",
                    ))):
                raise ValueError("Tracking perturbation requires RGB-D pose estimation, a result directory, and disabled static probes.")

        self.gaussians.training_setup(opt_params)

        bg_color = [0, 0, 0]
        if self.config['model_params']['white_background']:
            bg_color = [1, 1, 1]
        self.background = torch.tensor(bg_color,
                                       dtype=torch.float32,
                                       device="cuda")

        frontend_queue = mp.Queue()
        backend_queue = mp.Queue()

        q_main2vis = mp.Queue() if self.use_gui else FakeQueue()
        q_vis2main = mp.Queue() if self.use_gui else FakeQueue()

        self.config["Results"]["save_dir"] = save_dir
        self.config["Training"]["monocular"] = self.monocular

        self.frontend = FrontEnd(self.config)
        self.backend = BackEnd(self.config)

        self.frontend.dataset = self.dataset
        self.frontend.background = self.background
        self.frontend.pipeline_params = self.pipeline_params
        self.frontend.frontend_queue = frontend_queue
        self.frontend.backend_queue = backend_queue
        self.frontend.q_main2vis = q_main2vis
        self.frontend.q_vis2main = q_vis2main
        self.frontend.set_hyperparams()

        self.backend.gaussians = self.gaussians
        self.backend.background = self.background
        self.backend.cameras_extent = 6.0
        self.backend.pipeline_params = self.pipeline_params
        self.backend.opt_params = self.opt_params
        self.backend.frontend_queue = frontend_queue
        self.backend.backend_queue = backend_queue
        self.backend.live_mode = self.live_mode

        self.backend.set_hyperparams()

        self.params_gui = gui_utils.ParamsGUI(
            pipe=self.pipeline_params,
            background=self.background,
            gaussians=self.gaussians,
            q_main2vis=q_main2vis,
            q_vis2main=q_vis2main,
        )

        backend_process = mp.Process(target=self.backend.run)
        if self.use_gui:
            gui_process = mp.Process(target=slam_gui.run,
                                     args=(self.params_gui, ))
            gui_process.start()
            time.sleep(5)

        efficiency = None
        semantic_holdout = config["Results"].get("semantic_holdout", False)
        dynamic_holdout = config["Results"].get("dynamic_semantic_holdout", [])
        if dynamic_holdout:
            if save_dir is None or config["Training"].get("use_gt_pose", False):
                raise ValueError("Dynamic holdout requires saved, estimated-pose mapping.")
            if min(dynamic_holdout) <= 0 or max(dynamic_holdout) >= len(self.dataset):
                raise ValueError("Dynamic holdout frame ID is outside the usable range.")
            self.frontend.segmentor.quiet_benchmark = True
        if semantic_holdout:
            if save_dir is None or config["Dataset"]["type"] != "scannet":
                raise ValueError("Semantic holdout requires a saved ScanNet run.")
            from utils.semantic_holdout import evaluate_holdout, prepare_holdout

            semantic_output = Path(save_dir) / "semantic_eval"
            heldout_labels = prepare_holdout(self.dataset, config["Dataset"])
            self.frontend.segmentor.quiet_benchmark = True
        if config["Results"].get("measure_efficiency", False):
            if save_dir is None:
                raise ValueError("Efficiency measurement requires save_results.")
            efficiency = EfficiencyRun(save_dir, config["Results"].get("efficiency_gpu", 0))
            config["Results"]["efficiency_start"] = efficiency.start
            self.frontend.efficiency_frame_times = []
            self.frontend.efficiency_tracking_events = []
        backend_process.start()
        try:
            self.frontend.run()
            if semantic_holdout or dynamic_holdout:
                backend_queue.put(["semantic_holdout_finish"])
                while True:
                    message = frontend_queue.get(timeout=120)
                    self.frontend.sync_backend(message)
                    if message[0] == "semantic_holdout_done":
                        break
                if dynamic_holdout:
                    from utils.dynamic_semantic_cross_view import evaluate_dynamic
                    evaluate_dynamic(self.dataset, self.frontend, self.pipeline_params,
                                     self.background, Path(save_dir), dynamic_holdout)
                    return
                evaluate_holdout(
                    self.dataset, heldout_labels, self.frontend.segmentor,
                    self.frontend.gaussians, self.pipeline_params, self.background,
                    semantic_output, config["Dataset"],
                )
                Log(f"Saved held-out semantic metrics and images to {semantic_output}")
                return
            elif efficiency is not None:
                backend_queue.put(["efficiency_finish"])
                while True:
                    message = frontend_queue.get(timeout=120)
                    self.frontend.sync_backend(message)
                    if message[0] == "efficiency_done":
                        break
                torch.cuda.synchronize()
                efficiency.finish(
                    len(self.frontend.cameras), len(self.dataset),
                    self.frontend.efficiency_frame_times,
                    self.frontend.gaussians.get_xyz.shape[0],
                    self.frontend.efficiency_tracking_events,
                )
            else:
                backend_queue.put(["pause"])
        finally:
            if efficiency is not None:
                efficiency.stop.set()
            if semantic_holdout or dynamic_holdout:
                backend_queue.put(["stop"])
                backend_process.join(timeout=30)
                if backend_process.is_alive():
                    backend_process.terminate()
                    backend_process.join()

        end.record()
        torch.cuda.synchronize()
        # empty the frontend queue
        N_frames = len(self.frontend.cameras)
        FPS = N_frames / (start.elapsed_time(end) * 0.001)
        Log("Total time", start.elapsed_time(end) * 0.001, tag="Eval")
        Log("Total FPS",
            N_frames / (start.elapsed_time(end) * 0.001),
            tag="Eval")

        self.gaussians = self.frontend.gaussians
        kf_indices = self.frontend.kf_indices
        if config["Training"].get("tracking_pose_experiment"):
            from utils.tracking_pose_experiment import summarize_tracking_experiment

            backend_queue.put(["stop"])
            backend_process.join()
            summarize_tracking_experiment(config, self.frontend.cameras, len(self.dataset), save_dir)
            return
        ATE = eval_ate(
            self.frontend.cameras,
            self.frontend.kf_indices,
            self.save_dir,
            final=False,
            monocular=self.monocular,
            make_plots=efficiency is None,
        )

        if efficiency is not None:
            backend_queue.put(["stop"])
            backend_process.join()
            return

        rendering_result = eval_rendering(
            self.frontend.cameras,
            self.gaussians,
            self.dataset,
            self.save_dir,
            self.pipeline_params,
            self.background,
            kf_indices=kf_indices,
            final=False,
        )
        # rendering_result = eval_rendering(
        #   self.frontend.cameras,
        #   self.gaussians,
        #   self.dataset,
        #   self.save_dir,
        #   self.background,
        #   kf_indices=kf_indices,
        #   final=False,
        # )
        columns = ["tag", "psnr", "ssim", "lpips", "RMSE ATE", "FPS"]
        metrics_table = wandb.Table(columns=columns)
        metrics_table.add_data(
            "Before",
            rendering_result["mean_psnr"],
            rendering_result["mean_ssim"],
            rendering_result["mean_lpips"],
            ATE,
            FPS,
        )
        save_gaussians(self.gaussians, self.save_dir, final=False)

        while not frontend_queue.empty():
            frontend_queue.get()

        if self.post_training:
            backend_queue.put(["color_refinement"])
            while True:
                if frontend_queue.empty():
                    time.sleep(0.01)
                    continue
                data = frontend_queue.get()
                if data[0] == "sync_backend" and frontend_queue.empty():
                    gaussians = data[1]
                    self.gaussians = gaussians
                    break

            ATE = eval_ate(
                self.frontend.cameras,
                self.frontend.kf_indices,
                self.save_dir,
                final=True,
                monocular=self.monocular,
            )

            rendering_result = eval_rendering(self.frontend.cameras,
                                              self.gaussians,
                                              self.dataset,
                                              self.save_dir,
                                              self.pipeline_params,
                                              self.background,
                                              kf_indices=kf_indices,
                                              final=True)
            metrics_table.add_data(
                "After",
                rendering_result["mean_psnr"],
                rendering_result["mean_ssim"],
                rendering_result["mean_lpips"],
                ATE,
                FPS,
            )

            save_gaussians(self.gaussians, self.save_dir, final=True)

        wandb.log({"Metrics": metrics_table})

        backend_queue.put(["stop"])
        backend_process.join()
        Log("Backend stopped and joined the main thread")
        if self.use_gui:
            q_main2vis.put(gui_utils.GaussianPacket(finish=True))
            gui_process.join()
            Log("GUI Stopped and joined the main thread")

    def run(self):
        pass


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    parser.add_argument("--config", type=str)

    args = parser.parse_args(sys.argv[1:])

    mp.set_start_method("spawn")

    with open(args.config, "r") as yml:
        config = yaml.safe_load(yml)

    config = load_config(args.config)
    save_dir = None

    if config["Results"]["save_results"]:
        mkdir_p(config["Results"]["save_dir"])
        current_datetime = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        path = config["Dataset"]["dataset_path"].split("/")
        save_dir = os.path.join(
            config["Results"]["save_dir"],
                                path[-3] + "_" + path[-2], current_datetime)
        tmp = args.config
        tmp = tmp.split(".")[0]
        config["Results"]["save_dir"] = save_dir
        mkdir_p(save_dir)
        with open(os.path.join(save_dir, "config.yml"), "w") as file:
            documents = yaml.dump(config, file)
        Log("saving results in " + save_dir)
        run = wandb.init(
            project="semgs",
            name=f"{tmp}_{current_datetime}",
            config=config,
            mode=None if config["Results"]["use_wandb"] else "disabled",
        )
        wandb.define_metric("frame_idx")
        wandb.define_metric("ate*", step_metric="frame_idx")

    slam = SLAM(config, save_dir=save_dir)

    slam.run()
###################################################################################
    # 2. ⏱️ 记录系统结束时间并计算总耗时
    wandb.finish()

    # All done
    Log("Done.")
