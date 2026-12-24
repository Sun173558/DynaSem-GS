"""Wall-clock and whole-GPU measurements for offline SLAM runs."""

import csv
import json
import subprocess
import threading
import time
from functools import wraps
from pathlib import Path

import numpy as np
import torch


def measure_mapping(method):
    """Measure backend operations on their CUDA stream without a per-call sync."""
    @wraps(method)
    def measured(backend, *args, **kwargs):
        if "efficiency_start" not in backend.config["Results"]:
            return method(backend, *args, **kwargs)
        if not hasattr(backend, "efficiency_mapping_events"):
            backend.efficiency_mapping_events = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = method(backend, *args, **kwargs)
        end.record()
        backend.efficiency_mapping_events.append((method.__name__, start, end))
        return result
    return measured


def save_mapping_timings(backend):
    path = Path(backend.config["Results"]["save_dir"]) / "efficiency" / "mapping_times.csv"
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["operation", "cuda_elapsed_ms"])
        for operation, start, end in getattr(backend, "efficiency_mapping_events", []):
            writer.writerow([operation, start.elapsed_time(end)])


class EfficiencyRun:
    def __init__(self, save_dir, gpu):
        self.directory = Path(save_dir) / "efficiency"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.command = [
            "nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ]
        self.stop = threading.Event()
        self.samples = []
        self.start = time.perf_counter()
        self.sample()
        self.worker = threading.Thread(target=self.collect, daemon=True)
        self.worker.start()

    def sample(self):
        try:
            value = subprocess.check_output(self.command, text=True, timeout=5).strip()
            self.samples.append((time.perf_counter() - self.start, int(value)))
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    def collect(self):
        while not self.stop.wait(0.5):
            self.sample()

    def finish(self, frames, input_frames, frontend_times, gaussians, tracking_events):
        duration = time.perf_counter() - self.start
        self.stop.set()
        self.worker.join()
        samples = [(t, v) for t, v in self.samples if t <= duration]
        tracking = [(frame, iters, start.elapsed_time(end))
                    for frame, iters, start, end in tracking_events]
        for filename, header, rows in (
            ("vram.csv", ("elapsed_s", "vram_mib"), samples),
            ("frontend_latency.csv", ("frame_id", "latency_ms"), frontend_times),
            ("tracking_times.csv", ("frame_id", "iterations", "cuda_elapsed_ms"), tracking),
        ):
            with (self.directory / filename).open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(header)
                writer.writerows(rows)
        times = [ms for _, ms in frontend_times]
        peak = max((v for _, v in samples), default=None)
        with (self.directory / "mapping_times.csv").open(newline="") as file:
            mapping = [float(row["cuda_elapsed_ms"]) for row in csv.DictReader(file)
                       if row["operation"] == "map"]
        tracking_mean = float(np.mean([row[2] for row in tracking])) if tracking else None
        result = {
            "input_frames": input_frames,
            "processed_frames": frames,
            "total_processing_s": duration,
            "fps": frames / duration,
            "frontend_latency_samples": len(times),
            "frontend_mean_ms": float(np.mean(times)) if times else None,
            "frontend_p95_ms": float(np.percentile(times, 95)) if times else None,
            "tracking_mean_cuda_ms": tracking_mean,
            "tracking_rate_from_mean_cuda_fps": 1000 / tracking_mean if tracking_mean else None,
            "mapping_calls": len(mapping),
            "mapping_mean_cuda_ms_per_call": float(np.mean(mapping)) if mapping else None,
            "peak_vram_mib": peak,
            "peak_vram_gib": peak / 1024 if peak is not None else None,
            "final_gaussians": gaussians,
        }
        (self.directory / "summary.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
